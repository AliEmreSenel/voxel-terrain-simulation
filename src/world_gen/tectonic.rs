use crate::{
    ca::ca16::{self, CellType},
    svo::VoxelSource,
    utils::spread_bits,
};
use noise::{NoiseFn, Perlin};

pub struct RiverValleyWorld {
    pub requested_size: u32,
    pub sea_level: f64,

    // 1. The general shape of the land (Mountains, Hills)
    terrain_base: Perlin,

    // 2. The height of the river water at any given X,Z (Smoother than terrain)
    water_table: Perlin,

    // 3. The River Path selector (Ridged noise: 0.0 = center of river)
    river_path: Perlin,
}

impl RiverValleyWorld {
    pub fn new(requested_size: u32, seed: u32) -> Self {
        Self {
            requested_size,
            sea_level: requested_size as f64 * 0.15,

            // High amplitude, medium frequency
            terrain_base: Perlin::new(seed),

            // Lower frequency, defines the gradient of the rivers
            water_table: Perlin::new(seed.wrapping_add(100)),

            // High frequency, defines the squiggly lines of rivers
            river_path: Perlin::new(seed.wrapping_add(200)),
        }
    }

    #[inline(always)]
    fn in_bounds(&self, x: u32, y: u32, z: u32) -> bool {
        x < self.requested_size && y < self.requested_size && z < self.requested_size
    }

    /// Returns (solid_height, water_height) for a specific column.
    #[inline]
    fn get_column_heights(&self, x: f64, z: f64) -> (f64, f64) {
        let size = self.requested_size as f64;

        // 1. Base Terrain Height (Mountains & Plains)
        // Range: roughly 0.0 to 1.0 (clamped)
        let t_noise = self.terrain_base.get([x * 0.003, z * 0.003]);
        let t_detail = self.terrain_base.get([x * 0.015, z * 0.015]) * 0.2;
        let mut h_ground = ((t_noise + t_detail + 0.2) * 0.8).max(0.0) * size;

        // 2. Water Table Height (The potential height of a river here)
        // This is smoother than terrain. Rivers flow "roughly" downhill but
        // this noise creates the varying altitudes (mountain lakes vs delta).
        let wt_noise = self.water_table.get([x * 0.002, z * 0.002]);
        let h_river_surface = ((wt_noise + 0.1) * 0.6).max(0.0) * size;

        // 3. River Carving Mask
        // Ridged noise: values near 0.0 are the river center.
        let r_val = self.river_path.get([x * 0.006, z * 0.006]);
        let r_dist = r_val.abs(); // 0.0 = center, 0.1 = bank

        // Define River Width
        let river_width = 0.035;
        let bank_width = 0.06;

        let mut h_water = self.sea_level; // Default to sea level

        // 4. Carve Logic
        if r_dist < bank_width {
            // We are inside the influence of a river

            // Interpolation factor: 0.0 (Center) -> 1.0 (Bank edge)
            let t = (r_dist / bank_width).min(1.0);
            // Smoothstep for nice slopes
            let smooth_t = t * t * (3.0 - 2.0 * t);

            // The target height for the ground inside the river is BELOW the water surface
            let river_bed_depth = 6.0;
            let h_target_bed = h_river_surface - river_bed_depth;

            // Blend the natural ground height into the river bed height
            // However, we only carve DOWN. We don't pull terrain UP to form a river
            // (unless we want aqueducts, but usually we want valleys).
            let carved_h = h_ground * smooth_t + h_target_bed * (1.0 - smooth_t);
            h_ground = h_ground.min(carved_h);

            // Determine if water exists here
            if r_dist < river_width {
                // It's the river channel.
                // Water height is the calculated Water Table height.
                // Note: We use h_river_surface, but we must clamp it.
                // If the terrain was very low naturally, we don't want a wall of water.
                // But generally, we carved the terrain, so the terrain is low.
                h_water = h_river_surface.max(self.sea_level);
            } else {
                // It's the bank (dry but carved).
                // Reset water height to sea level so we don't flood the banks with floating water.
                h_water = self.sea_level;
            }
        }

        (h_ground, h_water)
    }

    // --- Optimized Buffer Fill ---
    pub fn fill_buffer_optimized(&self, x0: u32, y0: u32, z0: u32, buffer: &mut [u16]) {
        // Precompute 2D heights for the chunk column
        // Stores: (ground_height, water_level)
        let mut col_data = [(0.0f64, 0.0f64); 256];

        for lz in 0..16 {
            for lx in 0..16 {
                let gx = (x0 + lx) as f64;
                let gz = (z0 + lz) as f64;
                col_data[(lz * 16 + lx) as usize] = self.get_column_heights(gx, gz);
            }
        }

        // Fill Voxel Data
        for lz in 0..16 {
            let z_idx_part = spread_bits(lz) << 2;
            for lx in 0..16 {
                let x_idx_part = spread_bits(lx);
                let idx_base = z_idx_part | x_idx_part;

                let (h_ground, h_water) = col_data[(lz * 16 + lx) as usize];
                let h_ground_i = h_ground as i32;
                let h_water_i = h_water as i32;

                for ly in 0..16 {
                    let gy = (y0 + ly) as i32;
                    let idx = (idx_base | (spread_bits(ly) << 1)) as usize;

                    if gy <= h_ground_i {
                        // Solid Ground
                        // Stratification logic
                        if gy == h_ground_i {
                            // Top block
                            if gy < (self.sea_level as i32) + 2 {
                                // Beach
                                buffer[idx] = ca16::pack(CellType::Dirt, 2, 0); // Sand
                            } else {
                                // Grass
                                buffer[idx] = ca16::pack(CellType::Veget, 1, 0);
                            }
                        } else if gy > h_ground_i - 4 {
                            // Dirt
                            buffer[idx] = ca16::pack(CellType::Dirt, 0, 0);
                        } else {
                            // Stone
                            buffer[idx] = ca16::pack(CellType::Stone, 0, 0);
                        }
                    } else if gy <= h_water_i {
                        // Water
                        // If h_water > sea_level, this is a mountain river.
                        buffer[idx] = ca16::pack(CellType::Water, 0, ca16::QTY_MAX);
                    } else {
                        // Air
                        buffer[idx] = 0;
                    }
                }
            }
        }
    }
}

impl VoxelSource for RiverValleyWorld {
    fn voxel(&self, x: u32, y: u32, z: u32) -> Option<u16> {
        if !self.in_bounds(x, y, z) {
            return None;
        }

        let (h_ground, h_water) = self.get_column_heights(x as f64, z as f64);
        let gy = y as f64;

        if gy <= h_ground {
            if gy >= h_ground - 1.0 {
                // Topsoil
                if gy < self.sea_level + 2.0 {
                    return Some(ca16::pack(CellType::Dirt, 2, 0)); // Sand
                }
                return Some(ca16::pack(CellType::Veget, 1, 0)); // Grass
            } else if gy >= h_ground - 4.0 {
                return Some(ca16::pack(CellType::Dirt, 0, 0)); // Dirt
            } else {
                return Some(ca16::pack(CellType::Stone, 0, 0)); // Stone
            }
        } else if gy <= h_water {
            return Some(ca16::pack(CellType::Water, 0, ca16::QTY_MAX));
        }

        None
    }

    fn uniform_hint(
        &self,
        x0: u32,
        y0: u32,
        z0: u32,
        size: u32,
    ) -> Option<Result<Option<u16>, ()>> {
        if x0 >= self.requested_size || z0 >= self.requested_size {
            return Some(Ok(None));
        }

        // Quick bounding box check
        // 1. Calculate min/max height roughly for this chunk
        // We sampling corners to guess
        let h_samples = [
            self.get_column_heights(x0 as f64, z0 as f64),
            self.get_column_heights((x0 + size) as f64, (z0 + size) as f64),
        ];

        let mut max_solid = 0.0f64;
        let mut max_water = self.sea_level;
        let mut min_solid = f64::MAX;

        for (g, w) in h_samples {
            max_solid = max_solid.max(g);
            max_water = max_water.max(w);
            min_solid = min_solid.min(g);
        }

        // Add safety margin for noise frequency between corners
        max_solid += size as f64 * 0.5;
        max_water += size as f64 * 0.2; // Water is smoother
        min_solid -= size as f64 * 0.5;

        let y_min = y0 as f64;
        let y_max = (y0 + size) as f64;

        // 2. Sky Check
        // If we are above the highest solid ground AND above the highest water level
        if y_min > max_solid && y_min > max_water {
            return Some(Ok(None));
        }

        // 3. Deep Ground Check
        // If we are totally below the lowest ground point (and assuming no caves for now)
        if y_max < min_solid {
            return Some(Ok(Some(ca16::pack(CellType::Stone, 0, 0))));
        }

        Some(Err(()))
    }
}

