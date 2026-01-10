use clap::Args;
use noise::{NoiseFn, Perlin};

use crate::{
    ca::ca16::{self, CellType},
    svo::VoxelSource,
    utils::spread_bits,
    GlobalConfig,
};

#[derive(Args, Debug, Clone, Copy)]
pub struct WaterConfig {
    /// Radius of the suspended water sphere
    #[arg(long = "water-radius", default_value_t = 64.0)]
    // range: 0.0..(current_size as f64 / 2.0)
    pub radius: f64,

    /// Height of the floor (0 to remove floor)
    #[arg(long = "water-floor", default_value_t = 10.0)] // range: 0.0..128.0
    pub floor_height: f64,

    /// How much the water sphere is distorted by noise
    #[arg(long = "water-noise-strength", default_value_t = 15.0)] // range: 0.0..128.0
    pub noise_strength: f64,
}

impl Default for WaterConfig {
    fn default() -> Self {
        Self {
            radius: 64.0,
            floor_height: 10.0,
            noise_strength: 15.0,
        }
    }
}

pub struct WaterWorld {
    pub requested_size: u32,
    pub center_x: f64,
    pub center_y: f64,
    pub center_z: f64,
    pub radius: f64,
    pub floor_height: f64,
    pub noise_strength: f64,
    noise: Perlin,
}

pub fn create(global: &GlobalConfig, local: &WaterConfig) -> WaterWorld {
    WaterWorld::new(
        global.size,
        global.seed,
        local.radius,
        local.floor_height,
        local.noise_strength,
    )
}

impl WaterWorld {
    pub fn new(
        requested_size: u32,
        seed: u32,
        radius: f64,
        floor_height: f64,
        noise_strength: f64,
    ) -> Self {
        let noise = Perlin::new(seed);
        let s = requested_size as f64;

        // Position the blob in the center, slightly upper half to allow falling distance
        let center_x = s * 0.5;
        let center_y = s * 0.6;
        let center_z = s * 0.5;

        Self {
            requested_size,
            center_x,
            center_y,
            center_z,
            radius,
            floor_height,
            noise_strength,
            noise,
        }
    }

    #[inline]
    fn in_bounds(&self, x: u32, y: u32, z: u32) -> bool {
        x < self.requested_size && y < self.requested_size && z < self.requested_size
    }

    /// Determines the voxel at a specific coordinate.
    /// Returns: None (Air), Water (Blob), or Stone (Floor).
    #[inline]
    fn get_cell(&self, x: f64, y: f64, z: f64) -> Option<u16> {
        // 1. Floor check
        if y < self.floor_height {
            // Bedrock at y=0, Stone otherwise
            if y < 1.0 {
                return Some(ca16::pack(CellType::Stone, 0, ca16::QTY_MAX)); // Indestructible-ish
            }
            return Some(ca16::pack(CellType::Dirt, 0, ca16::QTY_MAX));
        }

        // 2. Suspended Water Blob check
        let dx = x - self.center_x;
        let dy = y - self.center_y;
        let dz = z - self.center_z;

        // Simple squared distance first for early exit
        let dist_sq = dx * dx + dy * dy + dz * dz;
        let max_r = self.radius + self.noise_strength;

        if dist_sq > max_r * max_r {
            return None;
        }

        // Detailed noise check for the "wobbly" surface
        // We use low frequency noise for the shape distortion
        let n = self.noise.get([x * 0.02, y * 0.02, z * 0.02]);
        let distorted_radius = self.radius + (n * self.noise_strength);

        if dist_sq <= distorted_radius * distorted_radius {
            // We give it QTY_MAX so it starts as a full block,
            // but because it is suspended, the CA engine will immediately
            // apply gravity, causing the "Unstable" behavior.
            return Some(ca16::pack(CellType::Water, 0, ca16::QTY_MAX));
        }

        None
    }

    /// Optimized buffer fill using Morton ordering
    pub fn fill_buffer_optimized(&self, x0: u32, y0: u32, z0: u32, buffer: &mut [u16]) {
        let max_r = self.radius + self.noise_strength;
        let max_r_sq = max_r * max_r;
        let noise_freq = 0.02;
        
        // Precompute some values for the floor check
        let floor_stone = ca16::pack(CellType::Stone, 0, ca16::QTY_MAX);
        let floor_dirt = ca16::pack(CellType::Dirt, 0, ca16::QTY_MAX);
        let water = ca16::pack(CellType::Water, 0, ca16::QTY_MAX);

        for lz in 0..16u32 {
            let z_idx_part = spread_bits(lz) << 2;
            let gz = (z0 + lz) as f64;
            let dz = gz - self.center_z;
            let dz_sq = dz * dz;
            
            for lx in 0..16u32 {
                let x_idx_part = spread_bits(lx);
                let col_idx_base = z_idx_part | x_idx_part;
                let gx = (x0 + lx) as f64;
                let dx = gx - self.center_x;
                let dx_sq = dx * dx;
                let dx_dz_sq = dx_sq + dz_sq;
                
                for ly in 0..16u32 {
                    let idx = (col_idx_base | (spread_bits(ly) << 1)) as usize;
                    let gy = (y0 + ly) as f64;
                    
                    // Floor check
                    if gy < self.floor_height {
                        buffer[idx] = if gy < 1.0 { floor_stone } else { floor_dirt };
                        continue;
                    }
                    
                    // Quick reject: outside max sphere radius
                    let dy = gy - self.center_y;
                    let dist_sq = dx_dz_sq + dy * dy;
                    
                    if dist_sq > max_r_sq {
                        buffer[idx] = 0;
                        continue;
                    }
                    
                    // Detailed noise check
                    let n = self.noise.get([gx * noise_freq, gy * noise_freq, gz * noise_freq]);
                    let distorted_radius = self.radius + (n * self.noise_strength);
                    
                    if dist_sq <= distorted_radius * distorted_radius {
                        buffer[idx] = water;
                    } else {
                        buffer[idx] = 0;
                    }
                }
            }
        }
    }
}

impl VoxelSource for WaterWorld {
    fn voxel(&self, x: u32, y: u32, z: u32) -> Option<u16> {
        if !self.in_bounds(x, y, z) {
            return None;
        }
        self.get_cell(x as f64, y as f64, z as f64)
    }

    fn uniform_hint(
        &self,
        x0: u32,
        y0: u32,
        z0: u32,
        size: u32,
    ) -> Option<Result<Option<u16>, ()>> {
        let x1 = x0 + size;
        let y1 = y0 + size;
        let z1 = z0 + size;

        let y0_f = y0 as f64;
        let y1_f = y1 as f64;

        // 1. Check Floor Uniformity
        // If the entire chunk is below the floor, it is solid dirt/stone
        if y1_f <= self.floor_height {
            // Simplified: just return Dirt if strictly below floor
            return Some(Ok(Some(ca16::pack(CellType::Dirt, 0, ca16::QTY_MAX))));
        }

        // 2. Check Sky/Air Uniformity
        // Bounding box of the sphere
        let max_r = self.radius + self.noise_strength;
        let min_sphere_y = self.center_y - max_r;
        let max_sphere_y = self.center_y + max_r;
        let min_sphere_x = self.center_x - max_r;
        let max_sphere_x = self.center_x + max_r;
        let min_sphere_z = self.center_z - max_r;
        let max_sphere_z = self.center_z + max_r;

        // If we are above the floor...
        if y0_f >= self.floor_height {
            // And we do not intersect the sphere's bounding box...
            let intersect_x = (x0 as f64) < max_sphere_x && (x1 as f64) > min_sphere_x;
            let intersect_y = (y0 as f64) < max_sphere_y && (y1 as f64) > min_sphere_y;
            let intersect_z = (z0 as f64) < max_sphere_z && (z1 as f64) > min_sphere_z;

            if !intersect_x || !intersect_y || !intersect_z {
                // It's empty air
                return Some(Ok(None));
            }
        }

        // 3. Check Water Uniformity (Deep inside the sphere)
        // If the chunk is fully contained within the "safe" radius of the sphere (radius - noise)
        let safe_r = (self.radius - self.noise_strength).max(0.0);
        let mut all_in = true;
        for c_x in [x0, x1] {
            for c_y in [y0, y1] {
                for c_z in [z0, z1] {
                    let dx = (c_x as f64) - self.center_x;
                    let dy = (c_y as f64) - self.center_y;
                    let dz = (c_z as f64) - self.center_z;
                    if dx * dx + dy * dy + dz * dz >= safe_r * safe_r {
                        all_in = false;
                        break;
                    }
                }
                if !all_in {
                    break;
                }
            }
            if !all_in {
                break;
            }
        }

        if all_in {
            return Some(Ok(Some(ca16::pack(CellType::Water, 0, ca16::QTY_MAX))));
        }

        // Mixed content
        Some(Err(()))
    }

    fn fill_optimized(&self, x0: u32, y0: u32, z0: u32, buffer: &mut [u16]) -> bool {
        self.fill_buffer_optimized(x0, y0, z0, buffer);
        true
    }
}
