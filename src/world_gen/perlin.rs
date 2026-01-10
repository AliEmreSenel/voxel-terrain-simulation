// --- Perlin World ---

use clap::Args;
use noise::{NoiseFn, Perlin};

use crate::{
    ca::ca16::{self, CellType},
    svo::VoxelSource,
    utils::spread_bits,
    GlobalConfig,
};

#[derive(Args, Debug, Clone, Default)]
pub struct PerlinConfig {
    #[arg(long = "perlin-terrain-scale", default_value_t = 1.0)] // range: 0.0..4.0
    pub terrain_scale: f64,

    #[arg(long = "perlin-height-scale", default_value_t = 2.0)] // range: 0.0..3.0
    pub height_scale: f64,

    #[arg(long = "perlin-height-bias", default_value_t = 0.1)] // range: -1.0..1.0
    pub height_bias: f64,
}

pub struct PerlinWorld {
    pub requested_size: u32,
    pub terrain_scale: f64,
    pub height_fraction: f64,
    pub height_octaves: u32,
    pub height_persistence: f64,
    pub height_lacunarity: f64,
    pub height_bias: f64,
    pub water_level: f64, // Calculated peak-relative level
    h2d: Perlin,
    c3d: Perlin,
}

pub fn create(global: &GlobalConfig, local: &PerlinConfig) -> PerlinWorld {
    PerlinWorld::new(
        global.size,
        global.seed,
        local.terrain_scale,
        local.height_scale,
        local.height_bias,
    )
}

impl PerlinWorld {
    pub fn new(
        requested_size: u32,
        seed: u32,
        terrain_scale: f64,
        height_fraction: f64,
        height_bias: f64,
    ) -> Self {
        let h2d = Perlin::new(seed);
        let c3d = Perlin::new(seed.wrapping_mul(1664525).wrapping_add(1013904223));
        let octaves = u32::BITS - requested_size.leading_zeros();
        let s = requested_size as f64;

        // --- Global Peak Detection ---
        // Coarsely sample the terrain to find the highest point
        let mut global_max_h = 0.0f64;
        let samples = 64;
        for z in 0..samples {
            for x in 0..samples {
                let gx = (x as f64 / samples as f64) * s;
                let gz = (z as f64 / samples as f64) * s;
                let h_max_range = (height_fraction * s).max(1.0);
                let n = fbm2d(&h2d, gx, gz, terrain_scale / s, octaves, 2.0, 0.5);
                let h = ((n * 0.5 + height_bias) * h_max_range).clamp(0.0, s - 1.0);
                if h > global_max_h {
                    global_max_h = h;
                }
            }
        }

        // Logic: 2 voxels above highest peak, aligned to nearest 2 voxels
        let water_level = ((global_max_h + 2.0) / 2.0).round() * 2.0;

        Self {
            requested_size,
            terrain_scale,
            height_fraction,
            height_bias,
            height_octaves: octaves,
            height_persistence: 0.5,
            height_lacunarity: 2.0,
            water_level,
            h2d,
            c3d,
        }
    }

    #[inline]
    fn in_bounds(&self, x: u32, y: u32, z: u32) -> bool {
        x < self.requested_size && y < self.requested_size && z < self.requested_size
    }

    #[inline]
    fn height_at(&self, x: f64, z: f64) -> f64 {
        let s = self.requested_size as f64;
        let h_max = (self.height_fraction * s).max(1.0);
        let n = fbm2d(
            &self.h2d,
            x,
            z,
            self.terrain_scale / s,
            self.height_octaves,
            self.height_lacunarity,
            self.height_persistence,
        );
        ((n * 0.5 + self.height_bias) * h_max).clamp(0.0, s - 1.0)
    }

    pub fn fill_buffer_optimized(&self, x0: u32, y0: u32, z0: u32, buffer: &mut [u16]) {
        let mut heights = [0.0f64; 256];

        // 1. Precompute Heights
        for lz in 0..16 {
            let z_base = lz * 16;
            for lx in 0..16 {
                let gx = (x0 + lx) as f64;
                let gz = (z0 + lz) as f64;
                heights[(z_base + lx) as usize] = self.height_at(gx, gz);
            }
        }

        // 2. Fill Buffer
        for lz in 0..16 {
            let z_idx_part = spread_bits(lz) << 2;
            for lx in 0..16 {
                let x_idx_part = spread_bits(lx);
                let h = heights[(lz * 16 + lx) as usize];
                let col_idx_base = z_idx_part | x_idx_part;

                for ly in 0..16 {
                    let gy = (y0 + ly) as f64;
                    let idx = (col_idx_base | (spread_bits(ly) << 1)) as usize;

                    // Optimization: Quick reject sky above water layer and terrain
                    if gy > h + 1.0 && gy >= self.water_level + 1.0 {
                        buffer[idx] = 0;
                        continue;
                    }

                    if gy <= h {
                        let age = self.get_age((x0 + lx) as f64, gy, (z0 + lz) as f64);
                        if h <= gy + 1.0 {
                            buffer[idx] = ca16::pack(CellType::Veget, 0, age);
                        } else if gy >= h - 4.0 {
                            buffer[idx] = ca16::pack(CellType::Dirt, 0, age);
                        } else {
                            buffer[idx] = ca16::pack(CellType::Stone, 0, age);
                        }
                    } else {
                        // Flat 2-voxel water layer
                        if gy >= self.water_level && gy < self.water_level + 1.0 {
                            buffer[idx] = ca16::pack(CellType::Water, 0, ca16::QTY_MAX);
                        } else {
                            buffer[idx] = 0;
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn get_age(&self, x: f64, y: f64, z: f64) -> u16 {
        let freq = 0.8;
        let nx = x * freq + 5200.0;
        let ny = y * freq + 1900.0;
        let nz = z * freq + 3100.0;

        let n = self.c3d.get([nx, ny, nz]);
        let norm = (n + 1.0) * 0.5;

        (norm * 200.0).clamp(0.0, 100.0) as u16
    }
}

impl VoxelSource for PerlinWorld {
    fn voxel(&self, x: u32, y: u32, z: u32) -> Option<u16> {
        if !self.in_bounds(x, y, z) {
            return None;
        }
        let yf = y as f64;
        let h = self.height_at(x as f64, z as f64);

        if yf <= h {
            let age = self.get_age(x as f64, yf, z as f64);
            if h <= yf + 1.0 {
                Some(ca16::pack(CellType::Veget, 0, age))
            } else if yf >= h - 4.0 {
                Some(ca16::pack(CellType::Dirt, 0, age))
            } else {
                Some(ca16::pack(CellType::Stone, 0, age))
            }
        } else {
            // Flat water layer
            if yf >= self.water_level && yf < self.water_level + 1.0 {
                Some(ca16::pack(CellType::Water, 0, ca16::QTY_MAX))
            } else {
                None
            }
        }
    }

    fn fill_optimized(&self, x0: u32, y0: u32, z0: u32, buffer: &mut [u16]) -> bool {
        self.fill_buffer_optimized(x0, y0, z0, buffer);
        true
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

        let y_bottom = y0 as f64;
        let y_top = (y0 + size) as f64; // Exclusive upper bound

        // Fast rejection for sky (above peak and water layer)
        if y_bottom > self.water_level + 1.0
            && y_bottom > (self.requested_size as f64 * self.height_fraction + 10.0)
        {
            return Some(Ok(None));
        }

        if size < 32 {
            return None;
        }

        let x1 = (x0 + size - 1).min(self.requested_size - 1);
        let z1 = (z0 + size - 1).min(self.requested_size - 1);

        let grid_steps = if size >= 256 { 5 } else { 3 };
        let gx = (grid_steps - 1) as f64;
        let step_x = (x1.saturating_sub(x0).max(1)) as f64 / gx;
        let step_z = (z1.saturating_sub(z0).max(1)) as f64 / gx;

        let mut min_h = f64::INFINITY;
        let mut max_h = f64::NEG_INFINITY;

        for iz in 0..grid_steps {
            for ix in 0..grid_steps {
                let h = self.height_at(
                    (x0 as f64) + (ix as f64) * step_x,
                    (z0 as f64) + (iz as f64) * step_z,
                );
                min_h = min_h.min(h);
                max_h = max_h.max(h);
            }
        }

        // Entirely above terrain and not intersecting the water plane
        if y_bottom > max_h + 1.0
            && (y_top <= self.water_level || y_bottom >= self.water_level + 1.0)
        {
            return Some(Ok(None));
        }

        // Entirely inside the deep stone layer
        if y_top < min_h - 10.0 {
            return Some(Ok(Some(ca16::pack(CellType::Stone, 0, ca16::QTY_MAX))));
        }

        Some(Err(()))
    }
}

#[inline]
fn fbm2d(
    n: &Perlin,
    x: f64,
    z: f64,
    base_freq: f64,
    octaves: u32,
    lacunarity: f64,
    gain: f64,
) -> f64 {
    let mut freq = base_freq.max(f64::EPSILON);
    let mut amp = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    for _ in 0..octaves {
        sum += amp * n.get([x * freq, z * freq]);
        norm += amp;
        freq *= lacunarity;
        amp *= gain;
    }
    if norm > 0.0 {
        sum / norm
    } else {
        0.0
    }
}
