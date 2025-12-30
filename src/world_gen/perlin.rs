// --- Perlin World ---

use noise::{NoiseFn, Perlin};

use crate::{
    ca::ca16::{self, CellType},
    svo::VoxelSource,
    utils::spread_bits,
};

pub struct PerlinWorld {
    pub requested_size: u32,
    pub terrain_scale: f64,
    pub height_fraction: f64,
    pub cave_scale: f64,
    pub cave_threshold: f64,
    pub height_octaves: u32,
    pub height_persistence: f64,
    pub height_lacunarity: f64,
    pub cave_octaves: u32,
    pub cave_persistence: f64,
    pub cave_lacunarity: f64,
    h2d: Perlin,
    c3d: Perlin,
}

impl PerlinWorld {
    pub fn new(
        requested_size: u32,
        seed: u32,
        terrain_scale: f64,
        height_fraction: f64,
        cave_scale: f64,
        cave_threshold: f64,
    ) -> Self {
        Self {
            requested_size,
            terrain_scale,
            height_fraction,
            cave_scale,
            cave_threshold,
            height_octaves: 5,
            height_persistence: 0.5,
            height_lacunarity: 2.0,
            cave_octaves: 4,
            cave_persistence: 0.5,
            cave_lacunarity: 2.0,
            h2d: Perlin::new(seed),
            c3d: Perlin::new(seed.wrapping_mul(1664525).wrapping_add(1013904223)),
        }
    }

    #[inline]
    fn in_bounds(&self, x: u32, y: u32, z: u32) -> bool {
        x < self.requested_size && y < self.requested_size && z < self.requested_size
    }

    #[inline]
    fn height_at(&self, x: f64, z: f64) -> f64 {
        let s = self.requested_size as f64;
        let h_max = (self.height_fraction.clamp(0.0, 1.0) * s).max(1.0);
        let n = fbm2d(
            &self.h2d,
            x,
            z,
            self.terrain_scale / s,
            self.height_octaves,
            self.height_lacunarity,
            self.height_persistence,
        );
        ((n * 0.5 + 0.75) * h_max).clamp(0.0, s - 1.0)
    }

    // Optimization: Use stack array for heights instead of Vec allocation
    pub fn fill_buffer_optimized(&self, x0: u32, y0: u32, z0: u32, buffer: &mut [u16]) {
        let s = self.requested_size as f64;
        let terrain_scale = self.terrain_scale / s;
        let water_level = s * 0.2;

        // Use a fixed-size array on stack since size is always 16 here
        let mut heights = [0.0f64; 256];

        // 1. Precompute Heights (SIMD-friendly loop)
        for lz in 0..16 {
            let z_base = lz * 16;
            for lx in 0..16 {
                let gx = (x0 + lx) as f64;
                let gz = (z0 + lz) as f64;
                let h_max = (self.height_fraction.clamp(0.0, 1.0) * s).max(1.0);
                let n = fbm2d(
                    &self.h2d,
                    gx,
                    gz,
                    terrain_scale,
                    self.height_octaves,
                    self.height_lacunarity,
                    self.height_persistence,
                );
                heights[(z_base + lx) as usize] = ((n * 0.5 + 0.75) * h_max).clamp(0.0, s - 1.0);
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
                    // Optimization: Check quick reject before calculating Morton index
                    if gy > h + 10.0 && gy > water_level && self.cave_scale <= 0.0 {
                        // Default is 0, so if buffer was zeroed we can skip write,
                        // but careful if buffer is reused dirty.
                        // Assuming ws.ensure_size zeros it or we write 0:
                        let idx = col_idx_base | (spread_bits(ly) << 1);
                        buffer[idx as usize] = 0;
                        continue;
                    }

                    let idx = col_idx_base | (spread_bits(ly) << 1);
                    let mut solid = gy <= h;

                    if solid && self.cave_scale > 0.0 {
                        let n3 = fbm3d(
                            &self.c3d,
                            (x0 + lx) as f64,
                            gy,
                            (z0 + lz) as f64,
                            self.cave_scale / s,
                            self.cave_octaves,
                            2.0,
                            0.5,
                        );
                        if n3 > self.cave_threshold {
                            solid = false;
                        }
                    }

                    if solid {
                        let age = self.get_age((x0 + lx) as f64, gy, (z0 + lz) as f64);
                        if h <= gy + 1.0 {
                            buffer[idx as usize] = ca16::pack(CellType::Veget, 0, age);
                        } else if gy >= h - 4.0 {
                            buffer[idx as usize] = ca16::pack(CellType::Dirt, 0, age);
                        } else {
                            buffer[idx as usize] = ca16::pack(CellType::Stone, 0, age);
                        }
                    } else {
                        buffer[idx as usize] = if gy <= water_level {
                            ca16::pack(CellType::Water, 0, ca16::QTY_MAX)
                        } else {
                            0
                        };
                    }
                }
            }
        }
    }

    /// Calculates a random afe (0-500) based on 3D position using Perlin noise.
    #[inline]
    fn get_age(&self, x: f64, y: f64, z: f64) -> u16 {
        let freq = 0.8; // Frequency
                        // Offset coordinates to sample different noise than the caves
        let nx = x * freq + 5200.0;
        let ny = y * freq + 1900.0;
        let nz = z * freq + 3100.0;

        let n = self.c3d.get([nx, ny, nz]); // -1.0 to 1.0
        let norm = (n + 1.0) * 0.5; // 0.0 to 1.0

        (norm * 200.0).clamp(0.0, 100.0) as u16
    }
}

impl VoxelSource for PerlinWorld {
    fn voxel(&self, x: u32, y: u32, z: u32) -> Option<u16> {
        if !self.in_bounds(x, y, z) {
            return None;
        }
        let yf = y as f64;
        let s = self.requested_size as f64;

        // Quick rejection for sky
        if yf > s * self.height_fraction.max(0.0) + (s * 0.1) {
            return None;
        }

        let h = self.height_at(x as f64, z as f64);
        let mut solid = yf <= h;

        if solid && self.cave_scale > 0.0 {
            let n3 = fbm3d(
                &self.c3d,
                x as f64,
                yf,
                z as f64,
                self.cave_scale / s,
                self.cave_octaves,
                self.cave_lacunarity,
                self.cave_persistence,
            );
            if n3 > self.cave_threshold {
                solid = false;
            }
        }

        if solid {
            let age = self.get_age(x as f64, yf, z as f64);
            if h <= yf + 1.0 {
                Some(ca16::pack(CellType::Veget, 0, age))
            } else if yf >= h - 4.0 {
                Some(ca16::pack(CellType::Dirt, 0, age))
            } else {
                Some(ca16::pack(CellType::Stone, 0, age))
            }
        } else {
            if yf <= s * 0.2 {
                Some(ca16::pack(CellType::Water, 0, ca16::QTY_MAX))
            } else {
                None
            }
        }
    }

    /// CRITICAL OPTIMIZATION RESTORED:
    /// Sampling hint to reject large solid blocks or large air blocks without deep recursion.
    fn uniform_hint(
        &self,
        x0: u32,
        y0: u32,
        z0: u32,
        size: u32,
    ) -> Option<Result<Option<u16>, ()>> {
        let allow_solid = self.cave_scale == 0.0;

        // 1. Bounds Check
        if x0 >= self.requested_size || z0 >= self.requested_size {
            return Some(Ok(None));
        }

        let x1 = (x0 + size - 1).min(self.requested_size - 1);
        let z1 = (z0 + size - 1).min(self.requested_size - 1);
        let y_bottom = y0 as f64;
        let y_top = (y0 + size - 1) as f64;

        let s = self.requested_size as f64;
        let max_possible_h = s * self.height_fraction.max(0.0) + (s * 0.1);

        // 2. Fast Sky Rejection
        if y_bottom > max_possible_h {
            return Some(Ok(None));
        }

        // 3. Sampling Grid
        // We only sample a coarse grid of heights to estimate the min/max height in this chunk.
        // For chunks <= 32, we don't hint because the overhead of hinting rivals just building it.
        if size < 32 {
            return None;
        }

        let grid_steps = if size >= 256 { 5 } else { 3 }; // 5x5 or 3x3 samples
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
                if h < min_h {
                    min_h = h;
                }
                if h > max_h {
                    max_h = h;
                }
            }
        }

        // Pad the height bounds slightly to account for Perlin frequency variance between sample points
        // (The '10.0' is a heuristic safety margin)
        if y_bottom > max_h + 10.0 {
            // Entirely above highest terrain point -> Empty Air (or water)
            if y_bottom > s * 0.2 {
                return Some(Ok(None));
            }
        }

        // Entirely below lowest terrain point -> Solid Stone
        // (Only safe if no caves are generated, OR if we accept caves might be missed in "Solid" hints.
        // If caves are enabled, we technically can't promise Uniform Solid, only Uniform-ish.
        // But usually, we only return Solid hint if caves are disabled or we are VERY deep).
        if allow_solid {
            if y_top < min_h - 10.0 {
                return Some(Ok(Some(ca16::pack(CellType::Stone, 0, ca16::QTY_MAX))));
            }
        }

        // Mixed content
        Some(Err(()))
    }
}

// Private Noise helpers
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

#[inline]
fn fbm3d(
    n: &Perlin,
    x: f64,
    y: f64,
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
        sum += amp * n.get([x * freq, y * freq, z * freq]);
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
