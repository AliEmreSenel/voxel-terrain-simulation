use crate::GlobalConfig;
use clap::Args;
use noise::{NoiseFn, Perlin};

use crate::{
    ca::ca16::{self, CellType},
    svo::VoxelSource,
};

#[derive(Clone, Copy, Debug)]
struct Blob {
    cx: i32,
    cy: i32,
    cz: i32,
    r: f64,
    // Optimization: Radius squared limits
    max_r_sq: i32,  // If dist_sq > this, definitely outside
    min_r_sq: i32,  // If dist_sq < this, definitely inside (skip noise)
    max_r_int: i32, // Integer radius for fast AABB checks
    // Random offset into the noise field so every blob looks unique
    noise_offset: [f64; 3],
    payload: u16,
}

struct SpatialGrid {
    cell_shift: u32,
    grid_dim: u32,
    cell_offsets: Vec<u32>,
    cell_counts: Vec<u32>,
    cell_indices: Vec<u32>,
}

#[derive(clap::Args, Debug, Clone, Default)]
pub struct DebugConfig {
    #[arg(long = "debug-stone-thickness", default_value_t = 1)]
    pub stone_thickness: u32,
    #[arg(long = "debug-sphere-count", default_value_t = 40)]
    pub sphere_count: u32,
    #[arg(long = "debug-min-radius", default_value_t = 8)]
    pub min_radius: u32,
    #[arg(long = "debug-max-radius", default_value_t = 24)]
    pub max_radius: u32,
}

pub struct DebugWorld {
    pub requested_size: u32,
    pub stone_thickness: u32,
    blobs: Vec<Blob>,
    grid: SpatialGrid,
    // Persistent noise instance for shape distortion
    shape_noise: Perlin,
}

pub fn create(global: &GlobalConfig, local: &DebugConfig) -> DebugWorld {
    DebugWorld::new(
        global.size,
        global.seed,
        local.stone_thickness,
        local.sphere_count,
        local.min_radius,
        local.max_radius,
    )
}
// --- DebugWorld Implementation ---

impl DebugWorld {
    pub fn new(
        requested_size: u32,
        seed: u32,
        stone_thickness: u32,
        blob_count: u32,
        min_radius: u32,
        max_radius: u32,
    ) -> Self {
        // 1. Setup RNGs
        // rng_placement: Used as a PRNG to pick random coordinates/sizes
        let rng_placement = Perlin::new(seed);
        // shape_noise: Used at runtime to distort the blobs
        let shape_noise = Perlin::new(seed.wrapping_add(12345));

        let n = requested_size as i32;

        // Constants for blob shape
        let distortion_factor = 0.4; // Max distortion (+/- 40%)
        let min_factor = 1.0 - distortion_factor;
        let max_factor = 1.0 + distortion_factor;

        // Helper to map noise [-1, 1] to integer range [min, max]
        let get_random = |idx: usize, offset: f64, min: i32, max: i32| -> i32 {
            let x = (idx as f64) * 17.37 + offset;
            let y = (idx as f64) * 0.123;
            // Perlin returns roughly -1.0 to 1.0
            let val = rng_placement.get([x, y]);
            // Normalize to 0.0 - 1.0
            let norm = (val + 1.0) * 0.5;
            let range = (max - min) as f64;
            let result = (min as f64) + (norm * range);
            result.round().clamp(min as f64, max as f64) as i32
        };

        // 2. Generate Blobs
        let mut blobs = Vec::with_capacity(blob_count as usize);

        let weighted_mats = [
            CellType::Dirt,
            CellType::Dirt,
            CellType::Veget,
            CellType::Veget,
            CellType::Stone,
            CellType::Stone,
            CellType::Water,
            CellType::Water,
        ];

        // --- Layer stacking setup (once) ---
        let world_floor = stone_thickness.max(1) as i32;

        let y_scale = 0.001;

        // voxel() uses dy*2, so vertical half-extent is ~r/2.
        // Full vertical height ~ r*max_factor (plus padding); estimate with max_radius for layer sizing.
        let est_blob_height = (((max_radius as f64) * max_factor) * y_scale).ceil() as i32;
        let layer_height = (est_blob_height + 2).max(1);

        // Fit in lower half of world
        let half_h = (n / 2).max(1);
        let max_layers = if half_h > world_floor {
            ((half_h - world_floor) / layer_height).max(1)
        } else {
            1
        };

        if n > 0 {
            for i in 0..(blob_count as usize) {
                let r = get_random(i, 0.0, min_radius as i32, max_radius as i32) as f64;
                let cx = get_random(i, 100.0, 0, n - 1);
                let cz = get_random(i, 300.0, 0, n - 1);

                let blobs_per_layer = ((blob_count as i32 + max_layers - 1) / max_layers).max(1);
                let layer = ((i as i32) / blobs_per_layer).min(max_layers - 1);

                // Per-blob vertical band height estimate (tighter than using max_radius)
                let blob_h = (((r * max_factor) * y_scale).ceil() as i32 + 2).max(1);

                let band_min = world_floor + layer * layer_height;
                let band_max = (band_min + blob_h - 1).min(half_h - 1);

                let cy = if band_max > band_min {
                    get_random(i, 200.0, band_min, band_max)
                } else {
                    band_min
                };

                // Random noise offset
                let nx = get_random(i, 500.0, -10000, 10000) as f64;
                let ny = get_random(i, 600.0, -10000, 10000) as f64;
                let nz = get_random(i, 700.0, -10000, 10000) as f64;

                let mat_idx = get_random(i, 400.0, 0, (weighted_mats.len() - 1) as i32);
                let ty = weighted_mats[mat_idx as usize];

                // Pre-calculate radii for optimization
                let max_r = (r * max_factor).ceil();
                let min_r = (r * min_factor).floor();

                blobs.push(Blob {
                    cx,
                    cy,
                    cz,
                    r,
                    max_r_sq: (max_r * max_r) as i32,
                    min_r_sq: (min_r * min_r) as i32,
                    max_r_int: max_r as i32 + 1, // +1 for safety margin
                    noise_offset: [nx, ny, nz],
                    payload: ca16::pack(ty, 0, ca16::QTY_MAX),
                });
            }
        }

        // 3. Build Spatial Grid
        // Determine grid cell size based on largest possible blob
        // We look at the largest radius requested * distortion
        let largest_possible = (max_radius as f64 * max_factor * 2.0).ceil() as u32;
        let cell_size = (largest_possible.next_power_of_two().max(32)).min(128);

        let cell_shift = cell_size.trailing_zeros();
        let grid_dim = (requested_size + cell_size - 1) / cell_size;
        let cell_count = (grid_dim * grid_dim * grid_dim) as usize;

        let mut counts = vec![0u32; cell_count];

        // Pass 1: Count
        for blob in &blobs {
            iter_blob_cells(blob, cell_size, grid_dim, |idx| {
                if idx < cell_count {
                    counts[idx] += 1;
                }
            });
        }

        // Calculate Offsets
        let mut offsets = vec![0u32; cell_count];
        let mut total_indices = 0;
        for i in 0..cell_count {
            offsets[i] = total_indices;
            total_indices += counts[i];
        }

        // Pass 2: Fill Indices
        let mut indices = vec![0u32; total_indices as usize];
        let mut current_fill = offsets.clone(); // running pointers

        for (b_idx, blob) in blobs.iter().enumerate() {
            iter_blob_cells(blob, cell_size, grid_dim, |idx| {
                if idx < cell_count {
                    let write_pos = current_fill[idx] as usize;
                    indices[write_pos] = b_idx as u32;
                    current_fill[idx] += 1;
                }
            });
        }

        Self {
            requested_size,
            stone_thickness: stone_thickness.max(1),
            blobs,
            grid: SpatialGrid {
                cell_shift,
                grid_dim,
                cell_offsets: offsets,
                cell_counts: counts,
                cell_indices: indices,
            },
            shape_noise,
        }
    }

    #[inline(always)]
    fn get_cell_index(&self, x: u32, y: u32, z: u32) -> Option<usize> {
        if x >= self.requested_size || y >= self.requested_size || z >= self.requested_size {
            return None;
        }
        let gx = x >> self.grid.cell_shift;
        let gy = y >> self.grid.cell_shift;
        let gz = z >> self.grid.cell_shift;
        let dim = self.grid.grid_dim;
        Some((gz * dim * dim + gy * dim + gx) as usize)
    }
}

// --- VoxelSource Trait Implementation ---

impl VoxelSource for DebugWorld {
    #[inline]
    fn voxel(&self, x: u32, y: u32, z: u32) -> Option<u16> {
        if y < self.stone_thickness {
            if x < self.requested_size && z < self.requested_size {
                return Some(ca16::pack(CellType::Stone, 0, ca16::QTY_MAX));
            }
            return None;
        }

        // Fast spatial lookup
        if let Some(cell_idx) = self.get_cell_index(x, y, z) {
            let start = self.grid.cell_offsets[cell_idx] as usize;
            let count = self.grid.cell_counts[cell_idx] as usize;

            if count == 0 {
                return None;
            }

            let (xi, yi, zi) = (x as i32, y as i32, z as i32);
            let end = start + count;

            // Constants for noise calculation
            let noise_scale = 0.08;
            let noise_amp = 0.4;

            // Iterate ONLY blobs in this grid cell
            for &b_idx in &self.grid.cell_indices[start..end] {
                let b = &self.blobs[b_idx as usize];

                // OPTIMIZATION 1: Integer AABB Check
                // Checks if we are roughly near the blob before doing distance math
                if xi < b.cx - b.max_r_int
                    || xi > b.cx + b.max_r_int
                    || yi < b.cy - b.max_r_int
                    || yi > b.cy + b.max_r_int
                    || zi < b.cz - b.max_r_int
                    || zi > b.cz + b.max_r_int
                {
                    continue;
                }

                let dx = xi - b.cx;
                let dy = (yi - b.cy) * 10;
                let dz = zi - b.cz;
                let dist_sq = dx * dx + dy * dy + dz * dz;

                // OPTIMIZATION 2: Outer Rejection
                // If we are outside the maximum possible distorted radius, skip
                if dist_sq > b.max_r_sq {
                    continue;
                }

                // OPTIMIZATION 3: Inner Core Acceptance
                // If we are deep inside the blob (radius * 0.6), we are definitely solid.
                // This skips the expensive sqrt and noise call for 90% of the blob's volume.
                if dist_sq <= b.min_r_sq {
                    return Some(b.payload);
                }

                // --- Expensive "Crust" Check ---
                // We are in the boundary layer where noise determines the surface.
                let dist = (dist_sq as f64).sqrt();

                // Sample noise relative to blob offset
                let nx = (xi as f64 + b.noise_offset[0]) * noise_scale;
                let ny = (yi as f64 + b.noise_offset[1]) * noise_scale;
                let nz = (zi as f64 + b.noise_offset[2]) * noise_scale;

                let noise_val = self.shape_noise.get([nx, ny, nz]); // -1.0 to 1.0

                let effective_radius = b.r + (b.r * noise_amp * noise_val);

                if dist <= effective_radius {
                    return Some(b.payload);
                }
            }
        }
        None
    }

    /// Optimized hint using the spatial grid to reject empty chunks quickly
    fn uniform_hint(
        &self,
        x0: u32,
        y0: u32,
        z0: u32,
        size: u32,
    ) -> Option<Result<Option<u16>, ()>> {
        // 1. Check Stone Floor
        if y0 + size <= self.stone_thickness {
            return Some(Ok(Some(ca16::pack(CellType::Stone, 0, ca16::QTY_MAX))));
        }

        let floor_intersect = y0 < self.stone_thickness;

        // 2. Check Empty Sky via Grid
        let shift = self.grid.cell_shift;
        let dim = self.grid.grid_dim;

        let min_gx = x0 >> shift;
        let max_gx = (x0 + size - 1) >> shift;
        let min_gy = y0 >> shift;
        let max_gy = (y0 + size - 1) >> shift;
        let min_gz = z0 >> shift;
        let max_gz = (z0 + size - 1) >> shift;

        // If out of bounds, it's empty
        if min_gx >= dim || min_gy >= dim || min_gz >= dim {
            return Some(Ok(None));
        }

        let mut has_blobs = false;

        'outer: for gz in min_gz..=max_gz.min(dim - 1) {
            let z_off = gz * dim * dim;
            for gy in min_gy..=max_gy.min(dim - 1) {
                let y_off = gy * dim;
                for gx in min_gx..=max_gx.min(dim - 1) {
                    let idx = (z_off + y_off + gx) as usize;
                    if self.grid.cell_counts[idx] > 0 {
                        has_blobs = true;
                        break 'outer;
                    }
                }
            }
        }

        if !has_blobs && !floor_intersect {
            // Completely empty air
            return Some(Ok(None));
        }

        None
    }
}

// --- Helpers ---

#[inline]
fn iter_blob_cells<F>(b: &Blob, cell_size: u32, grid_dim: u32, mut func: F)
where
    F: FnMut(usize),
{
    // AABB Bounds using the integer max radius
    let r = b.max_r_int;

    let min_x = (b.cx - r).max(0) as u32 / cell_size;
    let max_x = (b.cx + r).max(0) as u32 / cell_size;
    let min_y = (b.cy - r).max(0) as u32 / cell_size;
    let max_y = (b.cy + r).max(0) as u32 / cell_size;
    let min_z = (b.cz - r).max(0) as u32 / cell_size;
    let max_z = (b.cz + r).max(0) as u32 / cell_size;

    let dim = grid_dim;

    for z in min_z..=max_z.min(dim - 1) {
        let z_offset = z * dim * dim;
        for y in min_y..=max_y.min(dim - 1) {
            let y_offset = y * dim;
            for x in min_x..=max_x.min(dim - 1) {
                func((z_offset + y_offset + x) as usize);
            }
        }
    }
}
