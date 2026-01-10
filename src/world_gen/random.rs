use crate::GlobalConfig;
use clap::Args;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use crate::{
    ca::ca16::{self, CellType},
    svo::VoxelSource,
};

#[derive(clap::Args, Debug, Clone, Default)]
pub struct RandomConfig {
    /// The probability (0.0 to 1.0) that a block appears at any given coordinate.
    #[arg(long = "random-fill-density", default_value_t = 0.1)]
    pub density: f32,
}

pub struct RandomWorld {
    pub size: u32,
    pub seed: u32,
    // We convert the 0.0-1.0 float density to a u64 threshold for comparison against the hash
    pub density_threshold: u64,
}

pub fn create(global: &GlobalConfig, local: &RandomConfig) -> RandomWorld {
    // Clamp density between 0.0 and 1.0
    let d = local.density.clamp(0.0, 1.0);
    // Map 0.0-1.0 to 0-u64::MAX
    let threshold = (d * u64::MAX as f32) as u64;

    RandomWorld {
        size: global.size,
        seed: global.seed,
        density_threshold: threshold,
    }
}

impl VoxelSource for RandomWorld {
    #[inline]
    fn voxel(&self, x: u32, y: u32, z: u32) -> Option<u16> {
        // 1. Bounds check
        if x >= self.size || y >= self.size || z >= self.size {
            return None;
        }

        // 2. Generate deterministic randomness using standard Hasher
        // We hash the coordinates + seed to get a unique value for this voxel.
        let mut hasher = DefaultHasher::new();
        self.seed.hash(&mut hasher);
        x.hash(&mut hasher);
        y.hash(&mut hasher);
        z.hash(&mut hasher);
        let h = hasher.finish();

        // 3. Check density
        // If the hash is greater than our threshold, this voxel is empty.
        if h > self.density_threshold {
            return None;
        }

        // 4. Determine Block Type
        // We use the same hash `h` to pick a material.
        // We rotate it simply to look at different bits than the density check used.
        let type_select = h.rotate_left(3);

        let cell_type = match type_select % 5 {
            0 => CellType::Dirt,
            1 => CellType::Stone,
            2 => CellType::Veget,
            3 => CellType::Water,
            _ => CellType::Stone,
        };

        Some(ca16::pack(cell_type, 0, ca16::QTY_MAX))
    }

    fn uniform_hint(
        &self,
        _x0: u32,
        _y0: u32,
        _z0: u32,
        _size: u32,
    ) -> Option<Result<Option<u16>, ()>> {
        if self.density_threshold == 0 {
            return Some(Ok(None));
        }
        None
    }
}
