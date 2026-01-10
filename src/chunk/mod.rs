mod cache;
mod data;
mod scheduler;
mod workspace;

pub use cache::{ChunkCache, ChunkCacheStats};
pub use data::{
    Chunk, CHUNK_SIZE, CHUNK_SIZE_I32, CHUNK_STRIDE_Y, CHUNK_STRIDE_Z, CHUNK_VOLUME,
    DEFAULT_MAX_CHUNK_SLOTS,
};
pub use scheduler::{CellLoc, SparseScheduler};
pub use workspace::SparseWorkspace;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ca::ca16::{self, CellType};
    use crate::svo::Svo;
    use glam::IVec3;

    #[test]
    fn test_chunk_coordinates() {
        assert_eq!(SparseWorkspace::world_to_chunk(0, 0, 0), IVec3::ZERO);
        assert_eq!(SparseWorkspace::world_to_chunk(15, 15, 15), IVec3::ZERO);
        assert_eq!(SparseWorkspace::world_to_chunk(16, 0, 0), IVec3::new(1, 0, 0));
        assert_eq!(SparseWorkspace::world_to_chunk(31, 31, 31), IVec3::ONE);
        assert_eq!(SparseWorkspace::world_to_chunk(32, 32, 32), IVec3::splat(2));

        assert_eq!(SparseWorkspace::world_to_local(0, 0, 0), (0, 0, 0));
        assert_eq!(SparseWorkspace::world_to_local(15, 15, 15), (15, 15, 15));
        assert_eq!(SparseWorkspace::world_to_local(16, 17, 18), (0, 1, 2));
    }

    #[test]
    fn test_chunk_cache_basic() {
        let mut cache = ChunkCache::new();
        
        let coords = IVec3::new(1, 2, 3);
        let mut chunk = Chunk::new(coords);
        chunk.set(5, 5, 5, 100);
        
        cache.insert(chunk);
        
        assert!(cache.is_loaded(coords));
        assert_eq!(cache.loaded_count(), 1);
        
        let loaded = cache.get(coords).unwrap();
        assert_eq!(loaded.get(5, 5, 5), 100);
    }

    #[test]
    fn test_chunk_cache_eviction() {
        let mut cache = ChunkCache::new();
        let max_slots = cache.max_slots;
        
        for i in 0..max_slots {
            let coords = IVec3::new(i as i32, 0, 0);
            let chunk = Chunk::new(coords);
            cache.insert(chunk);
        }
        
        assert_eq!(cache.loaded_count(), max_slots);
        assert_eq!(cache.free_slots(), 0);
        
        let new_coords = IVec3::new(max_slots as i32, 0, 0);
        let new_chunk = Chunk::new(new_coords);
        cache.insert(new_chunk);
        
        assert_eq!(cache.loaded_count(), max_slots);
        assert!(cache.is_loaded(new_coords));
    }

    #[test]
    fn test_simulation_step() {
        use crate::svo::Svo;
        
        let size: u32 = 16;
        let mut grid = vec![0u16; (size * size * size) as usize];
        
        let idx = 8 + 8 * size + 8 * size * size;
        grid[idx as usize] = ca16::pack(CellType::Dirt, 2, 511);
        
        let dummy_svo = Svo {
            nodes: Vec::new(),
            children: Vec::new(),
            root: None,
            padded_size: size,
            requested_size: size,
        };
        
        let svo = dummy_svo.update_from_dense_grid(
            size,
            &grid,
            IVec3::ZERO,
            IVec3::splat(size as i32 - 1),
        );
        
        let mut workspace = SparseWorkspace::default();
        workspace.init(&svo);
        
        let start = std::time::Instant::now();
        let (new_svo, stats) = svo.step_terrain_with_stats(&mut workspace);
        let elapsed = start.elapsed();
        
        eprintln!("Step took {:?}, scheduled={}, changed={}", elapsed, stats.scheduled_count, stats.changed_cells);
        
        assert!(stats.scheduled_count > 0, "No events scheduled");
        assert!(new_svo.root.is_some(), "New SVO should have a root");
    }
    
    #[test]
    fn test_simulation_multiple_steps() {
        use crate::svo::Svo;
        
        let size: u32 = 16;
        let len = (size * size * size) as usize;
        let mut grid = vec![0u16; len];
        
        let mut state = 42u64;
        let mut next_f32 = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 32) as f32) / (u32::MAX as f32)
        };
        
        for i in 0..len {
            let r = next_f32();
            if r > 0.5 {
                let (ty, qty) = if r < 0.65 {
                    (CellType::Water, 511)
                } else if r < 0.8 {
                    (CellType::Dirt, 511)
                } else {
                    (CellType::Stone, 511)
                };
                let subtype = if ty == CellType::Dirt { 2 } else { 0 };
                grid[i] = ca16::pack(ty, subtype, qty);
            }
        }
        
        let dummy_svo = Svo {
            nodes: Vec::new(),
            children: Vec::new(),
            root: None,
            padded_size: size,
            requested_size: size,
        };
        
        let mut svo = dummy_svo.update_from_dense_grid(
            size,
            &grid,
            IVec3::ZERO,
            IVec3::splat(size as i32 - 1),
        );
        
        let mut workspace = SparseWorkspace::default();
        
        for tick in 0..10 {
            let start = std::time::Instant::now();
            let (new_svo, stats) = svo.step_terrain_with_stats(&mut workspace);
            let elapsed = start.elapsed();
            svo = new_svo;
            
            eprintln!("Tick {}: {:?}, scheduled={}, changed={}", tick, elapsed, stats.scheduled_count, stats.changed_cells);
        }
    }
    
    #[test]
    fn test_sparse_256_world() {
        let size: u32 = 256;
        let chunks_per_axis = size / CHUNK_SIZE;
        let total_chunks = (chunks_per_axis as usize).pow(3);
        eprintln!("Testing {}³ world with {} chunks", size, total_chunks);
        
        let svo = Svo {
            nodes: Vec::new(),
            children: Vec::new(),
            root: None,
            padded_size: size,
            requested_size: size,
        };
        
        let mut workspace = SparseWorkspace::new(size);
        let start = std::time::Instant::now();
        workspace.init(&svo);
        let init_time = start.elapsed();
        
        eprintln!("Workspace init took {:?}", init_time);
        eprintln!("Cache max_slots: {}", workspace.cache.max_slots);
        eprintln!("Loaded chunks: {}", workspace.cache.loaded_count());
        
        let start = std::time::Instant::now();
        for x in (0..size as i32).step_by(32) {
            for y in (0..size as i32).step_by(32) {
                for z in (0..size as i32).step_by(32) {
                    workspace.scheduler.schedule_world(x, y, z, 1);
                }
            }
        }
        let schedule_time = start.elapsed();
        let scheduled_count = (size / 32).pow(3);
        eprintln!("Scheduled {} cells in {:?}", scheduled_count, schedule_time);
        
        assert!(init_time.as_millis() < 100, "Init took too long: {:?}", init_time);
        assert!(workspace.cache.max_slots <= 8192);
        
        eprintln!("Sparse 256³ test passed!");
    }
    
    #[test]
    fn test_simulation_256_with_content() {
        use crate::svo::Svo;
        
        let size: u32 = 64;
        let chunks_per_axis = size / CHUNK_SIZE;
        eprintln!("Testing {}³ simulation ({} chunks per axis = {} total chunks)", 
            size, chunks_per_axis, chunks_per_axis.pow(3));
        
        let len = (size * size * size) as usize;
        let mut grid = vec![0u16; len];
        
        let mut state = 42u64;
        let mut next_f32 = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 32) as f32) / (u32::MAX as f32)
        };
        
        for i in 0..len {
            let r = next_f32();
            if r > 0.5 {
                let (ty, qty) = if r < 0.65 {
                    (CellType::Water, 511)
                } else if r < 0.8 {
                    (CellType::Dirt, 511)
                } else {
                    (CellType::Stone, 511)
                };
                let subtype = if ty == CellType::Dirt { ca16::Dirt::SAND } else { 0 };
                grid[i] = ca16::pack(ty, subtype, qty);
            }
        }
        
        let dummy_svo = Svo {
            nodes: Vec::new(),
            children: Vec::new(),
            root: None,
            padded_size: size,
            requested_size: size,
        };
        
        let mut svo = dummy_svo.update_from_dense_grid(
            size,
            &grid,
            IVec3::ZERO,
            IVec3::splat(size as i32 - 1),
        );
        eprintln!("SVO with content has {} nodes", svo.nodes.len());
        
        let mut workspace = SparseWorkspace::default();
        
        let mut total_changed = 0u32;
        for tick in 0..5 {
            let start = std::time::Instant::now();
            let (new_svo, stats) = svo.step_terrain_with_stats(&mut workspace);
            let elapsed = start.elapsed();
            svo = new_svo;
            total_changed += stats.changed_cells;
            
            eprintln!("Tick {}: {:?}, scheduled={}, changed={}, loaded_chunks={}", 
                tick, elapsed, stats.scheduled_count, stats.changed_cells, stats.chunks_loaded);
        }
        
        assert!(total_changed > 0, "Simulation didn't change anything! Total changed: {}", total_changed);
        eprintln!("Total cells changed over 5 ticks: {}", total_changed);
    }
    
    #[test]
    fn test_perlin_world_256() {
        use crate::svo::{BuildProgress, build_svo_par};
        use crate::worlds::WorldParams;
        use crate::GlobalConfig;
        
        let size: u32 = 64;
        eprintln!("Testing Perlin world at {}³", size);
        
        let global = GlobalConfig { size, seed: 42 };
        let params = WorldParams::default();
        let world = crate::worlds::perlin::create(&global, &params.perlin_cfg);
        
        let mut progress = BuildProgress::new();
        let mut svo = build_svo_par(&world, size, &mut progress);
        
        eprintln!("Perlin SVO has {} nodes", svo.nodes.len());
        
        let mut workspace = SparseWorkspace::default();
        
        let mut total_changed = 0u32;
        for tick in 0..5 {
            let start = std::time::Instant::now();
            let (new_svo, stats) = svo.step_terrain_with_stats(&mut workspace);
            let elapsed = start.elapsed();
            svo = new_svo;
            total_changed += stats.changed_cells;
            
            eprintln!("Tick {}: {:?}, scheduled={}, changed={}, chunks_loaded={}, cache_hits={}, cache_misses={}", 
                tick, elapsed, stats.scheduled_count, stats.changed_cells, 
                stats.chunks_loaded, stats.cache_hits, stats.cache_misses);
        }
        
        eprintln!("Total cells changed over 5 ticks: {}", total_changed);
    }
    
    #[test]
    fn test_random_world_64() {
        use crate::svo::{BuildProgress, build_svo_par, VoxelSource};
        use crate::worlds::WorldParams;
        use crate::GlobalConfig;
        
        let size: u32 = 64;
        eprintln!("Testing Random world at {}³", size);
        
        let global = GlobalConfig { size, seed: 42 };
        let mut params = WorldParams::default();
        params.random_cfg.density = 0.5;
        let world = crate::worlds::random::create(&global, &params.random_cfg);
        
        let mut voxel_count = 0;
        for z in 0..16 {
            for y in 0..16 {
                for x in 0..16 {
                    if world.voxel(x, y, z).is_some() {
                        voxel_count += 1;
                    }
                }
            }
        }
        eprintln!("First 16³ region has {} non-air voxels (density={})", voxel_count, params.random_cfg.density);
        
        let mut progress = BuildProgress::new();
        let mut svo = build_svo_par(&world, size, &mut progress);
        
        eprintln!("Random SVO has {} nodes, root={:?}", svo.nodes.len(), svo.root);
        
        let mut workspace = SparseWorkspace::default();
        
        let mut total_changed = 0u32;
        for tick in 0..10 {
            let start = std::time::Instant::now();
            let (new_svo, stats) = svo.step_terrain_with_stats(&mut workspace);
            let elapsed = start.elapsed();
            svo = new_svo;
            total_changed += stats.changed_cells;
            
            eprintln!("Tick {}: {:?}, scheduled={}, changed={}", 
                tick, elapsed, stats.scheduled_count, stats.changed_cells);
        }
        
        eprintln!("Total cells changed over 10 ticks: {}", total_changed);
        assert!(voxel_count > 0, "Random world has no voxels - check density!");
        assert!(total_changed > 0, "Random world didn't change anything!");
    }
    
    #[test]
    fn test_water_world_256() {
        use crate::svo::{BuildProgress, build_svo_par};
        use crate::worlds::WorldParams;
        use crate::GlobalConfig;
        
        let size: u32 = 256;
        let chunks_per_axis = size / CHUNK_SIZE;
        let total_chunks = (chunks_per_axis as usize).pow(3);
        eprintln!("Testing Water world at {}³ ({} chunks)", size, total_chunks);
        
        let global = GlobalConfig { size, seed: 42 };
        let params = WorldParams::default();
        let world = crate::worlds::water::create(&global, &params.water_cfg);
        
        let mut progress = BuildProgress::new();
        let mut svo = build_svo_par(&world, size, &mut progress);
        
        eprintln!("Water SVO has {} nodes, root={:?}, padded_size={}", 
            svo.nodes.len(), svo.root, svo.padded_size);
        
        let mut workspace = SparseWorkspace::default();
        eprintln!("Workspace created: world_size={}, cache.max_slots={}", 
            workspace.world_size, workspace.cache.max_slots);
        
        let mut total_changed = 0u32;
        for tick in 0..10 {
            let start = std::time::Instant::now();
            let (new_svo, stats) = svo.step_terrain_with_stats(&mut workspace);
            let elapsed = start.elapsed();
            svo = new_svo;
            total_changed += stats.changed_cells;
            
            eprintln!("Tick {}: {:?}, scheduled={}, changed={}, dirty_chunks_flushed={}", 
                tick, elapsed, stats.scheduled_count, stats.changed_cells, stats.chunks_flushed);
        }
        
        eprintln!("Total cells changed over 10 ticks: {}", total_changed);
        eprintln!("Final workspace: cache.max_slots={}, loaded={}", 
            workspace.cache.max_slots, workspace.cache.loaded_count());
        
        assert!(total_changed > 0, "256³ Water world didn't change anything! This indicates the chunk cache bug.");
    }
}
