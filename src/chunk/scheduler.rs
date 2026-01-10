use glam::IVec3;
use rustc_hash::FxHashMap;

use super::data::Chunk;
use super::workspace::SparseWorkspace;

const SPARSE_WHEEL_SIZE: usize = 128;
const SPARSE_WHEEL_MASK: usize = SPARSE_WHEEL_SIZE - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CellLoc {
    pub chunk: IVec3,
    pub local_idx: usize,
}

impl CellLoc {
    pub fn new(chunk: IVec3, local_idx: usize) -> Self {
        Self { chunk, local_idx }
    }

    pub fn from_world(x: i32, y: i32, z: i32) -> Self {
        let chunk = SparseWorkspace::world_to_chunk(x, y, z);
        let (lx, ly, lz) = SparseWorkspace::world_to_local(x, y, z);
        let local_idx = Chunk::local_to_idx(lx, ly, lz);
        Self { chunk, local_idx }
    }

    pub fn to_world(&self) -> IVec3 {
        let (lx, ly, lz) = Chunk::idx_to_local(self.local_idx);
        let world_base = SparseWorkspace::chunk_to_world(self.chunk);
        IVec3::new(
            world_base.x + lx as i32,
            world_base.y + ly as i32,
            world_base.z + lz as i32,
        )
    }
}

pub struct SparseScheduler {
    buckets: Vec<Vec<CellLoc>>,
    lookup: FxHashMap<IVec3, u64>,
    scheduled_chunks: FxHashMap<IVec3, u64>,
    pub world_size: u32,
    pub current_tick: u64,
    pub bootstrap_mode: bool,
}

impl SparseScheduler {
    pub fn new() -> Self {
        let mut buckets = Vec::with_capacity(SPARSE_WHEEL_SIZE);
        for _ in 0..SPARSE_WHEEL_SIZE {
            buckets.push(Vec::with_capacity(256));
        }
        Self {
            buckets,
            lookup: FxHashMap::default(),
            scheduled_chunks: FxHashMap::default(),
            world_size: 0,
            current_tick: 0,
            bootstrap_mode: false,
        }
    }

    pub fn init(&mut self, world_size: u32) {
        self.world_size = world_size;
        self.clear();
    }

    pub fn clear(&mut self) {
        self.lookup.clear();
        self.scheduled_chunks.clear();
        for b in &mut self.buckets {
            b.clear();
        }
        self.current_tick = 0;
        self.bootstrap_mode = false;
    }

    #[inline]
    pub fn schedule_chunk(&mut self, chunk_coords: IVec3, delay: u32) {
        let target_tick = self.current_tick + (delay as u64).max(1);
        
        if let Some(&existing) = self.scheduled_chunks.get(&chunk_coords) {
            if existing <= target_tick {
                return;
            }
        }
        
        self.scheduled_chunks.insert(chunk_coords, target_tick);
    }

    #[inline(always)]
    pub fn schedule(&mut self, loc: CellLoc, delay: u32) {
        let world_pos = loc.to_world();
        self.schedule_world(world_pos.x, world_pos.y, world_pos.z, delay);
    }

    #[inline]
    pub fn schedule_world(&mut self, x: i32, y: i32, z: i32, delay: u32) {
        if x < 0 || y < 0 || z < 0 
            || x >= self.world_size as i32 
            || y >= self.world_size as i32 
            || z >= self.world_size as i32 
        {
            return;
        }

        let target_tick = self.current_tick + (delay as u64).max(1);
        let pos = IVec3::new(x, y, z);
        
        if let Some(&existing) = self.lookup.get(&pos) {
            if existing != 0 && existing <= target_tick {
                return;
            }
        }
        
        self.lookup.insert(pos, target_tick);
        let bucket_idx = (target_tick as usize) & SPARSE_WHEEL_MASK;
        self.buckets[bucket_idx].push(CellLoc::from_world(x, y, z));
    }

    #[inline(always)]
    pub fn wake_neighbor(&mut self, x: i32, y: i32, z: i32) {
        self.schedule_world(x, y, z, 1);
    }

    pub fn collect_batch(&mut self, out: &mut Vec<CellLoc>) -> bool {
        self.current_tick += 1;

        let bucket_idx = (self.current_tick as usize) & SPARSE_WHEEL_MASK;
        let bucket = &mut self.buckets[bucket_idx];

        if bucket.is_empty() && self.scheduled_chunks.is_empty() {
            return false;
        }

        out.extend_from_slice(bucket);
        bucket.clear();

        true
    }

    pub fn collect_chunks_for_tick(&mut self, tick: u64) -> Vec<IVec3> {
        let mut ready_chunks = Vec::new();
        
        self.scheduled_chunks.retain(|&chunk, &mut scheduled_tick| {
            if scheduled_tick <= tick {
                ready_chunks.push(chunk);
                false
            } else {
                true
            }
        });
        
        ready_chunks
    }

    pub fn has_scheduled_chunks(&self) -> bool {
        !self.scheduled_chunks.is_empty()
    }

    #[inline]
    pub fn is_valid_event(&self, loc: &CellLoc, tick: u64) -> bool {
        let world_pos = loc.to_world();
        if world_pos.x < 0 || world_pos.y < 0 || world_pos.z < 0 
            || world_pos.x >= self.world_size as i32 
            || world_pos.y >= self.world_size as i32 
            || world_pos.z >= self.world_size as i32 
        {
            return false;
        }
        self.lookup.get(&world_pos).copied() == Some(tick)
    }

    #[inline]
    pub fn clear_lookup(&mut self, loc: &CellLoc) {
        let world_pos = loc.to_world();
        self.lookup.remove(&world_pos);
    }
}

impl Default for SparseScheduler {
    fn default() -> Self {
        Self::new()
    }
}
