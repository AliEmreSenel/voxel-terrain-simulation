use crate::ca::ca16;
use crate::svo::Svo;
use glam::IVec3;

use super::cache::ChunkCache;
use super::data::{Chunk, CHUNK_SIZE, CHUNK_SIZE_I32};
use super::scheduler::SparseScheduler;

pub struct SparseWorkspace {
    pub cache: ChunkCache,
    pub world_size: u32,
    pub chunks_per_axis: u32,
    svo_snapshot: Option<Svo>,
    pub scheduler: SparseScheduler,
    pub processing_queue: Vec<(IVec3, usize)>,
    hot_slot: i32,
    hot_coords: IVec3,
}

impl SparseWorkspace {
    pub fn new(world_size: u32) -> Self {
        let chunks_per_axis = (world_size + CHUNK_SIZE - 1) / CHUNK_SIZE;
        let total_chunks = (chunks_per_axis * chunks_per_axis * chunks_per_axis) as usize;
        let cache_size = total_chunks.min(8192);
        
        let mut scheduler = SparseScheduler::new();
        scheduler.world_size = world_size;
        
        Self {
            cache: ChunkCache::with_capacity(cache_size),
            world_size,
            chunks_per_axis,
            svo_snapshot: None,
            scheduler,
            processing_queue: Vec::with_capacity(4096),
            hot_slot: -1,
            hot_coords: IVec3::ZERO,
        }
    }

    pub fn default_new() -> Self {
        Self::new(256)
    }

    pub fn init(&mut self, svo: &Svo) {
        let world_size = svo.padded_size;
        
        if self.world_size != world_size {
            self.world_size = world_size;
            self.chunks_per_axis = (world_size + CHUNK_SIZE - 1) / CHUNK_SIZE;
            
            let total_chunks = (self.chunks_per_axis * self.chunks_per_axis * self.chunks_per_axis) as usize;
            let cache_size = total_chunks.min(8192);
            
            self.cache.resize(cache_size);
        }
        
        self.cache.clear();
        self.svo_snapshot = Some(svo.clone());
        self.scheduler.init(world_size);
        self.hot_slot = -1;
    }

    #[inline(always)]
    pub fn world_to_chunk(x: i32, y: i32, z: i32) -> IVec3 {
        IVec3::new(
            x.div_euclid(CHUNK_SIZE_I32),
            y.div_euclid(CHUNK_SIZE_I32),
            z.div_euclid(CHUNK_SIZE_I32),
        )
    }

    #[inline(always)]
    pub fn world_to_local(x: i32, y: i32, z: i32) -> (u32, u32, u32) {
        (
            x.rem_euclid(CHUNK_SIZE_I32) as u32,
            y.rem_euclid(CHUNK_SIZE_I32) as u32,
            z.rem_euclid(CHUNK_SIZE_I32) as u32,
        )
    }

    #[inline(always)]
    pub fn chunk_to_world(chunk: IVec3) -> IVec3 {
        chunk * CHUNK_SIZE_I32
    }

    #[inline]
    pub fn get_voxel(&mut self, x: i32, y: i32, z: i32) -> u16 {
        if x < 0 || y < 0 || z < 0 
            || x >= self.world_size as i32 
            || y >= self.world_size as i32 
            || z >= self.world_size as i32 
        {
            return 0;
        }

        let chunk_coords = Self::world_to_chunk(x, y, z);
        let (lx, ly, lz) = Self::world_to_local(x, y, z);

        if self.hot_slot >= 0 && self.hot_coords == chunk_coords {
            if let Some(chunk) = self.cache.get_by_slot(self.hot_slot as usize) {
                return chunk.get(lx, ly, lz);
            }
        }

        self.ensure_chunk_loaded(chunk_coords);

        if let Some(slot_idx) = self.cache.get_slot(chunk_coords) {
            self.hot_slot = slot_idx as i32;
            self.hot_coords = chunk_coords;
            if let Some(chunk) = self.cache.get_by_slot(slot_idx) {
                return chunk.get(lx, ly, lz);
            }
        }
        
        0
    }

    pub fn set_voxel(&mut self, x: i32, y: i32, z: i32, value: u16) {
        if x < 0 || y < 0 || z < 0 
            || x >= self.world_size as i32 
            || y >= self.world_size as i32 
            || z >= self.world_size as i32 
        {
            return;
        }

        let chunk_coords = Self::world_to_chunk(x, y, z);
        let (lx, ly, lz) = Self::world_to_local(x, y, z);

        self.ensure_chunk_loaded(chunk_coords);

        self.hot_slot = -1;
        
        if let Some(chunk) = self.cache.get_mut(chunk_coords) {
            chunk.set(lx, ly, lz, value);
        }
    }

    #[inline]
    fn ensure_chunk_loaded(&mut self, chunk_coords: IVec3) {
        if self.hot_slot >= 0 && self.hot_coords == chunk_coords {
            return;
        }
        
        if self.cache.is_loaded(chunk_coords) {
            return;
        }

        self.hot_slot = -1;

        let chunk = self.load_chunk_from_svo(chunk_coords);
        
        if let Some(evicted) = self.cache.insert(chunk) {
            self.flush_chunk_to_svo(&evicted);
        }
    }

    pub fn load_chunk_from_svo(&self, chunk_coords: IVec3) -> Chunk {
        let mut chunk = Chunk::new(chunk_coords);
        
        if let Some(ref svo) = self.svo_snapshot {
            if let Some(root) = svo.root {
                let world_base = Self::chunk_to_world(chunk_coords);
                let x0 = world_base.x as u32;
                let y0 = world_base.y as u32;
                let z0 = world_base.z as u32;

                self.extract_chunk_from_svo(svo, root, 0, 0, 0, svo.padded_size, &mut chunk, x0, y0, z0);
            }
        }

        chunk.recompute_has_content();
        chunk
    }

    fn extract_chunk_from_svo(
        &self,
        svo: &Svo,
        node_idx: u32,
        nx: u32, ny: u32, nz: u32,
        size: u32,
        chunk: &mut Chunk,
        cx0: u32, cy0: u32, cz0: u32,
    ) {
        let chunk_max_x = cx0 + CHUNK_SIZE - 1;
        let chunk_max_y = cy0 + CHUNK_SIZE - 1;
        let chunk_max_z = cz0 + CHUNK_SIZE - 1;
        let node_max_x = nx + size - 1;
        let node_max_y = ny + size - 1;
        let node_max_z = nz + size - 1;

        if nx > chunk_max_x || node_max_x < cx0 
            || ny > chunk_max_y || node_max_y < cy0 
            || nz > chunk_max_z || node_max_z < cz0 
        {
            return;
        }

        if node_idx as usize >= svo.nodes.len() {
            return;
        }

        let node = svo.nodes[node_idx as usize];

        if node.tag == 1 {
            let val = node.value;
            if ca16::is_air(val) {
                return;
            }

            let start_x = nx.max(cx0);
            let end_x = node_max_x.min(chunk_max_x);
            let start_y = ny.max(cy0);
            let end_y = node_max_y.min(chunk_max_y);
            let start_z = nz.max(cz0);
            let end_z = node_max_z.min(chunk_max_z);

            for z in start_z..=end_z {
                for y in start_y..=end_y {
                    for x in start_x..=end_x {
                        let lx = x - cx0;
                        let ly = y - cy0;
                        let lz = z - cz0;
                        let idx = Chunk::local_to_idx(lx, ly, lz);
                        chunk.data[idx] = val;
                    }
                }
            }
            return;
        }

        let h = size / 2;
        let mut rank = 0u32;
        
        for oct in 0..8 {
            if (node.child_mask & (1 << oct)) != 0 {
                let child_ptr = node.first_child + rank;
                rank += 1;

                if (child_ptr as usize) < svo.children.len() {
                    let child_idx = svo.children[child_ptr as usize];
                    let cnx = nx + if (oct & 1) != 0 { h } else { 0 };
                    let cny = ny + if (oct & 2) != 0 { h } else { 0 };
                    let cnz = nz + if (oct & 4) != 0 { h } else { 0 };
                    
                    self.extract_chunk_from_svo(svo, child_idx, cnx, cny, cnz, h, chunk, cx0, cy0, cz0);
                }
            }
        }
    }

    fn flush_chunk_to_svo(&mut self, _chunk: &Chunk) {
        // This updates our local SVO snapshot
        // The actual SVO rebuild happens when we call finalize()
    }

    pub fn finalize_with_bounds(&mut self, dirty_min: IVec3, dirty_max: IVec3) -> Svo {
        let dirty_chunks = self.cache.flush_dirty();
        
        if dirty_chunks.is_empty() {
            return self.svo_snapshot.clone().unwrap_or_default();
        }

        let base_svo = self.svo_snapshot.as_ref().cloned().unwrap_or_default();
        base_svo.update_from_chunks(&dirty_chunks, dirty_min, dirty_max)
    }
    
    pub fn finalize(&mut self) -> Svo {
        let n = self.world_size;
        self.finalize_with_bounds(IVec3::ZERO, IVec3::splat(n as i32 - 1))
    }

    pub fn update_svo_snapshot(&mut self, new_svo: Svo) {
        self.svo_snapshot = Some(new_svo);
    }
}

impl Default for SparseWorkspace {
    fn default() -> Self {
        Self::default_new()
    }
}
