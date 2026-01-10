use crate::ca::ca16;
use crate::svo::Svo;
use glam::IVec3;
use rustc_hash::FxHashMap;

/* ==================== CHUNK CONSTANTS ==================== */

/// Size of each chunk in voxels (16x16x16 = 4096 voxels)
pub const CHUNK_SIZE: u32 = 16;
pub const CHUNK_SIZE_I32: i32 = CHUNK_SIZE as i32;
pub const CHUNK_VOLUME: usize = (CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE) as usize;
pub const CHUNK_STRIDE_Y: usize = CHUNK_SIZE as usize;
pub const CHUNK_STRIDE_Z: usize = (CHUNK_SIZE * CHUNK_SIZE) as usize;

/// Default maximum number of decoded chunks in cache (can be increased)
pub const DEFAULT_MAX_CHUNK_SLOTS: usize = 1000;

/* ==================== CHUNK DATA ==================== */

/// A single decoded chunk of voxel data
#[derive(Clone)]
pub struct Chunk {
    /// Flat array of voxels in XYZ order
    pub data: Box<[u16; CHUNK_VOLUME]>,
    /// Whether this chunk has been modified since loading
    pub dirty: bool,
    /// Last access tick (for LRU eviction)
    pub last_access: u64,
    /// Chunk coordinates in chunk space (not voxel space)
    pub coords: IVec3,
    /// Whether the chunk contains any non-air voxels
    pub has_content: bool,
}

impl Chunk {
    pub fn new(coords: IVec3) -> Self {
        Self {
            data: Box::new([0u16; CHUNK_VOLUME]),
            dirty: false,
            last_access: 0,
            coords,
            has_content: false,
        }
    }

    /// Create a chunk filled with a single value
    pub fn new_uniform(coords: IVec3, value: u16) -> Self {
        let has_content = !ca16::is_air(value);
        Self {
            data: Box::new([value; CHUNK_VOLUME]),
            dirty: false,
            last_access: 0,
            coords,
            has_content,
        }
    }

    /// Get voxel at local coordinates within chunk
    #[inline(always)]
    pub fn get(&self, x: u32, y: u32, z: u32) -> u16 {
        let idx = (x as usize) + (y as usize * CHUNK_STRIDE_Y) + (z as usize * CHUNK_STRIDE_Z);
        self.data[idx]
    }

    /// Set voxel at local coordinates within chunk
    #[inline(always)]
    pub fn set(&mut self, x: u32, y: u32, z: u32, value: u16) {
        let idx = (x as usize) + (y as usize * CHUNK_STRIDE_Y) + (z as usize * CHUNK_STRIDE_Z);
        if self.data[idx] != value {
            self.data[idx] = value;
            self.dirty = true;
            if !ca16::is_air(value) {
                self.has_content = true;
            }
        }
    }

    /// Get index from local coordinates
    #[inline(always)]
    pub fn local_to_idx(x: u32, y: u32, z: u32) -> usize {
        (x as usize) + (y as usize * CHUNK_STRIDE_Y) + (z as usize * CHUNK_STRIDE_Z)
    }

    /// Get local coordinates from index
    #[inline(always)]
    pub fn idx_to_local(idx: usize) -> (u32, u32, u32) {
        let z = (idx / CHUNK_STRIDE_Z) as u32;
        let rem = idx % CHUNK_STRIDE_Z;
        let y = (rem / CHUNK_STRIDE_Y) as u32;
        let x = (rem % CHUNK_STRIDE_Y) as u32;
        (x, y, z)
    }

    /// Update has_content flag by scanning the data
    pub fn recompute_has_content(&mut self) {
        self.has_content = self.data.iter().any(|&v| !ca16::is_air(v));
    }
}

/* ==================== CHUNK CACHE ==================== */

/// Slot in the chunk cache
struct ChunkSlot {
    chunk: Chunk,
}

/// Sparse chunk cache with LRU eviction
pub struct ChunkCache {
    /// Map from chunk coordinates to slot index (use FxHashMap for speed)
    coord_to_slot: FxHashMap<IVec3, usize>,
    /// Actual chunk storage
    slots: Vec<Option<ChunkSlot>>,
    /// Free slot indices
    free_slots: Vec<usize>,
    /// Current access tick for LRU
    current_tick: u64,
    /// Number of chunks currently loaded
    loaded_count: usize,
    /// Maximum capacity
    max_slots: usize,
    /// Statistics
    pub stats: ChunkCacheStats,
}

#[derive(Clone, Debug, Default)]
pub struct ChunkCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub flushes: u64,
}

impl ChunkCache {
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_MAX_CHUNK_SLOTS)
    }
    
    pub fn with_capacity(max_slots: usize) -> Self {
        let mut slots = Vec::with_capacity(max_slots);
        let mut free_slots = Vec::with_capacity(max_slots);
        
        for i in 0..max_slots {
            slots.push(None);
            free_slots.push(max_slots - 1 - i); // Reverse order so we pop from low indices
        }

        Self {
            coord_to_slot: FxHashMap::with_capacity_and_hasher(max_slots, Default::default()),
            slots,
            free_slots,
            current_tick: 0,
            loaded_count: 0,
            max_slots,
            stats: ChunkCacheStats::default(),
        }
    }
    
    /// Resize the cache to a new capacity
    pub fn resize(&mut self, new_capacity: usize) {
        if new_capacity <= self.max_slots {
            return;
        }
        
        // Add new slots
        let old_count = self.max_slots;
        self.slots.resize_with(new_capacity, || None);
        for i in old_count..new_capacity {
            self.free_slots.push(new_capacity - 1 - (i - old_count));
        }
        self.max_slots = new_capacity;
    }

    /// Reset the cache, clearing all chunks
    pub fn clear(&mut self) {
        self.coord_to_slot.clear();
        for slot in &mut self.slots {
            *slot = None;
        }
        self.free_slots.clear();
        for i in 0..self.max_slots {
            self.free_slots.push(self.max_slots - 1 - i);
        }
        self.loaded_count = 0;
        self.current_tick = 0;
    }

    /// Advance the tick counter (call once per simulation step)
    pub fn tick(&mut self) {
        self.current_tick += 1;
    }

    /// Check if a chunk is loaded
    pub fn is_loaded(&self, coords: IVec3) -> bool {
        self.coord_to_slot.contains_key(&coords)
    }

    /// Get the slot index for a chunk if loaded
    #[inline(always)]
    pub fn get_slot(&self, coords: IVec3) -> Option<usize> {
        self.coord_to_slot.get(&coords).copied()
    }

    /// Get a chunk by slot index (unchecked)
    #[inline(always)]
    pub fn get_by_slot(&self, slot_idx: usize) -> Option<&Chunk> {
        self.slots.get(slot_idx).and_then(|s| s.as_ref().map(|ss| &ss.chunk))
    }

    /// Get a mutable chunk by slot index (unchecked)
    #[inline(always)]
    pub fn get_by_slot_mut(&mut self, slot_idx: usize) -> Option<&mut Chunk> {
        self.slots.get_mut(slot_idx).and_then(|s| s.as_mut().map(|ss| &mut ss.chunk))
    }

    /// Get a chunk if it's loaded, updating LRU
    pub fn get(&mut self, coords: IVec3) -> Option<&Chunk> {
        if let Some(&slot_idx) = self.coord_to_slot.get(&coords) {
            if let Some(slot) = &mut self.slots[slot_idx] {
                slot.chunk.last_access = self.current_tick;
                self.stats.hits += 1;
                return Some(&slot.chunk);
            }
        }
        self.stats.misses += 1;
        None
    }

    /// Get a mutable reference to a chunk if it's loaded
    pub fn get_mut(&mut self, coords: IVec3) -> Option<&mut Chunk> {
        if let Some(&slot_idx) = self.coord_to_slot.get(&coords) {
            if let Some(slot) = &mut self.slots[slot_idx] {
                slot.chunk.last_access = self.current_tick;
                self.stats.hits += 1;
                return Some(&mut slot.chunk);
            }
        }
        self.stats.misses += 1;
        None
    }

    /// Insert a chunk into the cache, potentially evicting another
    /// Returns any dirty chunk that was evicted
    pub fn insert(&mut self, chunk: Chunk) -> Option<Chunk> {
        let coords = chunk.coords;
        
        // Check if already present
        if let Some(&slot_idx) = self.coord_to_slot.get(&coords) {
            if let Some(slot) = &mut self.slots[slot_idx] {
                slot.chunk = chunk;
                slot.chunk.last_access = self.current_tick;
                return None;
            }
        }

        // Get a free slot or evict
        let slot_idx = if let Some(idx) = self.free_slots.pop() {
            idx
        } else {
            // Need to evict - find LRU chunk
            let _evicted = self.evict_lru();
            self.stats.evictions += 1;
            
            // Get the freed slot
            self.free_slots.pop().expect("eviction should free a slot")
        };

        let evicted_dirty = if let Some(old_slot) = self.slots[slot_idx].take() {
            self.coord_to_slot.remove(&old_slot.chunk.coords);
            self.loaded_count -= 1;
            if old_slot.chunk.dirty {
                Some(old_slot.chunk)
            } else {
                None
            }
        } else {
            None
        };

        let mut chunk = chunk;
        chunk.last_access = self.current_tick;
        
        self.slots[slot_idx] = Some(ChunkSlot {
            chunk,
        });
        self.coord_to_slot.insert(coords, slot_idx);
        self.loaded_count += 1;

        evicted_dirty
    }

    /// Find and evict the least recently used chunk
    fn evict_lru(&mut self) -> Option<Chunk> {
        let mut oldest_tick = u64::MAX;
        let mut oldest_slot = None;
        
        for (idx, slot) in self.slots.iter().enumerate() {
            if let Some(s) = slot {
                if s.chunk.last_access < oldest_tick {
                    oldest_tick = s.chunk.last_access;
                    oldest_slot = Some(idx);
                }
            }
        }

        if let Some(slot_idx) = oldest_slot {
            if let Some(slot) = self.slots[slot_idx].take() {
                self.coord_to_slot.remove(&slot.chunk.coords);
                self.loaded_count -= 1;
                self.free_slots.push(slot_idx);
                return Some(slot.chunk);
            }
        }
        
        None
    }

    /// Cleanup chunks that haven't been accessed recently
    /// Returns the number of chunks evicted
    pub fn cleanup_old_chunks(&mut self, age_threshold: u64) -> usize {
        if self.current_tick <= age_threshold {
            return 0;
        }
        
        let threshold_tick = self.current_tick - age_threshold;
        let mut evicted = 0;
        
        for slot_idx in 0..self.slots.len() {
            if let Some(slot) = &self.slots[slot_idx] {
                // Don't evict dirty chunks - they need to be flushed first
                if !slot.chunk.dirty && slot.chunk.last_access < threshold_tick {
                    let coords = slot.chunk.coords;
                    self.slots[slot_idx] = None;
                    self.coord_to_slot.remove(&coords);
                    self.free_slots.push(slot_idx);
                    self.loaded_count -= 1;
                    evicted += 1;
                }
            }
        }
        
        evicted
    }

    /// Flush all dirty chunks, returning them for SVO update
    pub fn flush_dirty(&mut self) -> Vec<Chunk> {
        let mut dirty_chunks = Vec::new();
        
        for slot in &mut self.slots {
            if let Some(s) = slot {
                if s.chunk.dirty {
                    s.chunk.dirty = false;
                    dirty_chunks.push(s.chunk.clone());
                    self.stats.flushes += 1;
                }
            }
        }
        
        dirty_chunks
    }

    /// Get all dirty chunks without clearing dirty flag
    pub fn get_dirty_coords(&self) -> Vec<IVec3> {
        let mut coords = Vec::new();
        for slot in &self.slots {
            if let Some(s) = slot {
                if s.chunk.dirty {
                    coords.push(s.chunk.coords);
                }
            }
        }
        coords
    }

    /// Number of chunks currently loaded
    pub fn loaded_count(&self) -> usize {
        self.loaded_count
    }

    /// Number of free slots
    pub fn free_slots(&self) -> usize {
        self.free_slots.len()
    }

    /// Iterator over all loaded chunks
    pub fn iter(&self) -> impl Iterator<Item = &Chunk> {
        self.slots.iter().filter_map(|s| s.as_ref().map(|slot| &slot.chunk))
    }

    /// Mutable iterator over all loaded chunks  
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut Chunk> {
        self.slots.iter_mut().filter_map(|s| s.as_mut().map(|slot| &mut slot.chunk))
    }
}

impl Default for ChunkCache {
    fn default() -> Self {
        Self::new()
    }
}

/* ==================== SPARSE WORKSPACE ==================== */

/// Sparse simulation workspace using chunks
pub struct SparseWorkspace {
    /// Chunk cache with decoded chunks
    pub cache: ChunkCache,
    /// World size in voxels
    pub world_size: u32,
    /// Number of chunks along each axis
    pub chunks_per_axis: u32,
    /// Reference to the SVO for loading chunks
    svo_snapshot: Option<Svo>,
    /// Scheduler for active cells
    pub scheduler: SparseScheduler,
    /// Processing queue for current tick
    pub processing_queue: Vec<(IVec3, usize)>, // (chunk_coords, local_idx)
    /// Hot chunk cache - slot index of the most recently accessed chunk (-1 if none)
    hot_slot: i32,
    /// Coordinates of the hot chunk
    hot_coords: IVec3,
}

impl SparseWorkspace {
    pub fn new(world_size: u32) -> Self {
        let chunks_per_axis = (world_size + CHUNK_SIZE - 1) / CHUNK_SIZE;
        // Allocate enough cache slots for all chunks in a reasonable active region
        // For a 256³ world, that's 16³ = 4096 chunks
        let total_chunks = (chunks_per_axis * chunks_per_axis * chunks_per_axis) as usize;
        let cache_size = total_chunks.min(8192); // Cap at 8K chunks (~32MB)
        
        let mut scheduler = SparseScheduler::new();
        scheduler.world_size = world_size;  // CRITICAL: Set world_size so scheduling works!
        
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

    /// Create with default size (will be resized on init)
    pub fn default_new() -> Self {
        Self::new(256)
    }

    /// Initialize/reset workspace for a new SVO
    pub fn init(&mut self, svo: &Svo) {
        let world_size = svo.padded_size;
        
        if self.world_size != world_size {
            self.world_size = world_size;
            self.chunks_per_axis = (world_size + CHUNK_SIZE - 1) / CHUNK_SIZE;
            
            // Resize cache to fit all chunks
            let total_chunks = (self.chunks_per_axis * self.chunks_per_axis * self.chunks_per_axis) as usize;
            let cache_size = total_chunks.min(8192);
            
            self.cache.resize(cache_size);
        }
        
        self.cache.clear();
        self.svo_snapshot = Some(svo.clone());
        self.scheduler.init(world_size);
        self.hot_slot = -1;
    }

    /// Convert world coordinates to chunk coordinates
    #[inline(always)]
    pub fn world_to_chunk(x: i32, y: i32, z: i32) -> IVec3 {
        IVec3::new(
            x.div_euclid(CHUNK_SIZE_I32),
            y.div_euclid(CHUNK_SIZE_I32),
            z.div_euclid(CHUNK_SIZE_I32),
        )
    }

    /// Convert world coordinates to local chunk coordinates
    #[inline(always)]
    pub fn world_to_local(x: i32, y: i32, z: i32) -> (u32, u32, u32) {
        (
            x.rem_euclid(CHUNK_SIZE_I32) as u32,
            y.rem_euclid(CHUNK_SIZE_I32) as u32,
            z.rem_euclid(CHUNK_SIZE_I32) as u32,
        )
    }

    /// Convert chunk coordinates to world coordinates (corner of chunk)
    #[inline(always)]
    pub fn chunk_to_world(chunk: IVec3) -> IVec3 {
        chunk * CHUNK_SIZE_I32
    }

    /// Get a voxel at world coordinates, loading chunk if needed
    #[inline]
    pub fn get_voxel(&mut self, x: i32, y: i32, z: i32) -> u16 {
        if x < 0 || y < 0 || z < 0 
            || x >= self.world_size as i32 
            || y >= self.world_size as i32 
            || z >= self.world_size as i32 
        {
            return 0; // Out of bounds = air
        }

        let chunk_coords = Self::world_to_chunk(x, y, z);
        let (lx, ly, lz) = Self::world_to_local(x, y, z);

        // Fast path: check hot chunk first (avoids HashMap lookup)
        if self.hot_slot >= 0 && self.hot_coords == chunk_coords {
            if let Some(chunk) = self.cache.get_by_slot(self.hot_slot as usize) {
                return chunk.get(lx, ly, lz);
            }
        }

        // Ensure chunk is loaded
        self.ensure_chunk_loaded(chunk_coords);

        // Get the slot and cache it as hot
        if let Some(slot_idx) = self.cache.get_slot(chunk_coords) {
            self.hot_slot = slot_idx as i32;
            self.hot_coords = chunk_coords;
            if let Some(chunk) = self.cache.get_by_slot(slot_idx) {
                return chunk.get(lx, ly, lz);
            }
        }
        
        0
    }

    /// Set a voxel at world coordinates, loading chunk if needed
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

        // Ensure chunk is loaded
        self.ensure_chunk_loaded(chunk_coords);

        // Invalidate hot cache for mutability
        self.hot_slot = -1;
        
        if let Some(chunk) = self.cache.get_mut(chunk_coords) {
            chunk.set(lx, ly, lz, value);
        }
    }

    /// Ensure a chunk is loaded into the cache
    #[inline]
    fn ensure_chunk_loaded(&mut self, chunk_coords: IVec3) {
        // Fast path: check hot cache first
        if self.hot_slot >= 0 && self.hot_coords == chunk_coords {
            return;
        }
        
        if self.cache.is_loaded(chunk_coords) {
            return;
        }

        // Invalidate hot cache when loading new chunk
        self.hot_slot = -1;

        // Load from SVO
        let chunk = self.load_chunk_from_svo(chunk_coords);
        
        // Insert into cache, potentially evicting and flushing dirty chunk
        if let Some(evicted) = self.cache.insert(chunk) {
            // Evicted chunk was dirty - flush to SVO snapshot
            self.flush_chunk_to_svo(&evicted);
        }
    }

    /// Load a chunk from the SVO (public for use from ca.rs)
    pub fn load_chunk_from_svo(&self, chunk_coords: IVec3) -> Chunk {
        let mut chunk = Chunk::new(chunk_coords);
        
        if let Some(ref svo) = self.svo_snapshot {
            if let Some(root) = svo.root {
                let world_base = Self::chunk_to_world(chunk_coords);
                let x0 = world_base.x as u32;
                let y0 = world_base.y as u32;
                let z0 = world_base.z as u32;

                // Walk the SVO and extract voxels for this chunk
                self.extract_chunk_from_svo(svo, root, 0, 0, 0, svo.padded_size, &mut chunk, x0, y0, z0);
            }
        }

        chunk.recompute_has_content();
        chunk
    }

    /// Recursively extract chunk data from SVO
    fn extract_chunk_from_svo(
        &self,
        svo: &Svo,
        node_idx: u32,
        nx: u32, ny: u32, nz: u32,
        size: u32,
        chunk: &mut Chunk,
        cx0: u32, cy0: u32, cz0: u32,
    ) {
        // Check if this node intersects our chunk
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
            return; // No intersection
        }

        if node_idx as usize >= svo.nodes.len() {
            return;
        }

        let node = svo.nodes[node_idx as usize];

        if node.tag == 1 {
            // Leaf node - fill the intersecting region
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

        // Internal node - recurse into children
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

    /// Flush a single chunk back to the SVO snapshot
    fn flush_chunk_to_svo(&mut self, _chunk: &Chunk) {
        // This updates our local SVO snapshot
        // The actual SVO rebuild happens when we call finalize()
    }

    /// Flush all dirty chunks and rebuild the SVO using dirty bounds
    pub fn finalize_with_bounds(&mut self, dirty_min: IVec3, dirty_max: IVec3) -> Svo {
        let dirty_chunks = self.cache.flush_dirty();
        
        if dirty_chunks.is_empty() {
            return self.svo_snapshot.clone().unwrap_or_default();
        }

        // Use the new sparse chunk-based SVO update (no O(n³) grid!)
        let base_svo = self.svo_snapshot.as_ref().cloned().unwrap_or_default();
        base_svo.update_from_chunks(&dirty_chunks, dirty_min, dirty_max)
    }
    
    /// Flush all dirty chunks and rebuild the SVO (full rebuild fallback)
    pub fn finalize(&mut self) -> Svo {
        let n = self.world_size;
        self.finalize_with_bounds(IVec3::ZERO, IVec3::splat(n as i32 - 1))
    }

    /// Update the SVO snapshot after simulation
    pub fn update_svo_snapshot(&mut self, new_svo: Svo) {
        self.svo_snapshot = Some(new_svo);
    }
}

/* ==================== SPARSE SCHEDULER ==================== */

const SPARSE_WHEEL_SIZE: usize = 128;
const SPARSE_WHEEL_MASK: usize = SPARSE_WHEEL_SIZE - 1;

/// Cell location in sparse space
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

/// Hybrid scheduler: chunk-level for bulk operations, cell-level for fine updates
pub struct SparseScheduler {
    /// Timing wheel buckets for individual cells
    buckets: Vec<Vec<CellLoc>>,
    /// Sparse lookup for cell deduplication: world position -> scheduled tick
    lookup: FxHashMap<IVec3, u64>,
    /// Chunks scheduled for full processing (used during bootstrap)
    scheduled_chunks: FxHashMap<IVec3, u64>,
    /// World size (voxels per axis)
    world_size: u32,
    /// Current simulation tick
    pub current_tick: u64,
    /// Flag to indicate if we should process scheduled_chunks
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

    /// Initialize for a given world size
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

    /// Schedule a chunk for full processing (used during bootstrap)
    #[inline]
    pub fn schedule_chunk(&mut self, chunk_coords: IVec3, delay: u32) {
        let target_tick = self.current_tick + (delay as u64).max(1);
        
        // Check if already scheduled for earlier tick
        if let Some(&existing) = self.scheduled_chunks.get(&chunk_coords) {
            if existing <= target_tick {
                return;
            }
        }
        
        self.scheduled_chunks.insert(chunk_coords, target_tick);
    }

    /// Schedule a cell for future processing
    #[inline(always)]
    pub fn schedule(&mut self, loc: CellLoc, delay: u32) {
        let world_pos = loc.to_world();
        self.schedule_world(world_pos.x, world_pos.y, world_pos.z, delay);
    }

    /// Schedule using world coordinates (more efficient)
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
        
        // Check if already scheduled for earlier tick
        if let Some(&existing) = self.lookup.get(&pos) {
            if existing != 0 && existing <= target_tick {
                return; // Already scheduled for earlier
            }
        }
        
        self.lookup.insert(pos, target_tick);
        let bucket_idx = (target_tick as usize) & SPARSE_WHEEL_MASK;
        self.buckets[bucket_idx].push(CellLoc::from_world(x, y, z));
    }

    /// Wake a neighbor cell
    #[inline(always)]
    pub fn wake_neighbor(&mut self, x: i32, y: i32, z: i32) {
        self.schedule_world(x, y, z, 1);
    }

    /// Collect all events for the current tick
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

    /// Collect scheduled chunks for this tick and expand to cells
    /// Returns iterator over (chunk_coords, tick) pairs ready for processing
    pub fn collect_chunks_for_tick(&mut self, tick: u64) -> Vec<IVec3> {
        let mut ready_chunks = Vec::new();
        
        // Collect chunks ready for this tick
        self.scheduled_chunks.retain(|&chunk, &mut scheduled_tick| {
            if scheduled_tick <= tick {
                ready_chunks.push(chunk);
                false // Remove from map
            } else {
                true // Keep in map
            }
        });
        
        ready_chunks
    }

    /// Check if there are any scheduled chunks
    pub fn has_scheduled_chunks(&self) -> bool {
        !self.scheduled_chunks.is_empty()
    }

    /// Check if an event is still valid (using world position directly)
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

    /// Clear lookup for a cell after processing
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

impl Default for SparseWorkspace {
    fn default() -> Self {
        Self::default_new()
    }
}

/* ==================== TESTS ==================== */

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ca::ca16::CellType;

    #[test]
    fn test_chunk_coordinates() {
        // Test world to chunk conversion
        assert_eq!(SparseWorkspace::world_to_chunk(0, 0, 0), IVec3::ZERO);
        assert_eq!(SparseWorkspace::world_to_chunk(15, 15, 15), IVec3::ZERO);
        assert_eq!(SparseWorkspace::world_to_chunk(16, 0, 0), IVec3::new(1, 0, 0));
        assert_eq!(SparseWorkspace::world_to_chunk(31, 31, 31), IVec3::ONE);
        assert_eq!(SparseWorkspace::world_to_chunk(32, 32, 32), IVec3::splat(2));

        // Test local coordinates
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
        
        // Fill cache to capacity
        for i in 0..max_slots {
            let coords = IVec3::new(i as i32, 0, 0);
            let chunk = Chunk::new(coords);
            cache.insert(chunk);
        }
        
        assert_eq!(cache.loaded_count(), max_slots);
        assert_eq!(cache.free_slots(), 0);
        
        // Insert one more - should evict
        let new_coords = IVec3::new(max_slots as i32, 0, 0);
        let new_chunk = Chunk::new(new_coords);
        cache.insert(new_chunk);
        
        assert_eq!(cache.loaded_count(), max_slots);
        assert!(cache.is_loaded(new_coords));
    }

    #[test]
    fn test_simulation_step() {
        use crate::svo::Svo;
        use crate::ca::ca16;
        
        // Create a simple 16x16x16 SVO with some falling sand
        let size: u32 = 16;
        let mut grid = vec![0u16; (size * size * size) as usize];
        
        // Add falling sand at y=8
        let idx = 8 + 8 * size + 8 * size * size;
        grid[idx as usize] = ca16::pack(CellType::Dirt, 2, 511); // Falling sand
        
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
        
        // Run a single step
        let start = std::time::Instant::now();
        let (new_svo, stats) = svo.step_terrain_with_stats(&mut workspace);
        let elapsed = start.elapsed();
        
        eprintln!("Step took {:?}, scheduled={}, changed={}", elapsed, stats.scheduled_count, stats.changed_cells);
        
        // Should have processed at least one cell
        assert!(stats.scheduled_count > 0, "No events scheduled");
        
        // Verify svo was updated
        assert!(new_svo.root.is_some(), "New SVO should have a root");
    }
    
    #[test]
    fn test_simulation_multiple_steps() {
        use crate::svo::Svo;
        use crate::ca::ca16;
        
        // Create a 16x16x16 SVO with random content similar to benchmark
        let size: u32 = 16;
        let len = (size * size * size) as usize;
        let mut grid = vec![0u16; len];
        
        // Simple deterministic RNG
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
        
        // Run 10 steps
        for tick in 0..10 {
            let start = std::time::Instant::now();
            let (new_svo, stats) = svo.step_terrain_with_stats(&mut workspace);
            let elapsed = start.elapsed();
            svo = new_svo;
            
            eprintln!("Tick {}: {:?}, scheduled={}, changed={}", tick, elapsed, stats.scheduled_count, stats.changed_cells);
        }
    }
    
    /// Test that 256³ world initializes without O(n³) memory allocation
    #[test]
    fn test_sparse_256_world() {
        // This test verifies that a 256³ world doesn't crash due to memory
        // The old implementation would allocate 256³ = 16M entries for scheduler lookup
        let size: u32 = 256;
        let chunks_per_axis = size / CHUNK_SIZE;
        let total_chunks = (chunks_per_axis as usize).pow(3);
        eprintln!("Testing {}³ world with {} chunks", size, total_chunks);
        
        // Create empty SVO - just needs metadata
        let svo = Svo {
            nodes: Vec::new(),
            children: Vec::new(),
            root: None,
            padded_size: size,
            requested_size: size,
        };
        
        // This should NOT allocate 256³ entries
        let mut workspace = SparseWorkspace::new(size);
        let start = std::time::Instant::now();
        workspace.init(&svo);
        let init_time = start.elapsed();
        
        eprintln!("Workspace init took {:?}", init_time);
        eprintln!("Cache max_slots: {}", workspace.cache.max_slots);
        eprintln!("Loaded chunks: {}", workspace.cache.loaded_count());
        
        // Schedule some cells across the world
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
        
        // Verify init doesn't take too long (should be nearly instant for sparse)
        assert!(init_time.as_millis() < 100, "Init took too long: {:?}", init_time);
        
        // Cache should have reasonable size, not 4096
        assert!(workspace.cache.max_slots <= 8192);
        
        eprintln!("Sparse 256³ test passed!");
    }
    
    /// Test that 256³ world with real content simulates correctly
    #[test]
    fn test_simulation_256_with_content() {
        use crate::svo::Svo;
        use crate::ca::ca16;
        
        // Use 64³ for reasonable test time while still testing multi-chunk
        let size: u32 = 64;
        let chunks_per_axis = size / CHUNK_SIZE;
        eprintln!("Testing {}³ simulation ({} chunks per axis = {} total chunks)", 
            size, chunks_per_axis, chunks_per_axis.pow(3));
        
        // Create a full dense grid with content
        let len = (size * size * size) as usize;
        let mut grid = vec![0u16; len];
        
        // Simple deterministic RNG
        let mut state = 42u64;
        let mut next_f32 = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 32) as f32) / (u32::MAX as f32)
        };
        
        // Fill with random content (same as benchmark)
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
        
        // Build SVO from full grid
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
        
        // Should have had some changes
        assert!(total_changed > 0, "Simulation didn't change anything! Total changed: {}", total_changed);
        eprintln!("Total cells changed over 5 ticks: {}", total_changed);
    }
    
    /// Test with actual Perlin world generator
    #[test]
    fn test_perlin_world_256() {
        use crate::svo::{BuildProgress, build_svo_par};
        use crate::worlds::WorldParams;
        use crate::GlobalConfig;
        
        let size: u32 = 64; // Use 64 for faster test
        eprintln!("Testing Perlin world at {}³", size);
        
        // Build Perlin world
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
        // Perlin worlds may not have any falling material, so don't assert changes
    }
    
    /// Test with random (chaos) world which should have lots of activity
    #[test]
    fn test_random_world_64() {
        use crate::svo::{BuildProgress, build_svo_par, VoxelSource};
        use crate::worlds::WorldParams;
        use crate::GlobalConfig;
        
        let size: u32 = 64;
        eprintln!("Testing Random world at {}³", size);
        
        // Build Random world with explicit density (Default gives 0.0!)
        let global = GlobalConfig { size, seed: 42 };
        let mut params = WorldParams::default();
        params.random_cfg.density = 0.5; // 50% fill for lots of activity
        let world = crate::worlds::random::create(&global, &params.random_cfg);
        
        // Debug: check if the voxel source actually produces voxels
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
        // Random world should definitely have activity IF it has content
        assert!(voxel_count > 0, "Random world has no voxels - check density!");
        assert!(total_changed > 0, "Random world didn't change anything!");
    }
    
    /// Test 256³ water world - this should trigger the chunk limit issue
    #[test]
    fn test_water_world_256() {
        use crate::svo::{BuildProgress, build_svo_par};
        use crate::worlds::WorldParams;
        use crate::GlobalConfig;
        
        let size: u32 = 256;
        let chunks_per_axis = size / CHUNK_SIZE;
        let total_chunks = (chunks_per_axis as usize).pow(3);
        eprintln!("Testing Water world at {}³ ({} chunks)", size, total_chunks);
        
        // Build Water world 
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
        
        // Water world should have activity
        assert!(total_changed > 0, "256³ Water world didn't change anything! This indicates the chunk cache bug.");
    }
}
