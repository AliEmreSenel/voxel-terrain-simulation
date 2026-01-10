use super::data::{Chunk, DEFAULT_MAX_CHUNK_SLOTS};
use glam::IVec3;
use rustc_hash::FxHashMap;

struct ChunkSlot {
    chunk: Chunk,
}

pub struct ChunkCache {
    coord_to_slot: FxHashMap<IVec3, usize>,
    slots: Vec<Option<ChunkSlot>>,
    free_slots: Vec<usize>,
    current_tick: u64,
    loaded_count: usize,
    pub max_slots: usize,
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
            free_slots.push(max_slots - 1 - i);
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
    
    pub fn resize(&mut self, new_capacity: usize) {
        if new_capacity <= self.max_slots {
            return;
        }
        
        let old_count = self.max_slots;
        self.slots.resize_with(new_capacity, || None);
        for i in old_count..new_capacity {
            self.free_slots.push(new_capacity - 1 - (i - old_count));
        }
        self.max_slots = new_capacity;
    }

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

    pub fn tick(&mut self) {
        self.current_tick += 1;
    }

    pub fn is_loaded(&self, coords: IVec3) -> bool {
        self.coord_to_slot.contains_key(&coords)
    }

    #[inline(always)]
    pub fn get_slot(&self, coords: IVec3) -> Option<usize> {
        self.coord_to_slot.get(&coords).copied()
    }

    #[inline(always)]
    pub fn get_by_slot(&self, slot_idx: usize) -> Option<&Chunk> {
        self.slots.get(slot_idx).and_then(|s| s.as_ref().map(|ss| &ss.chunk))
    }

    #[inline(always)]
    pub fn get_by_slot_mut(&mut self, slot_idx: usize) -> Option<&mut Chunk> {
        self.slots.get_mut(slot_idx).and_then(|s| s.as_mut().map(|ss| &mut ss.chunk))
    }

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

    pub fn insert(&mut self, chunk: Chunk) -> Option<Chunk> {
        let coords = chunk.coords;
        
        if let Some(&slot_idx) = self.coord_to_slot.get(&coords) {
            if let Some(slot) = &mut self.slots[slot_idx] {
                slot.chunk = chunk;
                slot.chunk.last_access = self.current_tick;
                return None;
            }
        }

        let slot_idx = if let Some(idx) = self.free_slots.pop() {
            idx
        } else {
            let _evicted = self.evict_lru();
            self.stats.evictions += 1;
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
        
        self.slots[slot_idx] = Some(ChunkSlot { chunk });
        self.coord_to_slot.insert(coords, slot_idx);
        self.loaded_count += 1;

        evicted_dirty
    }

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

    pub fn cleanup_old_chunks(&mut self, age_threshold: u64) -> usize {
        if self.current_tick <= age_threshold {
            return 0;
        }
        
        let threshold_tick = self.current_tick - age_threshold;
        let mut evicted = 0;
        
        for slot_idx in 0..self.slots.len() {
            if let Some(slot) = &self.slots[slot_idx] {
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

    pub fn loaded_count(&self) -> usize {
        self.loaded_count
    }

    pub fn free_slots(&self) -> usize {
        self.free_slots.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = &Chunk> {
        self.slots.iter().filter_map(|s| s.as_ref().map(|slot| &slot.chunk))
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut Chunk> {
        self.slots.iter_mut().filter_map(|s| s.as_mut().map(|slot| &mut slot.chunk))
    }
}

impl Default for ChunkCache {
    fn default() -> Self {
        Self::new()
    }
}
