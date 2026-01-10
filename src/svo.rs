use crate::ca::ca16;
use crate::chunk::{Chunk, CHUNK_SIZE};
use crate::utils::decode_morton_32;
use crate::utils::spread_bits;
use glam::IVec3;
use log::debug;
use rayon::join;
use rustc_hash::FxHashMap;
use std::cell::RefCell;
use std::time::Instant;

/* ==================== 1. COMPACT RESULT STRUCTURE ==================== */

// Optimization: Pack RecResult into 4 bytes (u32) instead of enum overhead.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct PackedResult(u32);

impl PackedResult {
    const EMPTY: Self = Self(0);
    const LEAF_BASE: u32 = 1;
    const NODE_FLAG: u32 = 0x8000_0000;

    #[inline(always)]
    fn empty() -> Self {
        Self::EMPTY
    }

    #[inline(always)]
    fn leaf(val: u16) -> Self {
        // Map 0..65535 to 1..65536
        Self(Self::LEAF_BASE + val as u32)
    }

    #[inline(always)]
    fn node(idx: u32) -> Self {
        Self(Self::NODE_FLAG | idx)
    }

    #[inline(always)]
    fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    fn as_leaf(self) -> Option<u16> {
        if self.0 >= Self::LEAF_BASE && self.0 < Self::NODE_FLAG {
            Some((self.0 - Self::LEAF_BASE) as u16)
        } else {
            None
        }
    }

    #[inline(always)]
    fn as_node(self) -> Option<u32> {
        if (self.0 & Self::NODE_FLAG) != 0 {
            Some(self.0 & !Self::NODE_FLAG)
        } else {
            None
        }
    }
}

/* ==================== 2. CORE DATA STRUCTURES ==================== */

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub first_child: u32,
    pub tag: u8,
    pub child_mask: u8,
    pub value: u16,
}

#[derive(Default, Debug, Clone)]
pub struct Svo {
    pub nodes: Vec<Node>,
    pub children: Vec<u32>,
    pub root: Option<u32>,
    pub padded_size: u32,
    pub requested_size: u32,
}

/* ==================== 3. FAST BUILDER ==================== */

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InternalEntry {
    mask: u8,
    children: [u32; 8],
    node_idx: u32,
}

#[derive(Clone, Debug)]
pub struct FastBuilder {
    pub nodes: Vec<Node>,
    pub children: Vec<u32>,
    leaf_cache: FxHashMap<u16, u32>,  // HashMap for memory efficiency
    table: Vec<Option<InternalEntry>>,
    table_mask: usize,
    count: usize,
    pub empties_cnt: u64,
}

impl FastBuilder {
    pub fn new(capacity_hint: usize) -> Self {
        let table_cap = (capacity_hint * 2).max(1024).next_power_of_two();

        Self {
            nodes: Vec::with_capacity(capacity_hint),
            children: Vec::with_capacity(capacity_hint * 4),
            leaf_cache: FxHashMap::default(),
            table: vec![None; table_cap],
            table_mask: table_cap - 1,
            count: 0,
            empties_cnt: 0,
        }
    }
    
    /// Create a minimal builder for small chunks (uses less memory)
    pub fn new_small() -> Self {
        Self {
            nodes: Vec::with_capacity(512),
            children: Vec::with_capacity(2048),
            leaf_cache: FxHashMap::default(),
            table: vec![None; 1024],
            table_mask: 1023,
            count: 0,
            empties_cnt: 0,
        }
    }

    /// Clear the builder for reuse without deallocating memory
    pub fn clear(&mut self) {
        self.leaf_cache.clear();
        self.nodes.clear();
        self.children.clear();
        self.table.fill(None);
        self.count = 0;
        self.empties_cnt = 0;
    }

    #[inline(always)]
    pub fn get_leaf(&mut self, val: u16) -> u32 {
        if let Some(&cached) = self.leaf_cache.get(&val) {
            return cached;
        }

        let idx = self.nodes.len() as u32;
        self.nodes.push(Node {
            first_child: 0,
            tag: 1,
            child_mask: 0,
            value: val,
        });
        self.leaf_cache.insert(val, idx);
        idx
    }

    #[inline(always)]
    pub fn get_internal(&mut self, mask: u8, child_indices: &[u32], parent_val: u16) -> u32 {
        let mut key_children = [0u32; 8];
        key_children[..child_indices.len()].copy_from_slice(child_indices);

        let hash = fold_hash(mask, &key_children);
        let mut slot = (hash as usize) & self.table_mask;

        loop {
            match &self.table[slot] {
                Some(entry) => {
                    if entry.mask == mask && entry.children == key_children {
                        return entry.node_idx;
                    }
                }
                None => break,
            }
            slot = (slot + 1) & self.table_mask;
        }

        let idx = self.nodes.len() as u32;
        let first_child = self.children.len() as u32;
        self.children.extend_from_slice(child_indices);

        self.nodes.push(Node {
            first_child,
            tag: 2,
            child_mask: mask,
            value: parent_val,
        });

        self.table[slot] = Some(InternalEntry {
            mask,
            children: key_children,
            node_idx: idx,
        });

        self.count += 1;
        if self.count * 4 > self.table.len() * 3 {
            self.grow();
        }

        idx
    }

    #[cold]
    fn grow(&mut self) {
        let old_table = std::mem::take(&mut self.table);
        let new_cap = old_table.len() * 2;
        self.table = vec![None; new_cap];
        self.table_mask = new_cap - 1;

        for entry in old_table.into_iter().flatten() {
            let hash = fold_hash(entry.mask, &entry.children);
            let mut slot = (hash as usize) & self.table_mask;
            loop {
                if self.table[slot].is_none() {
                    self.table[slot] = Some(entry);
                    break;
                }
                slot = (slot + 1) & self.table_mask;
            }
        }
    }
}

#[inline(always)]
fn fold_hash(mask: u8, children: &[u32; 8]) -> u64 {
    let mut h = mask as u64;
    h = (h.rotate_left(5) ^ children[0] as u64).wrapping_mul(0x517cc1b727220a95);
    h = (h.rotate_left(5) ^ children[1] as u64).wrapping_mul(0x517cc1b727220a95);
    h = (h.rotate_left(5) ^ children[2] as u64).wrapping_mul(0x517cc1b727220a95);
    h = (h.rotate_left(5) ^ children[3] as u64).wrapping_mul(0x517cc1b727220a95);
    h = (h.rotate_left(5) ^ children[4] as u64).wrapping_mul(0x517cc1b727220a95);
    h = (h.rotate_left(5) ^ children[5] as u64).wrapping_mul(0x517cc1b727220a95);
    h = (h.rotate_left(5) ^ children[6] as u64).wrapping_mul(0x517cc1b727220a95);
    h = (h.rotate_left(5) ^ children[7] as u64).wrapping_mul(0x517cc1b727220a95);
    h
}

/* ==================== 4. SIMULATION IMPLEMENTATION ==================== */

impl Svo {
    pub fn update_from_dense_grid(
        &self,
        padded_size: u32,
        grid: &[u16],
        dirty_min: IVec3,
        dirty_max: IVec3,
    ) -> Self {
        let mut builder = FastBuilder::new(self.nodes.len());
        let stride_y = padded_size as usize;
        let stride_z = (padded_size * padded_size) as usize;

        let mut ctx = UpdateContext {
            old_svo: self,
            grid,
            dirty_min,
            dirty_max,
            builder: &mut builder,
            stride_y,
            stride_z,
        };

        let new_root_res = ctx.rebuild_rec(0, 0, 0, padded_size, self.root, None);

        let root_idx = if let Some(idx) = new_root_res.as_node() {
            Some(idx)
        } else if let Some(val) = new_root_res.as_leaf() {
            Some(builder.get_leaf(val))
        } else {
            None
        };

        Svo {
            nodes: std::mem::take(&mut builder.nodes),
            children: std::mem::take(&mut builder.children),
            root: root_idx,
            padded_size,
            requested_size: self.requested_size,
        }
    }
    
    /// Update SVO from sparse chunks (no O(n³) dense grid needed)
    pub fn update_from_chunks(
        &self,
        dirty_chunks: &[Chunk],
        dirty_min: IVec3,
        dirty_max: IVec3,
    ) -> Self {
        if dirty_chunks.is_empty() {
            return self.clone();
        }
        
        // Build a hashmap of chunks for O(1) lookup
        let mut chunk_map: FxHashMap<IVec3, &Chunk> = FxHashMap::default();
        for chunk in dirty_chunks {
            chunk_map.insert(chunk.coords, chunk);
        }
        
        let padded_size = self.padded_size;
        let mut builder = FastBuilder::new(self.nodes.len());
        
        let mut ctx = ChunkUpdateContext {
            old_svo: self,
            chunk_map: &chunk_map,
            dirty_min,
            dirty_max,
            builder: &mut builder,
        };
        
        let new_root_res = ctx.rebuild_from_chunks(0, 0, 0, padded_size, self.root, None);
        
        let root_idx = if let Some(idx) = new_root_res.as_node() {
            Some(idx)
        } else if let Some(val) = new_root_res.as_leaf() {
            Some(builder.get_leaf(val))
        } else {
            None
        };
        
        Svo {
            nodes: std::mem::take(&mut builder.nodes),
            children: std::mem::take(&mut builder.children),
            root: root_idx,
            padded_size,
            requested_size: self.requested_size,
        }
    }

    // Helper to walk SVO and visualize/debug (kept from previous code)
    #[inline]
    pub fn walk_leaves(
        &self,
        node_idx: u32,
        x0: u32,
        y0: u32,
        z0: u32,
        size: u32,
        f: &mut impl FnMut(u32, u32, u32, u32, u16),
    ) {
        if node_idx as usize >= self.nodes.len() {
            return;
        }
        let n = self.nodes[node_idx as usize];
        if n.tag == 1 {
            f(x0, y0, z0, size, n.value);
            return;
        }
        let h = size >> 1;
        let mut rank = 0u32;
        for oct in 0..8 {
            if (n.child_mask & (1 << oct)) != 0 {
                let child_ptr = n.first_child + rank;
                rank += 1;
                if (child_ptr as usize) < self.children.len() {
                    let child_idx = self.children[child_ptr as usize];
                    let nx0 = x0 + if (oct & 1) != 0 { h } else { 0 };
                    let ny0 = y0 + if (oct & 2) != 0 { h } else { 0 };
                    let nz0 = z0 + if (oct & 4) != 0 { h } else { 0 };
                    self.walk_leaves(child_idx, nx0, ny0, nz0, h, f);
                }
            }
        }
    }
}

struct UpdateContext<'a> {
    old_svo: &'a Svo,
    grid: &'a [u16],
    dirty_min: IVec3,
    dirty_max: IVec3,
    builder: &'a mut FastBuilder,
    stride_y: usize,
    stride_z: usize,
}

impl<'a> UpdateContext<'a> {
    fn rebuild_rec(
        &mut self,
        x: u32,
        y: u32,
        z: u32,
        size: u32,
        old_node_idx: Option<u32>,
        inherited_val: Option<u16>,
    ) -> PackedResult {
        let max_x = x + size - 1;
        let max_y = y + size - 1;
        let max_z = z + size - 1;

        let intersects = !(max_x < self.dirty_min.x as u32
            || x > self.dirty_max.x as u32
            || max_y < self.dirty_min.y as u32
            || y > self.dirty_max.y as u32
            || max_z < self.dirty_min.z as u32
            || z > self.dirty_max.z as u32);

        if !intersects {
            if let Some(idx) = old_node_idx {
                return self.copy_subtree(idx);
            }
            if let Some(val) = inherited_val {
                if ca16::is_air(val) {
                    return PackedResult::empty();
                }
                return PackedResult::leaf(val);
            }
            return PackedResult::empty();
        }

        if size == 16 {
            return self.build_grid_iterative_16(x, y, z);
        }

        let h = size / 2;
        let mut child_results = [PackedResult::empty(); 8];
        let mut all_empty = true;
        let mut old_node_data = None;

        if let Some(idx) = old_node_idx {
            old_node_data = Some(&self.old_svo.nodes[idx as usize]);
        }

        for i in 0..8 {
            let cx = x + (if (i & 1) != 0 { h } else { 0 });
            let cy = y + (if (i & 2) != 0 { h } else { 0 });
            let cz = z + (if (i & 4) != 0 { h } else { 0 });

            let (child_old_idx, child_inherited) =
                self.resolve_child_ptr(old_node_data, inherited_val, i);

            child_results[i] = self.rebuild_rec(cx, cy, cz, h, child_old_idx, child_inherited);

            if !child_results[i].is_empty() {
                all_empty = false;
            }
        }

        if all_empty {
            return PackedResult::empty();
        }

        if let Some(first_val) = child_results[0].as_leaf() {
            let mut all_same = true;
            for i in 1..8 {
                match child_results[i].as_leaf() {
                    Some(v) if v == first_val => {}
                    _ => {
                        all_same = false;
                        break;
                    }
                }
            }
            if all_same {
                return PackedResult::leaf(first_val);
            }
        }

        self.finalize_node(&child_results, None)
    }

    // FIXED ITERATIVE BUILDER
    fn build_grid_iterative_16(&mut self, x0: u32, y0: u32, z0: u32) -> PackedResult {
        let mut level_512 = [PackedResult::empty(); 512];

        let mut accum_or = 0u16;

        // Uniformity tracking
        // We initialize with the first voxel we find, or handle it inside the loop.
        let mut is_uniform = true;
        let mut first_val = None;

        let base_offset =
            (x0 as usize) + (y0 as usize * self.stride_y) + (z0 as usize * self.stride_z);

        // Iterate in 2x2x2 blocks
        for bz in 0..8 {
            let z_start = base_offset + (bz * 2) * self.stride_z;
            for by in 0..8 {
                let y_start = z_start + (by * 2) * self.stride_y;
                for bx in 0..8 {
                    // Morton index for the 512-array
                    let block_idx = (spread_bits(bz as u32) << 2)
                        | (spread_bits(by as u32) << 1)
                        | spread_bits(bx as u32);

                    // Read 2x2x2 block
                    let x_start = bx * 2;
                    let v0 = self.grid[y_start + x_start];
                    let v1 = self.grid[y_start + x_start + 1];
                    let v2 = self.grid[y_start + self.stride_y + x_start];
                    let v3 = self.grid[y_start + self.stride_y + x_start + 1];
                    let v4 = self.grid[y_start + self.stride_z + x_start];
                    let v5 = self.grid[y_start + self.stride_z + x_start + 1];
                    let v6 = self.grid[y_start + self.stride_z + self.stride_y + x_start];
                    let v7 = self.grid[y_start + self.stride_z + self.stride_y + x_start + 1];

                    let vals = [v0, v1, v2, v3, v4, v5, v6, v7];

                    // Process this 2x2x2 block immediately
                    level_512[block_idx as usize] = self.reduce_leaves_to_node(&vals);

                    // Global stats for early exit
                    for &v in &vals {
                        accum_or |= v;

                        // Strict uniformity check (including Air)
                        match first_val {
                            None => first_val = Some(v),
                            Some(fv) => {
                                if fv != v {
                                    is_uniform = false;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Global Early Exits
        if accum_or == 0 {
            return PackedResult::empty();
        }

        // Only return a leaf if strictly EVERYTHING was the same (and not Air, though accum_or checks that)
        if is_uniform {
            if let Some(v) = first_val {
                return PackedResult::leaf(v);
            }
        }

        // Level 512 -> Level 64
        let mut level_64 = [PackedResult::empty(); 64];
        for i in 0..64 {
            let chunk = &level_512[i * 8..(i + 1) * 8];
            level_64[i] = self.finalize_node(chunk, None);
        }

        // Level 64 -> Level 8
        let mut level_8 = [PackedResult::empty(); 8];
        for i in 0..8 {
            let chunk = &level_64[i * 8..(i + 1) * 8];
            level_8[i] = self.finalize_node(chunk, None);
        }

        // Level 8 -> Root
        self.finalize_node(&level_8, None)
    }

    #[inline(always)]
    fn reduce_leaves_to_node(&mut self, chunk: &[u16]) -> PackedResult {
        let mut mask: u8 = 0;
        let mut all_same = true;
        let first = chunk[0];
        let mut has_content = false;

        let mut type_keys = [0u8; 8];
        let mut type_counts = [0u8; 8];
        let mut num_types = 0;
        let mut has_veg = false;

        for (i, &val) in chunk.iter().enumerate() {
            if val != 0 {
                has_content = true;
                mask |= 1 << i;
                if val != first {
                    all_same = false;
                }

                let ty = ca16::ty_raw(val) as u8;
                if ty == ca16::Veget::ID as u8 {
                    has_veg = true;
                }

                let mut found = false;
                for k in 0..num_types {
                    if type_keys[k] == ty {
                        type_counts[k] += 1;
                        found = true;
                        break;
                    }
                }
                if !found {
                    type_keys[num_types] = ty;
                    type_counts[num_types] = 1;
                    num_types += 1;
                }
            } else {
                all_same = false;
            }
        }

        if !has_content {
            return PackedResult::empty();
        }
        if mask == 0xFF && all_same {
            return PackedResult::leaf(first);
        }

        let mut child_indices = [0u32; 8];
        let mut ptr = 0;
        for &val in chunk {
            if val != 0 {
                child_indices[ptr] = self.builder.get_leaf(val);
                ptr += 1;
            }
        }

        let parent_val = self.compute_dominant(has_veg, num_types, &type_keys, &type_counts);
        let idx = self
            .builder
            .get_internal(mask, &child_indices[..ptr], parent_val);
        PackedResult::node(idx)
    }

    fn finalize_node(
        &mut self,
        results: &[PackedResult],
        explicit_val: Option<u16>,
    ) -> PackedResult {
        let mut child_mask = 0u8;
        let mut child_indices = [0u32; 8];
        let mut ptr = 0;

        let mut type_keys = [0u8; 8];
        let mut type_counts = [0u8; 8];
        let mut num_types = 0;
        let mut has_veg = false;

        for (i, res) in results.iter().enumerate() {
            if res.is_empty() {
                continue;
            }

            child_mask |= 1 << i;
            let (idx, val_for_stats) = if let Some(v) = res.as_leaf() {
                (self.builder.get_leaf(v), v)
            } else if let Some(idx) = res.as_node() {
                let v = self.builder.nodes[idx as usize].value;
                (idx, v)
            } else {
                (0, 0)
            };
            child_indices[ptr] = idx;
            ptr += 1;

            if explicit_val.is_none() {
                let ty = ca16::ty_raw(val_for_stats) as u8;
                if ty == ca16::Veget::ID as u8 {
                    has_veg = true;
                }

                let mut found = false;
                for k in 0..num_types {
                    if type_keys[k] == ty {
                        type_counts[k] += 1;
                        found = true;
                        break;
                    }
                }
                if !found {
                    type_keys[num_types] = ty;
                    type_counts[num_types] = 1;
                    num_types += 1;
                }
            }
        }

        if child_mask == 0 {
            return PackedResult::empty();
        }

        let parent_val = if let Some(v) = explicit_val {
            v
        } else {
            self.compute_dominant(has_veg, num_types, &type_keys, &type_counts)
        };

        let idx = self
            .builder
            .get_internal(child_mask, &child_indices[..ptr], parent_val);
        PackedResult::node(idx)
    }

    #[inline(always)]
    fn compute_dominant(
        &self,
        has_veg: bool,
        num_types: usize,
        keys: &[u8; 8],
        counts: &[u8; 8],
    ) -> u16 {
        if has_veg {
            return ca16::Veget::new(0, ca16::QTY_MAX);
        }
        let mut best_ty = 0;
        let mut best_count = 0;
        for k in 0..num_types {
            if counts[k] > best_count {
                best_count = counts[k];
                best_ty = keys[k];
            }
        }
        ca16::pack_raw(best_ty as u16, 0, ca16::QTY_MAX)
    }

    fn copy_subtree(&mut self, old_idx: u32) -> PackedResult {
        let old_node = &self.old_svo.nodes[old_idx as usize];

        if old_node.tag == 1 {
            let idx = self.builder.get_leaf(old_node.value);
            return PackedResult::node(idx);
        }

        let mut child_results = [PackedResult::empty(); 8];
        let mask = old_node.child_mask;
        let mut current_child_ptr = old_node.first_child;

        for i in 0..8 {
            if (mask & (1 << i)) != 0 {
                let old_child_idx = self.old_svo.children[current_child_ptr as usize];
                current_child_ptr += 1;
                child_results[i] = self.copy_subtree(old_child_idx);
            }
        }

        self.finalize_node(&child_results, Some(old_node.value))
    }

    fn resolve_child_ptr(
        &self,
        parent_node: Option<&Node>,
        parent_inherited: Option<u16>,
        octant: usize,
    ) -> (Option<u32>, Option<u16>) {
        if let Some(val) = parent_inherited {
            return (None, Some(val));
        }
        if let Some(node) = parent_node {
            if node.tag == 1 {
                return (None, Some(node.value));
            } else {
                if (node.child_mask & (1 << octant)) != 0 {
                    let offset = (node.child_mask & ((1 << octant) - 1)).count_ones();
                    let child_idx = self.old_svo.children[(node.first_child + offset) as usize];
                    return (Some(child_idx), None);
                }
            }
        }
        (None, None)
    }
}

/* ==================== SPARSE CHUNK-BASED SVO UPDATE ==================== */

struct ChunkUpdateContext<'a> {
    old_svo: &'a Svo,
    chunk_map: &'a FxHashMap<IVec3, &'a Chunk>,
    dirty_min: IVec3,
    dirty_max: IVec3,
    builder: &'a mut FastBuilder,
}

impl<'a> ChunkUpdateContext<'a> {
    fn rebuild_from_chunks(
        &mut self,
        x: u32,
        y: u32,
        z: u32,
        size: u32,
        old_node_idx: Option<u32>,
        inherited_val: Option<u16>,
    ) -> PackedResult {
        let max_x = x + size - 1;
        let max_y = y + size - 1;
        let max_z = z + size - 1;

        // Check if this region intersects dirty bounds
        let intersects = !(max_x < self.dirty_min.x as u32
            || x > self.dirty_max.x as u32
            || max_y < self.dirty_min.y as u32
            || y > self.dirty_max.y as u32
            || max_z < self.dirty_min.z as u32
            || z > self.dirty_max.z as u32);

        if !intersects {
            // No intersection - reuse old subtree
            if let Some(idx) = old_node_idx {
                return self.copy_subtree(idx);
            }
            if let Some(val) = inherited_val {
                if ca16::is_air(val) {
                    return PackedResult::empty();
                }
                return PackedResult::leaf(val);
            }
            return PackedResult::empty();
        }

        // At chunk level (16x16x16), read directly from chunk data
        if size == CHUNK_SIZE {
            return self.build_from_chunk(x, y, z, old_node_idx, inherited_val);
        }

        // Recurse into children
        let h = size / 2;
        let mut child_results = [PackedResult::empty(); 8];
        let mut all_empty = true;
        let mut old_node_data = None;

        if let Some(idx) = old_node_idx {
            old_node_data = Some(&self.old_svo.nodes[idx as usize]);
        }

        for i in 0..8 {
            let cx = x + (if (i & 1) != 0 { h } else { 0 });
            let cy = y + (if (i & 2) != 0 { h } else { 0 });
            let cz = z + (if (i & 4) != 0 { h } else { 0 });

            let (child_old_idx, child_inherited) =
                self.resolve_child_ptr(old_node_data, inherited_val, i);

            child_results[i] = self.rebuild_from_chunks(cx, cy, cz, h, child_old_idx, child_inherited);

            if !child_results[i].is_empty() {
                all_empty = false;
            }
        }

        if all_empty {
            return PackedResult::empty();
        }

        // Try to collapse uniform children
        if let Some(first_val) = child_results[0].as_leaf() {
            let mut all_same = true;
            for i in 1..8 {
                match child_results[i].as_leaf() {
                    Some(v) if v == first_val => {}
                    _ => {
                        all_same = false;
                        break;
                    }
                }
            }
            if all_same {
                return PackedResult::leaf(first_val);
            }
        }

        self.finalize_node(&child_results)
    }

    fn build_from_chunk(&mut self, x0: u32, y0: u32, z0: u32, old_node_idx: Option<u32>, inherited_val: Option<u16>) -> PackedResult {
        // Get chunk coordinates
        let chunk_coords = IVec3::new(
            (x0 / CHUNK_SIZE) as i32,
            (y0 / CHUNK_SIZE) as i32,
            (z0 / CHUNK_SIZE) as i32,
        );

        // Check if chunk exists in our map (dirty chunk)
        if let Some(chunk) = self.chunk_map.get(&chunk_coords) {
            // Build from chunk data using spatial iteration
            return self.build_from_chunk_data(chunk);
        }

        // Chunk not in dirty map - use old data from SVO
        // First, check if we have an inherited value (parent was a leaf)
        if let Some(val) = inherited_val {
            if ca16::is_air(val) {
                return PackedResult::empty();
            }
            return PackedResult::leaf(val);
        }
        
        // Try to copy the subtree from old SVO
        if let Some(idx) = old_node_idx {
            return self.copy_subtree(idx);
        }
        
        // Fallback: walk the old SVO to find the data
        if let Some(root) = self.old_svo.root {
            if let Some(old_val) = self.get_old_svo_value_at(x0, y0, z0, CHUNK_SIZE) {
                if ca16::is_air(old_val) {
                    return PackedResult::empty();
                }
                return PackedResult::leaf(old_val);
            }
            // Need to copy subtree from old SVO at this position
            if let Some(node_idx) = self.find_node_at(root, 0, 0, 0, self.old_svo.padded_size, x0, y0, z0, CHUNK_SIZE) {
                return self.copy_subtree(node_idx);
            }
        }

        PackedResult::empty()
    }
    
    fn build_from_chunk_data(&mut self, chunk: &Chunk) -> PackedResult {
        // Build 16x16x16 using iterative method similar to UpdateContext
        // Chunk data is stored in linear XYZ order, so we iterate spatially
        // and store results at Morton indices (like build_grid_iterative_16)
        let mut level_512 = [PackedResult::empty(); 512];
        let mut accum_or = 0u16;
        let mut is_uniform = true;
        let mut first_val = None;

        // Level 0: 4096 individual voxels -> 512 nodes of 2x2x2
        // Iterate in spatial 2x2x2 blocks
        for bz in 0..8u32 {
            for by in 0..8u32 {
                for bx in 0..8u32 {
                    // Morton index for the 512-array
                    let block_idx = (spread_bits(bz) << 2)
                        | (spread_bits(by) << 1)
                        | spread_bits(bx);
                    
                    // Base position of this 2x2x2 block
                    let x0 = bx * 2;
                    let y0 = by * 2;
                    let z0 = bz * 2;
                    
                    // Read 2x2x2 block from chunk (linear XYZ order)
                    let vals = [
                        chunk.data[Chunk::local_to_idx(x0,     y0,     z0)],     // v0
                        chunk.data[Chunk::local_to_idx(x0 + 1, y0,     z0)],     // v1
                        chunk.data[Chunk::local_to_idx(x0,     y0 + 1, z0)],     // v2
                        chunk.data[Chunk::local_to_idx(x0 + 1, y0 + 1, z0)],     // v3
                        chunk.data[Chunk::local_to_idx(x0,     y0,     z0 + 1)], // v4
                        chunk.data[Chunk::local_to_idx(x0 + 1, y0,     z0 + 1)], // v5
                        chunk.data[Chunk::local_to_idx(x0,     y0 + 1, z0 + 1)], // v6
                        chunk.data[Chunk::local_to_idx(x0 + 1, y0 + 1, z0 + 1)], // v7
                    ];
                    
                    // Process this 2x2x2 block
                    let mut mask = 0u8;
                    let mut children = [0u32; 8];
                    let mut ptr = 0;
                    let mut local_first = 0u16;
                    let mut local_uniform = true;
                    let mut local_found = false;
                    
                    for (sub, &val) in vals.iter().enumerate() {
                        accum_or |= val;
                        
                        // Track global uniformity
                        match first_val {
                            None => first_val = Some(val),
                            Some(fv) if fv != val => is_uniform = false,
                            _ => {}
                        }
                        
                        if !ca16::is_air(val) {
                            mask |= 1 << sub;
                            children[ptr] = self.builder.get_leaf(val);
                            ptr += 1;
                            
                            if !local_found {
                                local_first = val;
                                local_found = true;
                            } else if val != local_first {
                                local_uniform = false;
                            }
                        } else {
                            local_uniform = false;
                        }
                    }
                    
                    if mask == 0 {
                        level_512[block_idx as usize] = PackedResult::empty();
                    } else if mask == 0xFF && local_uniform {
                        level_512[block_idx as usize] = PackedResult::leaf(local_first);
                    } else {
                        let idx = self.builder.get_internal(mask, &children[..ptr], local_first);
                        level_512[block_idx as usize] = PackedResult::node(idx);
                    }
                }
            }
        }

        if accum_or == 0 {
            return PackedResult::empty();
        }
        if is_uniform {
            if let Some(val) = first_val {
                return PackedResult::leaf(val);
            }
        }

        // Level 1: 512 -> 64
        let mut level_64 = [PackedResult::empty(); 64];
        for oct64 in 0..64 {
            let base = oct64 * 8;
            let children = &level_512[base..base + 8];
            level_64[oct64] = self.reduce_results(children);
        }

        // Level 2: 64 -> 8
        let mut level_8 = [PackedResult::empty(); 8];
        for oct8 in 0..8 {
            let base = oct8 * 8;
            let children = &level_64[base..base + 8];
            level_8[oct8] = self.reduce_results(children);
        }

        // Level 3: 8 -> 1
        self.reduce_results(&level_8)
    }

    fn reduce_results(&mut self, results: &[PackedResult]) -> PackedResult {
        let mut mask = 0u8;
        let mut children = [0u32; 8];
        let mut ptr = 0;
        let mut first_val = 0u16;
        let mut all_leaves_same = true;
        let mut has_content = false;

        for (i, res) in results.iter().enumerate() {
            if res.is_empty() {
                all_leaves_same = false;
                continue;
            }
            has_content = true;
            mask |= 1 << i;
            
            let (idx, val, is_leaf) = if let Some(v) = res.as_leaf() {
                (self.builder.get_leaf(v), v, true)
            } else if let Some(idx) = res.as_node() {
                let v = self.builder.nodes[idx as usize].value;
                (idx, v, false)
            } else {
                (0, 0, false)
            };
            
            children[ptr] = idx;
            ptr += 1;
            
            // Only consider uniform if all are LEAVES (not internal nodes)
            if !is_leaf {
                all_leaves_same = false;
            } else if ptr == 1 {
                first_val = val;
            } else if val != first_val {
                all_leaves_same = false;
            }
        }

        if !has_content {
            return PackedResult::empty();
        }
        // Only collapse if ALL children are leaves with the same value
        if mask == 0xFF && all_leaves_same {
            return PackedResult::leaf(first_val);
        }

        let idx = self.builder.get_internal(mask, &children[..ptr], first_val);
        PackedResult::node(idx)
    }

    fn get_old_svo_value_at(&self, x: u32, y: u32, z: u32, size: u32) -> Option<u16> {
        let Some(root) = self.old_svo.root else {
            return Some(0);
        };
        self.walk_to_value(root, 0, 0, 0, self.old_svo.padded_size, x, y, z, size)
    }
    
    fn walk_to_value(&self, node_idx: u32, nx: u32, ny: u32, nz: u32, nsize: u32, tx: u32, ty: u32, tz: u32, tsize: u32) -> Option<u16> {
        if node_idx as usize >= self.old_svo.nodes.len() {
            return Some(0);
        }
        
        let node = &self.old_svo.nodes[node_idx as usize];
        
        // If this node is a leaf, return its value
        if node.tag == 1 {
            return Some(node.value);
        }
        
        // If we've reached target size, we need to return None to force copy
        if nsize == tsize {
            return None;
        }
        
        // Find which octant contains our target
        let h = nsize / 2;
        let octant = ((if tx >= nx + h { 1 } else { 0 })
            | (if ty >= ny + h { 2 } else { 0 })
            | (if tz >= nz + h { 4 } else { 0 })) as usize;
        
        if (node.child_mask & (1 << octant)) == 0 {
            return Some(0); // Empty child
        }
        
        let offset = (node.child_mask & ((1 << octant) - 1)).count_ones();
        let child_idx = self.old_svo.children[(node.first_child + offset) as usize];
        
        let cx = nx + if (octant & 1) != 0 { h } else { 0 };
        let cy = ny + if (octant & 2) != 0 { h } else { 0 };
        let cz = nz + if (octant & 4) != 0 { h } else { 0 };
        
        self.walk_to_value(child_idx, cx, cy, cz, h, tx, ty, tz, tsize)
    }
    
    fn find_node_at(&self, node_idx: u32, nx: u32, ny: u32, nz: u32, nsize: u32, tx: u32, ty: u32, tz: u32, tsize: u32) -> Option<u32> {
        if node_idx as usize >= self.old_svo.nodes.len() {
            return None;
        }
        
        // If we've reached target size, return this node
        if nsize == tsize && nx == tx && ny == ty && nz == tz {
            return Some(node_idx);
        }
        
        let node = &self.old_svo.nodes[node_idx as usize];
        
        // If this node is a leaf, we can't go deeper
        if node.tag == 1 {
            return None;
        }
        
        // Find which octant contains our target
        let h = nsize / 2;
        let octant = ((if tx >= nx + h { 1 } else { 0 })
            | (if ty >= ny + h { 2 } else { 0 })
            | (if tz >= nz + h { 4 } else { 0 })) as usize;
        
        if (node.child_mask & (1 << octant)) == 0 {
            return None;
        }
        
        let offset = (node.child_mask & ((1 << octant) - 1)).count_ones();
        let child_idx = self.old_svo.children[(node.first_child + offset) as usize];
        
        let cx = nx + if (octant & 1) != 0 { h } else { 0 };
        let cy = ny + if (octant & 2) != 0 { h } else { 0 };
        let cz = nz + if (octant & 4) != 0 { h } else { 0 };
        
        self.find_node_at(child_idx, cx, cy, cz, h, tx, ty, tz, tsize)
    }

    fn copy_subtree(&mut self, old_idx: u32) -> PackedResult {
        let old_node = &self.old_svo.nodes[old_idx as usize];

        if old_node.tag == 1 {
            let idx = self.builder.get_leaf(old_node.value);
            return PackedResult::node(idx);
        }

        let mut child_results = [PackedResult::empty(); 8];
        let mask = old_node.child_mask;
        let mut current_child_ptr = old_node.first_child;

        for i in 0..8 {
            if (mask & (1 << i)) != 0 {
                let old_child_idx = self.old_svo.children[current_child_ptr as usize];
                current_child_ptr += 1;
                child_results[i] = self.copy_subtree(old_child_idx);
            }
        }

        self.finalize_node(&child_results)
    }

    fn resolve_child_ptr(
        &self,
        parent_node: Option<&Node>,
        parent_inherited: Option<u16>,
        octant: usize,
    ) -> (Option<u32>, Option<u16>) {
        if let Some(val) = parent_inherited {
            return (None, Some(val));
        }
        if let Some(node) = parent_node {
            if node.tag == 1 {
                return (None, Some(node.value));
            } else {
                if (node.child_mask & (1 << octant)) != 0 {
                    let offset = (node.child_mask & ((1 << octant) - 1)).count_ones();
                    let child_idx = self.old_svo.children[(node.first_child + offset) as usize];
                    return (Some(child_idx), None);
                }
            }
        }
        (None, None)
    }

    fn finalize_node(&mut self, results: &[PackedResult]) -> PackedResult {
        let mut child_mask = 0u8;
        let mut child_indices = [0u32; 8];
        let mut ptr = 0;
        let mut first_val = 0u16;

        for (i, res) in results.iter().enumerate() {
            if res.is_empty() {
                continue;
            }

            child_mask |= 1 << i;
            let (idx, val) = if let Some(v) = res.as_leaf() {
                (self.builder.get_leaf(v), v)
            } else if let Some(idx) = res.as_node() {
                let v = self.builder.nodes[idx as usize].value;
                (idx, v)
            } else {
                (0, 0)
            };
            child_indices[ptr] = idx;
            if ptr == 0 {
                first_val = val;
            }
            ptr += 1;
        }

        if child_mask == 0 {
            return PackedResult::empty();
        }

        let idx = self.builder.get_internal(child_mask, &child_indices[..ptr], first_val);
        PackedResult::node(idx)
    }
}

/// Thread-local buffer for SVO building operations (reusable Vec<u16>)
struct MortonBuffer(Vec<u16>);

impl Default for MortonBuffer {
    fn default() -> Self {
        Self(Vec::with_capacity(16 * 16 * 16))
    }
}

thread_local! {
    static TL_MORTON_BUFFER: RefCell<MortonBuffer> = RefCell::new(MortonBuffer::default());
    static TL_FAST_BUILDER: RefCell<FastBuilder> = RefCell::new(FastBuilder::new(512));
}

/* ==================================================================================
SECTION 5: PARALLEL SVDAG BUILDER (Unified with FastBuilder)
================================================================================== */

pub trait VoxelSource {
    fn voxel(&self, x: u32, y: u32, z: u32) -> Option<u16>;
    fn uniform_hint(&self, _x: u32, _y: u32, _z: u32, _s: u32) -> Option<Result<Option<u16>, ()>> {
        None
    }
    /// Fill a 16x16x16 buffer in Morton order (default: call voxel() for each position)
    fn fill_morton_buffer(&self, x0: u32, y0: u32, z0: u32, _size: u32, buffer: &mut [u16]) {
        for i in 0..buffer.len() {
            let (x, y, z) = decode_morton_32(i as u32);
            buffer[i] = self.voxel(x0 + x, y0 + y, z0 + z).unwrap_or(0);
        }
    }
    /// Optimized buffer fill - override for specialized implementations
    /// Returns true if optimized path was used, false to fall back to fill_morton_buffer
    fn fill_optimized(&self, _x0: u32, _y0: u32, _z0: u32, _buffer: &mut [u16]) -> bool {
        false
    }
}

#[derive(Clone, Debug)]
enum OutPar {
    Empty { empties: u64 },
    Leaf(u16),
    Tree { builder: FastBuilder, root: u32 },
}

#[derive(Clone, Copy)]
enum BuildResult {
    Empty { count: u64 },
    Leaf(u16),
    Node(u32),
}

pub struct BuildProgress {
    start: Instant,
    pub nodes: u64,
    pub leaves: u64,
    pub internals: u64,
    pub empties: u64,
    pub child_ptrs: u64,
}

impl BuildProgress {
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
            nodes: 0,
            leaves: 0,
            internals: 0,
            empties: 0,
            child_ptrs: 0,
        }
    }
    pub fn add_leaf(&mut self) {
        self.leaves += 1;
        self.nodes += 1;
    }
    pub fn add_empty(&mut self) {
        self.empties += 1;
    }
    pub fn finish(&self) {
        debug!(
            "[build] DONE nodes={} (leaf={}, int={}), childs={}, ~{:.2} MB, elapsed {:.2?}",
            self.nodes,
            self.leaves,
            self.internals,
            self.child_ptrs,
            (self.nodes as usize * std::mem::size_of::<Node>() + self.child_ptrs as usize * 4)
                as f64
                / 1_048_576.0,
            self.start.elapsed()
        );
    }
}

pub fn build_svo_par<S: VoxelSource + Sync + 'static>(
    src: &S,
    requested_size: u32,
    prog: &mut BuildProgress,
) -> Svo {
    let padded = requested_size.next_power_of_two();
    let t0 = Instant::now();

    let out = build_rec_parallel(src, 0, 0, 0, padded);

    let mut svo = Svo {
        nodes: Vec::new(),
        children: Vec::new(),
        root: None,
        padded_size: padded,
        requested_size,
    };

    match out {
        OutPar::Empty { empties } => {
            prog.empties += empties;
            prog.add_empty();
        }
        OutPar::Leaf(v) => {
            svo.nodes.push(Node {
                tag: 1,
                child_mask: 0,
                first_child: 0,
                value: v,
            });
            svo.root = Some(0);
            prog.add_leaf();
        }
        OutPar::Tree { mut builder, root } => {
            svo.nodes = std::mem::take(&mut builder.nodes);
            svo.children = std::mem::take(&mut builder.children);
            svo.root = Some(root);

            prog.nodes += svo.nodes.len() as u64;
            prog.empties += builder.empties_cnt;
            prog.child_ptrs += svo.children.len() as u64;

            // Re-calculate stats for debug
            let mut l = 0;
            let mut i = 0;
            for n in &svo.nodes {
                if n.tag == 1 {
                    l += 1;
                } else {
                    i += 1;
                }
            }
            prog.leaves = l;
            prog.internals = i;
        }
    }

    debug!(
        "SVDAG(par+fast) built in {:.2?}: nodes={} (unique), childs={}, ~{:.2} MB",
        t0.elapsed(),
        svo.nodes.len(),
        svo.children.len(),
        (svo.nodes.len() * 8 + svo.children.len() * 4) as f64 / 1_048_576.0
    );
    prog.finish();
    svo
}

fn build_rec_parallel<S: VoxelSource + Sync + 'static>(
    src: &S,
    x0: u32,
    y0: u32,
    z0: u32,
    size: u32,
) -> OutPar {
    // 1. Uniformity Hint
    if let Some(h) = src.uniform_hint(x0, y0, z0, size) {
        match h {
            Ok(None) => {
                return OutPar::Empty {
                    empties: (size as u64).pow(3),
                }
            }
            Ok(Some(v)) => return OutPar::Leaf(v),
            Err(()) => {}
        }
    }

    // 2. Base Cases
    if size == 1 {
        return match src.voxel(x0, y0, z0) {
            Some(v) => OutPar::Leaf(v),
            None => OutPar::Empty { empties: 1 },
        };
    }

    // 3. Iterative leaf builder for small chunks (16^3)
    if size == 16 {
        return TL_MORTON_BUFFER.with(|cell| {
            let mut morton_buf = cell.borrow_mut();
            let mut total_empties = 0;
            let mut builder = FastBuilder::new(512);

            let res =
                build_iterative_16_dag(src, &mut morton_buf, &mut builder, x0, y0, z0, &mut total_empties);

            builder.empties_cnt = total_empties;

            match res {
                BuildResult::Empty { count } => OutPar::Empty { empties: count },
                BuildResult::Leaf(v) => OutPar::Leaf(v),
                BuildResult::Node(root_idx) => OutPar::Tree {
                    builder,
                    root: root_idx,
                },
            }
        });
    }

    // 4. Parallel Recursion
    let h = size / 2;
    let (top, bottom) = join(
        || {
            let (t0, t1) = join(
                || build_rec_parallel(src, x0, y0, z0, h),
                || build_rec_parallel(src, x0 + h, y0, z0, h),
            );
            let (t2, t3) = join(
                || build_rec_parallel(src, x0, y0 + h, z0, h),
                || build_rec_parallel(src, x0 + h, y0 + h, z0, h),
            );
            [t0, t1, t2, t3]
        },
        || {
            let (b0, b1) = join(
                || build_rec_parallel(src, x0, y0, z0 + h, h),
                || build_rec_parallel(src, x0 + h, y0, z0 + h, h),
            );
            let (b2, b3) = join(
                || build_rec_parallel(src, x0, y0 + h, z0 + h, h),
                || build_rec_parallel(src, x0 + h, y0 + h, z0 + h, h),
            );
            [b0, b1, b2, b3]
        },
    );

    let kids = [
        top[0].clone(),
        top[1].clone(),
        top[2].clone(),
        top[3].clone(),
        bottom[0].clone(),
        bottom[1].clone(),
        bottom[2].clone(),
        bottom[3].clone(),
    ];
    merge_subtrees_dag(kids)
}

fn merge_subtrees_dag(kids: [OutPar; 8]) -> OutPar {
    let mut mask: u8 = 0;
    let mut all_empty = true;
    let mut all_leaf_same = true;
    let mut first_leaf: Option<u16> = None;
    let mut total_empties = 0;
    let mut type_count = [0u8; ca16::MAX_TYPES];

    // 1. Analyze Children
    for (i, k) in kids.iter().enumerate() {
        match k {
            OutPar::Empty { empties } => total_empties += empties,
            OutPar::Leaf(v) => {
                all_empty = false;
                mask |= 1 << i;
                bump_type(*v, &mut type_count);
                match first_leaf {
                    None => first_leaf = Some(*v),
                    Some(fv) if fv != *v => all_leaf_same = false,
                    _ => {}
                }
            }
            OutPar::Tree {
                builder: t,
                root: r,
            } => {
                all_empty = false;
                all_leaf_same = false;
                mask |= 1 << i;
                total_empties += t.empties_cnt;
                bump_type(t.nodes[*r as usize].value, &mut type_count);
            }
        }
    }

    if all_empty {
        return OutPar::Empty {
            empties: total_empties,
        };
    }
    if mask == 0xFF && all_leaf_same {
        return OutPar::Leaf(first_leaf.unwrap());
    }

    // 2. Setup Parent Builder
    let mut parent_builder = FastBuilder::new(256);
    parent_builder.empties_cnt = total_empties;
    let mut parent_child_indices = [0u32; 8];
    let mut ptr = 0;

    // 3. Import Children
    for k in kids {
        match k {
            OutPar::Empty { .. } => {}
            OutPar::Leaf(v) => {
                let idx = parent_builder.get_leaf(v);
                parent_child_indices[ptr] = idx;
                ptr += 1;
            }
            OutPar::Tree {
                builder: child_builder,
                root: child_root,
            } => {
                // We reuse a vector for memoization to avoid allocations per node import
                let mut memo = vec![u32::MAX; child_builder.nodes.len()];
                let imported_idx =
                    import_fast_builder(&mut parent_builder, &child_builder, child_root, &mut memo);

                parent_child_indices[ptr] = imported_idx;
                ptr += 1;
            }
        }
    }

    let parent_val = calculate_parent_value(&type_count);
    let root_idx = parent_builder.get_internal(mask, &parent_child_indices[..ptr], parent_val);

    OutPar::Tree {
        builder: parent_builder,
        root: root_idx,
    }
}

fn import_fast_builder(
    dst: &mut FastBuilder,
    src: &FastBuilder,
    node_idx: u32,
    memo: &mut Vec<u32>,
) -> u32 {
    let cached = memo[node_idx as usize];
    if cached != u32::MAX {
        return cached;
    }

    let node = &src.nodes[node_idx as usize];

    let result_idx = if node.tag == 1 {
        dst.get_leaf(node.value)
    } else {
        let child_count = node.child_mask.count_ones() as usize;
        let start = node.first_child as usize;
        let mut new_child_indices = [0u32; 8];

        for i in 0..child_count {
            let original_child_idx = src.children[start + i];
            new_child_indices[i] = import_fast_builder(dst, src, original_child_idx, memo);
        }

        dst.get_internal(
            node.child_mask,
            &new_child_indices[..child_count],
            node.value,
        )
    };

    memo[node_idx as usize] = result_idx;
    result_idx
}

fn build_iterative_16_dag<S: VoxelSource + 'static>(
    src: &S,
    morton_buf: &mut MortonBuffer,
    builder: &mut FastBuilder,
    x0: u32,
    y0: u32,
    z0: u32,
    total_empties: &mut u64,
) -> BuildResult {
    const SIZE: u32 = 16;
    const COUNT: usize = (SIZE * SIZE * SIZE) as usize;

    // Use workspace buffer for Morton generation
    morton_buf.0.resize(COUNT, 0);
    let buffer = &mut morton_buf.0[0..COUNT];

    // Try optimized path first, fall back to generic
    if !src.fill_optimized(x0, y0, z0, buffer) {
        src.fill_morton_buffer(x0, y0, z0, SIZE, buffer);
    }

    let mut level_indices: Vec<BuildResult> = Vec::with_capacity(512);

    // Level 0: Leaves (from grid)
    for i in (0..COUNT).step_by(8) {
        let chunk = &buffer[i..i + 8];
        let mut mask: u8 = 0;
        let mut all_same = true;
        let first = chunk[0];
        let mut type_count = [0u8; ca16::MAX_TYPES];

        for (j, &val) in chunk.iter().enumerate() {
            if val != 0 {
                mask |= 1 << j;
                if val != first {
                    all_same = false;
                }
                bump_type(val, &mut type_count);
            } else {
                all_same = false;
            }
        }

        if mask == 0 {
            *total_empties += 8;
            level_indices.push(BuildResult::Empty { count: 8 });
            continue;
        }
        if mask == 0xFF && all_same {
            level_indices.push(BuildResult::Leaf(first));
            continue;
        }

        let mut children_indices = [0u32; 8];
        let mut ptr = 0;
        for &val in chunk {
            if val != 0 {
                children_indices[ptr] = builder.get_leaf(val);
                ptr += 1;
            } else {
                *total_empties += 1;
            }
        }

        let parent_val = calculate_parent_value(&type_count);
        let idx = builder.get_internal(mask, &children_indices[..ptr], parent_val);
        level_indices.push(BuildResult::Node(idx));
    }

    // Upper Levels
    let mut current_level = level_indices;
    while current_level.len() > 1 {
        let next_capacity = current_level.len() / 8;
        let mut next_level = Vec::with_capacity(next_capacity);

        for chunk in current_level.chunks(8) {
            let mut mask: u8 = 0;
            let mut all_leaf_same = true;
            let mut first_leaf_val = None;
            let mut combined_empties = 0;
            let mut type_count = [0u8; ca16::MAX_TYPES];

            for (j, res) in chunk.iter().enumerate() {
                match res {
                    BuildResult::Empty { count } => combined_empties += count,
                    BuildResult::Leaf(v) => {
                        mask |= 1 << j;
                        bump_type(*v, &mut type_count);
                        match first_leaf_val {
                            None => first_leaf_val = Some(*v),
                            Some(fv) if fv != *v => all_leaf_same = false,
                            _ => {}
                        }
                    }
                    BuildResult::Node(idx) => {
                        mask |= 1 << j;
                        all_leaf_same = false;
                        bump_type(builder.nodes[*idx as usize].value, &mut type_count);
                    }
                }
            }

            if mask == 0 {
                next_level.push(BuildResult::Empty {
                    count: combined_empties,
                });
                continue;
            }
            if mask == 0xFF && all_leaf_same {
                next_level.push(BuildResult::Leaf(first_leaf_val.unwrap()));
                continue;
            }

            let mut children_indices = [0u32; 8];
            let mut ptr = 0;
            for res in chunk {
                match res {
                    BuildResult::Empty { count } => *total_empties += count,
                    BuildResult::Leaf(v) => {
                        children_indices[ptr] = builder.get_leaf(*v);
                        ptr += 1;
                    }
                    BuildResult::Node(idx) => {
                        children_indices[ptr] = *idx;
                        ptr += 1;
                    }
                }
            }

            let parent_val = calculate_parent_value(&type_count);
            let idx = builder.get_internal(mask, &children_indices[..ptr], parent_val);
            next_level.push(BuildResult::Node(idx));
        }
        current_level = next_level;
    }

    current_level[0]
}

/* ==================================================================================
SECTION 6: UTILS
================================================================================== */

#[inline(always)]
fn bump_type(v: u16, type_count: &mut [u8; ca16::MAX_TYPES]) {
    let ty = ca16::ty_raw(v) as usize;
    if ty < type_count.len() {
        type_count[ty] = type_count[ty].wrapping_add(1);
    }
}

#[inline(always)]
fn calculate_parent_value(type_count: &[u8; ca16::MAX_TYPES]) -> u16 {
    if type_count[ca16::Veget::ID as usize] > 0 {
        return ca16::Veget::new(0, ca16::QTY_MAX);
    }

    // Otherwise find dominant
    let mut best_t: u16 = 0;
    let mut best_c: u8 = 0;
    for t in 0..ca16::MAX_TYPES {
        if type_count[t] > best_c {
            best_c = type_count[t];
            best_t = t as u16;
        }
    }

    // Construct default for that type
    ca16::pack_raw(best_t, 0, ca16::QTY_MAX)
}
