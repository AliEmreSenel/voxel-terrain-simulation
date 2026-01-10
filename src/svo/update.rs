use crate::ca::ca16;
use crate::chunk::{Chunk, CHUNK_SIZE};
use crate::utils::spread_bits;
use glam::IVec3;
use rustc_hash::FxHashMap;

use super::builder::FastBuilder;
use super::types::{Node, PackedResult, Svo};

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
    
    pub fn update_from_chunks(
        &self,
        dirty_chunks: &[Chunk],
        dirty_min: IVec3,
        dirty_max: IVec3,
    ) -> Self {
        if dirty_chunks.is_empty() {
            return self.clone();
        }
        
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

    fn build_grid_iterative_16(&mut self, x0: u32, y0: u32, z0: u32) -> PackedResult {
        let mut level_512 = [PackedResult::empty(); 512];
        let mut accum_or = 0u16;
        let mut is_uniform = true;
        let mut first_val = None;

        let base_offset =
            (x0 as usize) + (y0 as usize * self.stride_y) + (z0 as usize * self.stride_z);

        for bz in 0..8 {
            let z_start = base_offset + (bz * 2) * self.stride_z;
            for by in 0..8 {
                let y_start = z_start + (by * 2) * self.stride_y;
                for bx in 0..8 {
                    let block_idx = (spread_bits(bz as u32) << 2)
                        | (spread_bits(by as u32) << 1)
                        | spread_bits(bx as u32);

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

                    level_512[block_idx as usize] = self.reduce_leaves_to_node(&vals);

                    for &v in &vals {
                        accum_or |= v;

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

        if accum_or == 0 {
            return PackedResult::empty();
        }

        if is_uniform {
            if let Some(v) = first_val {
                return PackedResult::leaf(v);
            }
        }

        let mut level_64 = [PackedResult::empty(); 64];
        for i in 0..64 {
            let chunk = &level_512[i * 8..(i + 1) * 8];
            level_64[i] = self.finalize_node(chunk, None);
        }

        let mut level_8 = [PackedResult::empty(); 8];
        for i in 0..8 {
            let chunk = &level_64[i * 8..(i + 1) * 8];
            level_8[i] = self.finalize_node(chunk, None);
        }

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

        if size == CHUNK_SIZE {
            return self.build_from_chunk(x, y, z, old_node_idx, inherited_val);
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

            child_results[i] = self.rebuild_from_chunks(cx, cy, cz, h, child_old_idx, child_inherited);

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

        self.finalize_node(&child_results)
    }

    fn build_from_chunk(&mut self, x0: u32, y0: u32, z0: u32, old_node_idx: Option<u32>, inherited_val: Option<u16>) -> PackedResult {
        let chunk_coords = IVec3::new(
            (x0 / CHUNK_SIZE) as i32,
            (y0 / CHUNK_SIZE) as i32,
            (z0 / CHUNK_SIZE) as i32,
        );

        if let Some(chunk) = self.chunk_map.get(&chunk_coords) {
            return self.build_from_chunk_data(chunk);
        }

        if let Some(val) = inherited_val {
            if ca16::is_air(val) {
                return PackedResult::empty();
            }
            return PackedResult::leaf(val);
        }
        
        if let Some(idx) = old_node_idx {
            return self.copy_subtree(idx);
        }
        
        if let Some(root) = self.old_svo.root {
            if let Some(old_val) = self.get_old_svo_value_at(x0, y0, z0, CHUNK_SIZE) {
                if ca16::is_air(old_val) {
                    return PackedResult::empty();
                }
                return PackedResult::leaf(old_val);
            }
            if let Some(node_idx) = self.find_node_at(root, 0, 0, 0, self.old_svo.padded_size, x0, y0, z0, CHUNK_SIZE) {
                return self.copy_subtree(node_idx);
            }
        }

        PackedResult::empty()
    }
    
    fn build_from_chunk_data(&mut self, chunk: &Chunk) -> PackedResult {
        let mut level_512 = [PackedResult::empty(); 512];
        let mut accum_or = 0u16;
        let mut is_uniform = true;
        let mut first_val = None;

        for bz in 0..8u32 {
            for by in 0..8u32 {
                for bx in 0..8u32 {
                    let block_idx = (spread_bits(bz) << 2)
                        | (spread_bits(by) << 1)
                        | spread_bits(bx);
                    
                    let x0 = bx * 2;
                    let y0 = by * 2;
                    let z0 = bz * 2;
                    
                    let vals = [
                        chunk.data[Chunk::local_to_idx(x0,     y0,     z0)],
                        chunk.data[Chunk::local_to_idx(x0 + 1, y0,     z0)],
                        chunk.data[Chunk::local_to_idx(x0,     y0 + 1, z0)],
                        chunk.data[Chunk::local_to_idx(x0 + 1, y0 + 1, z0)],
                        chunk.data[Chunk::local_to_idx(x0,     y0,     z0 + 1)],
                        chunk.data[Chunk::local_to_idx(x0 + 1, y0,     z0 + 1)],
                        chunk.data[Chunk::local_to_idx(x0,     y0 + 1, z0 + 1)],
                        chunk.data[Chunk::local_to_idx(x0 + 1, y0 + 1, z0 + 1)],
                    ];
                    
                    let mut mask = 0u8;
                    let mut children = [0u32; 8];
                    let mut ptr = 0;
                    let mut local_first = 0u16;
                    let mut local_uniform = true;
                    let mut local_found = false;
                    
                    for (sub, &val) in vals.iter().enumerate() {
                        accum_or |= val;
                        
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

        let mut level_64 = [PackedResult::empty(); 64];
        for oct64 in 0..64 {
            let base = oct64 * 8;
            let children = &level_512[base..base + 8];
            level_64[oct64] = self.reduce_results(children);
        }

        let mut level_8 = [PackedResult::empty(); 8];
        for oct8 in 0..8 {
            let base = oct8 * 8;
            let children = &level_64[base..base + 8];
            level_8[oct8] = self.reduce_results(children);
        }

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
        
        if node.tag == 1 {
            return Some(node.value);
        }
        
        if nsize == tsize {
            return None;
        }
        
        let h = nsize / 2;
        let octant = ((if tx >= nx + h { 1 } else { 0 })
            | (if ty >= ny + h { 2 } else { 0 })
            | (if tz >= nz + h { 4 } else { 0 })) as usize;
        
        if (node.child_mask & (1 << octant)) == 0 {
            return Some(0);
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
        
        if nsize == tsize && nx == tx && ny == ty && nz == tz {
            return Some(node_idx);
        }
        
        let node = &self.old_svo.nodes[node_idx as usize];
        
        if node.tag == 1 {
            return None;
        }
        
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
