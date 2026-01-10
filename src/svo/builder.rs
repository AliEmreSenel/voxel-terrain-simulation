use rustc_hash::FxHashMap;

use super::types::Node;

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
    leaf_cache: FxHashMap<u16, u32>,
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
pub(crate) fn fold_hash(mask: u8, children: &[u32; 8]) -> u64 {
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
