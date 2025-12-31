// svo.rs
use crate::ca::ca16::{self, CellType};
use crate::utils::decode_morton_32;
use crate::world_gen::perlin::PerlinWorld;
use log::debug;
use rayon::join;
use rustc_hash::FxHashMap;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::ops::{Add, Sub};
use std::time::Instant;

/* ==================================================================================
SECTION 1: CORE DATA STRUCTURES (CPU & GPU)
================================================================================== */

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IVec3 {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}
impl IVec3 {
    pub const ZERO: Self = Self { x: 0, y: 0, z: 0 };
    pub const ONE: Self = Self { x: 1, y: 1, z: 1 };

    #[inline(always)]
    pub fn new(x: i32, y: i32, z: i32) -> Self {
        Self { x, y, z }
    }
    #[inline(always)]
    pub fn splat(v: i32) -> Self {
        Self { x: v, y: v, z: v }
    }
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        Self {
            x: self.x.min(other.x),
            y: self.y.min(other.y),
            z: self.z.min(other.z),
        }
    }
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        Self {
            x: self.x.max(other.x),
            y: self.y.max(other.y),
            z: self.z.max(other.z),
        }
    }
}

impl Add for IVec3 {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Self {
            x: self.x + other.x,
            y: self.y + other.y,
            z: self.z + other.z,
        }
    }
}

impl Sub for IVec3 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        Self {
            x: self.x - other.x,
            y: self.y - other.y,
            z: self.z - other.z,
        }
    }
}

/// Compact SVDAG node (CPU). 8 bytes.
/// - tag: 1 = Leaf(value), 2 = Internal(child_mask, first_child)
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

impl Svo {
    /// Partially rebuilds the SVO.
    /// - Areas OUTSIDE `dirty_min`..`dirty_max` are copied from `self` (fast).
    /// - Areas INSIDE are rebuilt from `grid`.
    pub fn update_from_dense_grid(
        &self,
        padded_size: u32,
        grid: &[u16],
        dirty_min: IVec3,
        dirty_max: IVec3,
    ) -> Self {
        let mut builder = Subtree::default();
        let stride_y = padded_size as usize;
        let stride_z = (padded_size * padded_size) as usize;

        // Context to pass down recursively
        let mut ctx = UpdateContext {
            old_svo: self,
            grid,
            dirty_min,
            dirty_max,
            builder: &mut builder,
            stride_y,
            stride_z,
        };

        // Start recursion at root
        let new_root = ctx.rebuild_rec(0, 0, 0, padded_size, self.root, None);

        // Finalize Svo struct
        let new_svo = Svo {
            nodes: std::mem::take(&mut builder.nodes),
            children: std::mem::take(&mut builder.children),
            root: new_root.node_idx(),
            padded_size,
            requested_size: self.requested_size,
        };
        new_svo
    }
}

// --- Helper Structures ---

struct UpdateContext<'a> {
    old_svo: &'a Svo,
    grid: &'a [u16],
    dirty_min: IVec3,
    dirty_max: IVec3,
    builder: &'a mut Subtree,
    stride_y: usize,
    stride_z: usize,
}

#[derive(Copy, Clone)]
enum RecResult {
    Empty,
    Leaf(u16),
    Node(u32),
}

impl RecResult {
    fn node_idx(self) -> Option<u32> {
        match self {
            RecResult::Node(idx) => Some(idx),
            _ => None,
        }
    }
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
    ) -> RecResult {
        // 1. Intersection Test
        // Check if this node's volume intersects the dirty bounding box.
        let max_x = x + size - 1;
        let max_y = y + size - 1;
        let max_z = z + size - 1;

        let intersects = !(max_x < self.dirty_min.x as u32
            || x > self.dirty_max.x as u32
            || max_y < self.dirty_min.y as u32
            || y > self.dirty_max.y as u32
            || max_z < self.dirty_min.z as u32
            || z > self.dirty_max.z as u32);

        // 2. CLEAN CASE: Reuse old SVO nodes
        if !intersects {
            // If we have an explicit old node, we copy it deep (structure reuse).
            if let Some(idx) = old_node_idx {
                return self.copy_subtree(idx);
            }
            // If we are in a "virtual leaf" (inherited value), preserve it.
            if let Some(val) = inherited_val {
                if ca16::is_air(val) {
                    return RecResult::Empty;
                }
                return RecResult::Leaf(val);
            }
            return RecResult::Empty;
        }

        // 3. DIRTY CASE: Rebuild from Grid

        // Base Case: Switch to direct grid sampling at 16^3 (matches chunk size)
        // or keep recursing. Switching at 16 is efficient.
        if size == 16 {
            return self.build_grid_rec(x, y, z, size);
        }

        let h = size / 2;
        let mut child_results = [RecResult::Empty; 8];
        let mut all_empty = true;

        // Prepare to look up children in the old SVO
        let mut old_node_data = None;
        if let Some(idx) = old_node_idx {
            old_node_data = Some(&self.old_svo.nodes[idx as usize]);
        }

        for i in 0..8 {
            let cx = x + (if (i & 1) != 0 { h } else { 0 });
            let cy = y + (if (i & 2) != 0 { h } else { 0 });
            let cz = z + (if (i & 4) != 0 { h } else { 0 });

            // Resolve what the "old" node for this child was.
            let (child_old_idx, child_inherited) =
                self.resolve_child_ptr(old_node_data, inherited_val, i);

            child_results[i] = self.rebuild_rec(cx, cy, cz, h, child_old_idx, child_inherited);

            if !matches!(child_results[i], RecResult::Empty) {
                all_empty = false;
            }
        }

        if all_empty {
            return RecResult::Empty;
        }

        // Deduplication / Merging Logic
        if let RecResult::Leaf(first_val) = child_results[0] {
            let mut all_same = true;
            for i in 1..8 {
                match child_results[i] {
                    RecResult::Leaf(v) if v == first_val => {}
                    _ => {
                        all_same = false;
                        break;
                    }
                }
            }
            if all_same {
                return RecResult::Leaf(first_val);
            }
        }

        // Construct Internal Node
        let mut child_mask = 0u8;
        let mut child_indices = Vec::with_capacity(8);

        for (i, res) in child_results.iter().enumerate() {
            match res {
                RecResult::Empty => {}
                RecResult::Leaf(val) => {
                    child_mask |= 1 << i;
                    let idx = self.builder.insert_dedup(NodeKey::Leaf(*val), None);
                    child_indices.push(idx);
                }
                RecResult::Node(idx) => {
                    child_mask |= 1 << i;
                    child_indices.push(*idx);
                }
            }
        }

        let node_idx = self
            .builder
            .insert_dedup(NodeKey::Internal(child_mask, child_indices), None);
        RecResult::Node(node_idx)
    }

    /// Recursively copies a subtree from `old_svo` into `builder`.
    fn copy_subtree(&mut self, old_idx: u32) -> RecResult {
        let old_node = &self.old_svo.nodes[old_idx as usize];

        // 1. Leaf Node
        if old_node.tag == 1 {
            return RecResult::Leaf(old_node.value);
        }

        // 2. Internal Node
        let mut new_child_indices = Vec::new();
        let mut mask = old_node.child_mask;
        let mut current_child_ptr = old_node.first_child;

        for i in 0..8 {
            if (mask & (1 << i)) != 0 {
                let old_child_idx = self.old_svo.children[current_child_ptr as usize];
                current_child_ptr += 1;

                let res = self.copy_subtree(old_child_idx);
                match res {
                    RecResult::Node(idx) => new_child_indices.push(idx),
                    RecResult::Leaf(val) => {
                        let idx = self.builder.insert_dedup(NodeKey::Leaf(val), None);
                        new_child_indices.push(idx);
                    }
                    RecResult::Empty => {
                        mask &= !(1 << i);
                    }
                }
            }
        }

        if mask == 0 {
            return RecResult::Empty;
        }

        let new_idx = self.builder.insert_dedup(
            NodeKey::Internal(mask, new_child_indices),
            Some(old_node.value),
        );
        RecResult::Node(new_idx)
    }

    /// Determines the inputs for the recursive step based on the parent state.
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

    /// Builds uniformely from the dense grid.
    fn build_grid_rec(&mut self, x: u32, y: u32, z: u32, size: u32) -> RecResult {
        if size == 1 {
            let idx = (x as usize) + (y as usize * self.stride_y) + (z as usize * self.stride_z);
            let val = self.grid[idx];
            if ca16::is_air(val) {
                return RecResult::Empty;
            } else {
                return RecResult::Leaf(val);
            }
        }

        let h = size / 2;
        let mut results = [RecResult::Empty; 8];
        let mut all_empty = true;

        for i in 0..8 {
            let cx = x + (if (i & 1) != 0 { h } else { 0 });
            let cy = y + (if (i & 2) != 0 { h } else { 0 });
            let cz = z + (if (i & 4) != 0 { h } else { 0 });

            results[i] = self.build_grid_rec(cx, cy, cz, h);
            if !matches!(results[i], RecResult::Empty) {
                all_empty = false;
            }
        }

        if all_empty {
            return RecResult::Empty;
        }

        // Merge logic
        if let RecResult::Leaf(v0) = results[0] {
            let mut all_same = true;
            for i in 1..8 {
                match results[i] {
                    RecResult::Leaf(v) if v == v0 => {}
                    _ => {
                        all_same = false;
                        break;
                    }
                }
            }
            if all_same {
                return RecResult::Leaf(v0);
            }
        }

        let mut mask = 0;
        let mut children = Vec::with_capacity(8);
        for (i, res) in results.iter().enumerate() {
            match res {
                RecResult::Empty => {}
                RecResult::Leaf(val) => {
                    mask |= 1 << i;
                    children.push(self.builder.insert_dedup(NodeKey::Leaf(*val), None));
                }
                RecResult::Node(idx) => {
                    mask |= 1 << i;
                    children.push(*idx);
                }
            }
        }
        RecResult::Node(
            self.builder
                .insert_dedup(NodeKey::Internal(mask, children), None),
        )
    }
}

/// GPU-friendly node (16 bytes). WGSL layout compatible.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuNode {
    pub first_child: u32,
    pub data: u32, // Packed: Tag(8) | Mask(8) | Value(16)
}
unsafe impl bytemuck::Zeroable for GpuNode {}
unsafe impl bytemuck::Pod for GpuNode {}

#[repr(C)]
pub struct GpuSvo {
    pub nodes: Vec<GpuNode>,
    pub children: Vec<u32>,
    pub root_index: u32,
    pub padded_size: u32,
    pub requested_size: u32,
}

impl From<&Svo> for GpuSvo {
    fn from(s: &Svo) -> Self {
        if s.root.is_none() {
            return Self {
                nodes: vec![GpuNode {
                    data: (1u32 << 24), // Tag=1 (Leaf), Value=0 (Air)
                    first_child: 0,
                }],
                children: Vec::new(),
                root_index: 0,
                padded_size: s.padded_size,
                requested_size: s.requested_size,
            };
        }

        let nodes: Vec<GpuNode> = s
            .nodes
            .iter()
            .map(|n| GpuNode {
                data: (n.tag as u32) << 24 | (n.child_mask as u32) << 16 | (n.value as u32),
                first_child: n.first_child,
            })
            .collect();

        Self {
            nodes,
            children: s.children.clone(),
            root_index: s.root.unwrap(),
            padded_size: s.padded_size,
            requested_size: s.requested_size,
        }
    }
}

/// Build progress tracker.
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

    #[inline]
    pub fn add_leaf(&mut self) {
        self.leaves += 1;
        self.nodes += 1;
    }

    #[inline]
    pub fn add_empty(&mut self) {
        self.empties += 1;
    }

    pub fn finish(&self) {
        let bytes = self.nodes as usize * std::mem::size_of::<Node>()
            + self.child_ptrs as usize * std::mem::size_of::<u32>();
        debug!(
            "[build] DONE nodes={} (leaf={}, int={}), childs={}, ~{:.2} MB, elapsed {:.2?}",
            self.nodes,
            self.leaves,
            self.internals,
            self.child_ptrs,
            bytes as f64 / 1_048_576.0,
            self.start.elapsed()
        );
    }
}

/* ==================================================================================
SECTION 2: WORKSPACE & THREADING
================================================================================== */

/// Hashable key for SVDAG deduplication
#[derive(Eq, PartialEq, Clone, Debug)]
pub enum NodeKey {
    Leaf(u16),
    Internal(u8, Vec<u32>),
}

// Custom Hash to ensure we only hash data content, not Vec metadata
impl Hash for NodeKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            NodeKey::Leaf(v) => {
                0u8.hash(state);
                v.hash(state);
            }
            NodeKey::Internal(mask, children) => {
                1u8.hash(state);
                mask.hash(state);
                children.hash(state);
            }
        }
    }
}

#[derive(Default, Clone)]
pub struct EventScheduler {
    /// Maps [Tick -> Set of Addresses to Update]
    timeline: BTreeMap<u64, HashSet<usize>>, 

    /// Maps [Address -> Tick]. Used to verify if a block is already scheduled
    pending_lookup: HashMap<usize, u64>,

    pub current_tick: u64,
}

impl EventScheduler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Schedules an update. If an update was already pending, it is overwritten (debounced).
    pub fn schedule(&mut self, idx: usize, delay: u32) {
        // Rule: Default is 0 (next tick) -> delay 0 means execute at current_tick + 1
        let target_tick = self.current_tick + (delay as u64).max(1);

        // 1. Cancel existing pending update for this block (Debounce)
        if let Some(old_tick) = self.pending_lookup.remove(&idx) {
            // Optimization: If it's the same tick, do nothing
            if old_tick == target_tick {
                self.pending_lookup.insert(idx, target_tick);
                return;
            }
            // Remove from the old bucket
            if let Some(bucket) = self.timeline.get_mut(&old_tick) {
                bucket.remove(&idx);
                // [Optimization] If bucket is empty, remove the tick entry 
                // to keep BTreeMap clean and pop_batch fast
                if bucket.is_empty() {
                    self.timeline.remove(&old_tick);
                }
            }
        }

        // 2. Insert new update
        self.pending_lookup.insert(idx, target_tick);
        self.timeline.entry(target_tick).or_default().insert(idx);
    }

    /// Schedules immediate neighbor updates (delay = 1 tick).
    /// Does NOT remove existing future updates (e.g. a long-term growth timer),
    /// unless we decide neighbor updates should override everything.
    pub fn wake_neighbor(&mut self, idx: usize) {
        // We use schedule(idx, 0) effectively
        self.schedule(idx, 0);
    }

    /// Advances time and returns the set of unique indices to process this tick.
    pub fn pop_batch(&mut self) -> Option<HashSet<usize>> {
        // 1. Get the smallest tick number currently in the timeline
        // Since BTreeMap is sorted, the first key is the earliest scheduled event.
        let next_tick = *self.timeline.keys().next()?;

        // 2. Ensure we don't go backwards (sanity check), then jump time forward
        if next_tick > self.current_tick {
            self.current_tick = next_tick;
        }
        // 3. Remove and return that batch
        if let Some(batch) = self.timeline.remove(&self.current_tick) {
            // Cleanup lookup table
            for &idx in &batch {
                self.pending_lookup.remove(&idx);
            }
            Some(batch)
        } else {
            None
        }
    }
}

#[derive(Clone)]
pub struct SimulationWorkspace {
    // scheduler
    pub scheduler: EventScheduler,

    // Buffers for Physics/CA
    pub current: Vec<u16>,
    pub next: Vec<u16>,
    // Reusable buffers for SVDAG Construction
    pub build_nodes: Vec<Node>,
    pub build_children: Vec<u32>,
    // Cache for local SVDAG deduplication (Using FxHashMap for speed)
    pub dedup_cache: FxHashMap<NodeKey, u32>,
}

impl SimulationWorkspace {
    pub fn new() -> Self {
        Self {
            scheduler: EventScheduler::new(),
            current: Vec::new(),
            next: Vec::new(),
            build_nodes: Vec::with_capacity(4096),
            build_children: Vec::with_capacity(4096),
            dedup_cache: FxHashMap::default(),
        }
    }

    pub fn ensure_size(&mut self, n: usize) {
        let len = n * n * n;
        if self.current.len() != len {
            self.current.resize(len, 0);
            self.next.resize(len, 0);
        } else {
            self.current.fill(0);
        }
    }

    pub fn reset_svo(&mut self) {
        self.build_nodes.clear();
        self.build_children.clear();
        self.dedup_cache.clear();
    }
}

/// Helper to insert node components avoiding borrow errors.
fn insert_dedup_raw(
    nodes: &mut Vec<Node>,
    children: &mut Vec<u32>,
    cache: &mut FxHashMap<NodeKey, u32>,
    key: NodeKey,
) -> u32 {
    if let Some(&idx) = cache.get(&key) {
        return idx;
    }

    let idx = nodes.len() as u32;

    match &key {
        NodeKey::Leaf(val) => {
            nodes.push(Node {
                first_child: 0,
                tag: 1,
                child_mask: 0,
                value: *val,
            });
        }
        NodeKey::Internal(mask, child_indices) => {
            let first_child_ptr = children.len() as u32;
            children.extend_from_slice(child_indices);
            nodes.push(Node {
                first_child: first_child_ptr,
                tag: 2,
                child_mask: *mask,
                value: 0, // Value populated by caller
            });
        }
    }

    cache.insert(key, idx);
    idx
}

thread_local! {
    static TL_WORKSPACE: RefCell<SimulationWorkspace> = RefCell::new(SimulationWorkspace::new());
}

/* ==================================================================================
SECTION 3: VOXEL INTERFACES & UTILS
================================================================================== */

pub trait VoxelSource {
    fn voxel(&self, x: u32, y: u32, z: u32) -> Option<u16>;

    fn uniform_hint(
        &self,
        _x0: u32,
        _y0: u32,
        _z0: u32,
        _size: u32,
    ) -> Option<Result<Option<u16>, ()>> {
        None
    }

    fn fill_morton_buffer(&self, x0: u32, y0: u32, z0: u32, _size: u32, buffer: &mut [u16]) {
        for i in 0..buffer.len() {
            let (x, y, z) = decode_morton_32(i as u32);
            buffer[i] = self.voxel(x0 + x, y0 + y, z0 + z).unwrap_or(0);
        }
    }
}

/* ==================================================================================
SECTION 4: PARALLEL SVDAG BUILDER
================================================================================== */

#[derive(Default, Clone, Debug)]
struct Subtree {
    nodes: Vec<Node>,
    children: Vec<u32>,
    root: Option<u32>,
    dedup_map: FxHashMap<NodeKey, u32>,
    leaves: u64,
    internals: u64,
    empties: u64,
}

impl Subtree {
    fn insert_dedup(&mut self, key: NodeKey, explicit_value: Option<u16>) -> u32 {
        if let Some(&idx) = self.dedup_map.get(&key) {
            return idx;
        }

        let idx = self.nodes.len() as u32;
        match &key {
            NodeKey::Leaf(val) => {
                self.nodes.push(Node {
                    first_child: 0,
                    tag: 1,
                    child_mask: 0,
                    value: *val,
                });
                self.leaves += 1;
            }
            NodeKey::Internal(mask, child_indices) => {
                let first_child = self.children.len() as u32;
                self.children.extend_from_slice(child_indices);
                self.nodes.push(Node {
                    first_child,
                    tag: 2,
                    child_mask: *mask,
                    value: explicit_value.unwrap_or(0),
                });
                self.internals += 1;
            }
        }
        self.dedup_map.insert(key, idx);
        idx
    }
}

#[derive(Clone, Debug)]
enum OutPar {
    Empty { empties: u64 },
    Leaf(u16),
    Tree(Subtree),
}

#[derive(Clone, Copy)]
enum BuildResult {
    Empty { count: u64 },
    Leaf(u16),
    Node(u32),
}

/// Main Entry Point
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
        OutPar::Tree(mut st) => {
            svo.nodes = std::mem::take(&mut st.nodes);
            svo.children = std::mem::take(&mut st.children);
            svo.root = st.root;

            prog.nodes += svo.nodes.len() as u64;
            prog.leaves += st.leaves;
            prog.internals += st.internals;
            prog.empties += st.empties;
            prog.child_ptrs += svo.children.len() as u64;
        }
    }

    debug!(
        "SVDAG(par) built in {:.2?}: nodes={} (unique), childs={}, ~{:.2} MB",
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
        return TL_WORKSPACE.with(|cell| {
            let mut ws = cell.borrow_mut();
            ws.reset_svo();
            let mut total_empties = 0;
            let res = build_iterative_16_dag(src, &mut ws, x0, y0, z0, &mut total_empties);

            match res {
                BuildResult::Empty { count } => OutPar::Empty { empties: count },
                BuildResult::Leaf(v) => OutPar::Leaf(v),
                BuildResult::Node(root_idx) => {
                    let mut st = Subtree {
                        nodes: std::mem::take(&mut ws.build_nodes),
                        children: std::mem::take(&mut ws.build_children),
                        root: Some(root_idx),
                        dedup_map: std::mem::take(&mut ws.dedup_cache),
                        leaves: 0,
                        internals: 0,
                        empties: total_empties,
                    };

                    for n in &st.nodes {
                        if n.tag == 1 {
                            st.leaves += 1;
                        } else {
                            st.internals += 1;
                        }
                    }
                    OutPar::Tree(st)
                }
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
    let mut type_count = [0u8; 8];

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
            OutPar::Tree(t) => {
                all_empty = false;
                all_leaf_same = false;
                mask |= 1 << i;
                total_empties += t.empties;
                if let Some(r) = t.root {
                    bump_type(t.nodes[r as usize].value, &mut type_count);
                }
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

    // 2. Setup Parent Subtree
    let mut st = Subtree::default();
    st.nodes.reserve(256);
    st.children.reserve(256);
    st.dedup_map.reserve(256);

    let mut parent_child_indices = Vec::with_capacity(8);

    // 3. Import Children with MEMOIZATION (Fixes 32k^3 explosion)
    for k in kids {
        match k {
            OutPar::Empty { .. } => {}
            OutPar::Leaf(v) => {
                let idx = st.insert_dedup(NodeKey::Leaf(v), None);
                parent_child_indices.push(idx);
            }
            OutPar::Tree(child_tree) => {
                if let Some(child_root) = child_tree.root {
                    // Reset memo map for each child tree
                    let mut memo = FxHashMap::default();
                    let merged_idx =
                        import_subtree_dag(&mut st, &child_tree, child_root, &mut memo);
                    parent_child_indices.push(merged_idx);
                    st.empties += child_tree.empties;
                } else {
                    parent_child_indices.push(0);
                }
            }
        }
    }

    let parent_val = calculate_parent_value(&type_count);
    let key = NodeKey::Internal(mask, parent_child_indices);
    let root_idx = st.insert_dedup(key, Some(parent_val));

    st.root = Some(root_idx);

    st.leaves = 0;
    st.internals = 0;
    for n in &st.nodes {
        if n.tag == 1 {
            st.leaves += 1;
        } else {
            st.internals += 1;
        }
    }

    OutPar::Tree(st)
}

/// Recursively imports nodes with memoization.
fn import_subtree_dag(
    dst: &mut Subtree,
    src: &Subtree,
    node_idx: u32,
    memo: &mut FxHashMap<u32, u32>,
) -> u32 {
    if let Some(&cached) = memo.get(&node_idx) {
        return cached;
    }

    let node = &src.nodes[node_idx as usize];

    let result_idx = if node.tag == 1 {
        dst.insert_dedup(NodeKey::Leaf(node.value), None)
    } else {
        let child_count = node.child_mask.count_ones() as usize;
        let start = node.first_child as usize;
        let mut new_child_indices = Vec::with_capacity(child_count);

        for i in 0..child_count {
            let original_child_idx = src.children[start + i];
            let imported_idx = import_subtree_dag(dst, src, original_child_idx, memo);
            new_child_indices.push(imported_idx);
        }

        dst.insert_dedup(
            NodeKey::Internal(node.child_mask, new_child_indices),
            Some(node.value),
        )
    };

    memo.insert(node_idx, result_idx);
    result_idx
}

fn build_iterative_16_dag<S: VoxelSource + 'static>(
    src: &S,
    ws: &mut SimulationWorkspace,
    x0: u32,
    y0: u32,
    z0: u32,
    total_empties: &mut u64,
) -> BuildResult {
    const SIZE: u32 = 16;
    const COUNT: usize = (SIZE * SIZE * SIZE) as usize;

    ws.ensure_size(SIZE as usize);

    let SimulationWorkspace {
        ref mut current,
        ref mut build_nodes,
        ref mut build_children,
        ref mut dedup_cache,
        ..
    } = ws;

    let buffer = &mut current[0..COUNT];

    if let Some(pw) = (src as &dyn std::any::Any).downcast_ref::<PerlinWorld>() {
        pw.fill_buffer_optimized(x0, y0, z0, buffer);
    } else {
        src.fill_morton_buffer(x0, y0, z0, SIZE, buffer);
    }

    let mut level_indices: Vec<BuildResult> = Vec::with_capacity(512);

    for i in (0..COUNT).step_by(8) {
        let chunk = &buffer[i..i + 8];
        let mut mask: u8 = 0;
        let mut all_same = true;
        let first = chunk[0];
        let mut type_count = [0u8; 8];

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

        let mut children_indices = Vec::with_capacity(8);
        for &val in chunk {
            if val != 0 {
                let idx =
                    insert_dedup_raw(build_nodes, build_children, dedup_cache, NodeKey::Leaf(val));
                children_indices.push(idx);
            } else {
                *total_empties += 1;
            }
        }

        let parent_val = calculate_parent_value(&type_count);
        let parent_idx = insert_dedup_raw(
            build_nodes,
            build_children,
            dedup_cache,
            NodeKey::Internal(mask, children_indices),
        );
        build_nodes[parent_idx as usize].value = parent_val;
        level_indices.push(BuildResult::Node(parent_idx));
    }

    let mut current_level = level_indices;
    while current_level.len() > 1 {
        let next_capacity = current_level.len() / 8;
        let mut next_level = Vec::with_capacity(next_capacity);

        for chunk in current_level.chunks(8) {
            let mut mask: u8 = 0;
            let mut all_leaf_same = true;
            let mut first_leaf_val = None;
            let mut combined_empties = 0;
            let mut type_count = [0u8; 8];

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
                        bump_type(build_nodes[*idx as usize].value, &mut type_count);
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

            let mut children_indices = Vec::with_capacity(8);
            for res in chunk {
                match res {
                    BuildResult::Empty { count } => *total_empties += count,
                    BuildResult::Leaf(v) => {
                        let idx = insert_dedup_raw(
                            build_nodes,
                            build_children,
                            dedup_cache,
                            NodeKey::Leaf(*v),
                        );
                        children_indices.push(idx);
                    }
                    BuildResult::Node(idx) => children_indices.push(*idx),
                }
            }

            let parent_val = calculate_parent_value(&type_count);
            let parent_idx = insert_dedup_raw(
                build_nodes,
                build_children,
                dedup_cache,
                NodeKey::Internal(mask, children_indices),
            );
            build_nodes[parent_idx as usize].value = parent_val;
            next_level.push(BuildResult::Node(parent_idx));
        }
        current_level = next_level;
    }

    current_level[0]
}

#[inline(always)]
fn bump_type(v: u16, type_count: &mut [u8; 8]) {
    let ty = (ca16::ty_raw(v) & 0x7) as usize;
    type_count[ty] = type_count[ty].wrapping_add(1);
}

#[inline(always)]
fn calculate_parent_value(type_count: &[u8; 8]) -> u16 {
    if type_count[3] > 0 {
        return ca16::pack(CellType::Veget, 0, ca16::QTY_MAX);
    }
    let mut best_t: u16 = 0;
    let mut best_c: u8 = 0;
    for t in 0..8 {
        if type_count[t] > best_c {
            best_c = type_count[t];
            best_t = t as u16;
        }
    }
    let parent_cty = match best_t {
        1 => CellType::Stone,
        2 => CellType::Dirt,
        3 => CellType::Veget,
        4 => CellType::Water,
        _ => CellType::Air,
    };
    ca16::pack(parent_cty, 0, ca16::QTY_MAX)
}
