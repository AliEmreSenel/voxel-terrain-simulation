// svo.rs
use crate::ca::ca16::{self, CellType};
use crate::utils::decode_morton_32;
use crate::world_gen::perlin::PerlinWorld;
use rayon::join;
use rustc_hash::FxHashMap;
use std::cell::RefCell;
use std::hash::{Hash, Hasher};
use std::time::Instant;
use std::collections::{HashMap, HashSet};

/* ==================================================================================
SECTION 1: CORE DATA STRUCTURES (CPU & GPU)
================================================================================== */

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
        eprint!(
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

#[derive(Default)]
pub struct EventScheduler {
    /// Maps [Tick -> Set of Addresses to Update]
    timeline: HashMap<u64, HashSet<usize>>,
    
    /// Maps [Address -> Tick]. Used to verify if a block is already scheduled
    /// and to efficiently "debounce" (remove pending) updates.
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
        self.current_tick += 1;
        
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

// --- Bit Manipulation Utils ---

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

    eprintln!(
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
