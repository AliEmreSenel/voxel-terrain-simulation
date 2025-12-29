// svo.rs
use crate::ca::ca16::{self, CellType};
use noise::{NoiseFn, Perlin};
use rayon::join;
use rustc_hash::FxHashMap;
use std::cell::RefCell;
use std::hash::{Hash, Hasher};
use std::time::Instant;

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

pub struct SimulationWorkspace {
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

#[inline(always)]
pub fn decode_morton_32(code: u32) -> (u32, u32, u32) {
    (
        compact_bits(code),
        compact_bits(code >> 1),
        compact_bits(code >> 2),
    )
}

#[inline(always)]
fn compact_bits(mut x: u32) -> u32 {
    x &= 0x09249249;
    x = (x ^ (x >> 2)) & 0x030c30c3;
    x = (x ^ (x >> 4)) & 0x0300f00f;
    x = (x ^ (x >> 8)) & 0x030000ff;
    x = (x ^ (x >> 16)) & 0x000003ff;
    x
}

#[inline(always)]
fn spread_bits(v: u32) -> u32 {
    let mut x = v & 0x000003ff;
    x = (x | (x << 16)) & 0x030000ff;
    x = (x | (x << 8)) & 0x0300f00f;
    x = (x | (x << 4)) & 0x030c30c3;
    x = (x | (x << 2)) & 0x09249249;
    x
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

/* ==================================================================================
SECTION 5: WORLD GENERATORS
================================================================================== */

// --- Perlin World ---

pub struct PerlinWorld {
    pub requested_size: u32,
    pub terrain_scale: f64,
    pub height_fraction: f64,
    pub cave_scale: f64,
    pub cave_threshold: f64,
    pub height_octaves: u32,
    pub height_persistence: f64,
    pub height_lacunarity: f64,
    pub cave_octaves: u32,
    pub cave_persistence: f64,
    pub cave_lacunarity: f64,
    h2d: Perlin,
    c3d: Perlin,
}

impl PerlinWorld {
    pub fn new(
        requested_size: u32,
        seed: u32,
        terrain_scale: f64,
        height_fraction: f64,
        cave_scale: f64,
        cave_threshold: f64,
    ) -> Self {
        Self {
            requested_size,
            terrain_scale,
            height_fraction,
            cave_scale,
            cave_threshold,
            height_octaves: 5,
            height_persistence: 0.5,
            height_lacunarity: 2.0,
            cave_octaves: 4,
            cave_persistence: 0.5,
            cave_lacunarity: 2.0,
            h2d: Perlin::new(seed),
            c3d: Perlin::new(seed.wrapping_mul(1664525).wrapping_add(1013904223)),
        }
    }

    #[inline]
    fn in_bounds(&self, x: u32, y: u32, z: u32) -> bool {
        x < self.requested_size && y < self.requested_size && z < self.requested_size
    }

    #[inline]
    fn height_at(&self, x: f64, z: f64) -> f64 {
        let s = self.requested_size as f64;
        let h_max = (self.height_fraction.clamp(0.0, 1.0) * s).max(1.0);
        let n = fbm2d(
            &self.h2d,
            x,
            z,
            self.terrain_scale / s,
            self.height_octaves,
            self.height_lacunarity,
            self.height_persistence,
        );
        ((n * 0.5 + 0.75) * h_max).clamp(0.0, s - 1.0)
    }

    // Optimization: Use stack array for heights instead of Vec allocation
    pub fn fill_buffer_optimized(&self, x0: u32, y0: u32, z0: u32, buffer: &mut [u16]) {
        let s = self.requested_size as f64;
        let terrain_scale = self.terrain_scale / s;
        let water_level = s * 0.2;

        // Use a fixed-size array on stack since size is always 16 here
        let mut heights = [0.0f64; 256];

        // 1. Precompute Heights (SIMD-friendly loop)
        for lz in 0..16 {
            let z_base = lz * 16;
            for lx in 0..16 {
                let gx = (x0 + lx) as f64;
                let gz = (z0 + lz) as f64;
                let h_max = (self.height_fraction.clamp(0.0, 1.0) * s).max(1.0);
                let n = fbm2d(
                    &self.h2d,
                    gx,
                    gz,
                    terrain_scale,
                    self.height_octaves,
                    self.height_lacunarity,
                    self.height_persistence,
                );
                heights[(z_base + lx) as usize] = ((n * 0.5 + 0.75) * h_max).clamp(0.0, s - 1.0);
            }
        }

        // 2. Fill Buffer
        for lz in 0..16 {
            let z_idx_part = spread_bits(lz) << 2;
            for lx in 0..16 {
                let x_idx_part = spread_bits(lx);
                let h = heights[(lz * 16 + lx) as usize];
                let col_idx_base = z_idx_part | x_idx_part;

                for ly in 0..16 {
                    let gy = (y0 + ly) as f64;
                    // Optimization: Check quick reject before calculating Morton index
                    if gy > h + 10.0 && gy > water_level && self.cave_scale <= 0.0 {
                        // Default is 0, so if buffer was zeroed we can skip write,
                        // but careful if buffer is reused dirty.
                        // Assuming ws.ensure_size zeros it or we write 0:
                        let idx = col_idx_base | (spread_bits(ly) << 1);
                        buffer[idx as usize] = 0;
                        continue;
                    }

                    let idx = col_idx_base | (spread_bits(ly) << 1);
                    let mut solid = gy <= h;

                    if solid && self.cave_scale > 0.0 {
                        let n3 = fbm3d(
                            &self.c3d,
                            (x0 + lx) as f64,
                            gy,
                            (z0 + lz) as f64,
                            self.cave_scale / s,
                            self.cave_octaves,
                            2.0,
                            0.5,
                        );
                        if n3 > self.cave_threshold {
                            solid = false;
                        }
                    }

                    if solid {
                        let age = self.get_age((x0 + lx) as f64, gy, (z0 + lz) as f64);
                        if h <= gy + 1.0 {
                            buffer[idx as usize] = ca16::pack(CellType::Veget, 0, age);
                        } else if gy >= h - 4.0 {
                            buffer[idx as usize] = ca16::pack(CellType::Dirt, 0, age);
                        } else {
                            buffer[idx as usize] = ca16::pack(CellType::Stone, 0, age);
                        }
                    } else {
                        buffer[idx as usize] = if gy <= water_level {
                            ca16::pack(CellType::Water, 0, 255)
                        } else {
                            0
                        };
                    }
                }
            }
        }
    }

    /// Calculates a random afe (0-500) based on 3D position using Perlin noise.
    #[inline]
    fn get_age(&self, x: f64, y: f64, z: f64) -> u16 {
        let freq = 0.8; // Frequency
        // Offset coordinates to sample different noise than the caves
        let nx = x * freq + 5200.0;
        let ny = y * freq + 1900.0;
        let nz = z * freq + 3100.0;

        let n = self.c3d.get([nx, ny, nz]); // -1.0 to 1.0
        let norm = (n + 1.0) * 0.5;         // 0.0 to 1.0

        (norm * 200.0).clamp(0.0, 100.0) as u16
    }
}

impl VoxelSource for PerlinWorld {
    fn voxel(&self, x: u32, y: u32, z: u32) -> Option<u16> {
        if !self.in_bounds(x, y, z) {
            return None;
        }
        let yf = y as f64;
        let s = self.requested_size as f64;

        // Quick rejection for sky
        if yf > s * self.height_fraction.max(0.0) + (s * 0.1) {
            return None;
        }

        let h = self.height_at(x as f64, z as f64);
        let mut solid = yf <= h;

        if solid && self.cave_scale > 0.0 {
            let n3 = fbm3d(
                &self.c3d,
                x as f64,
                yf,
                z as f64,
                self.cave_scale / s,
                self.cave_octaves,
                self.cave_lacunarity,
                self.cave_persistence,
            );
            if n3 > self.cave_threshold {
                solid = false;
            }
        }

        if solid {
            let age = self.get_age(x as f64, yf, z as f64);
            if h <= yf + 1.0 {
                Some(ca16::pack(CellType::Veget, 0, age))
            } else if yf >= h - 4.0 {
                Some(ca16::pack(CellType::Dirt, 0, age))
            } else {
                Some(ca16::pack(CellType::Stone, 0, age))
            }
        } else {
            if yf <= s * 0.2 {
                Some(ca16::pack(CellType::Water, 0, ca16::QTY_MAX))
            } else {
                None
            }
        }
    }

    /// CRITICAL OPTIMIZATION RESTORED:
    /// Sampling hint to reject large solid blocks or large air blocks without deep recursion.
    fn uniform_hint(
        &self,
        x0: u32,
        y0: u32,
        z0: u32,
        size: u32,
    ) -> Option<Result<Option<u16>, ()>> {
        let allow_solid = self.cave_scale == 0.0;

        // 1. Bounds Check
        if x0 >= self.requested_size || z0 >= self.requested_size {
            return Some(Ok(None));
        }

        let x1 = (x0 + size - 1).min(self.requested_size - 1);
        let z1 = (z0 + size - 1).min(self.requested_size - 1);
        let y_bottom = y0 as f64;
        let y_top = (y0 + size - 1) as f64;

        let s = self.requested_size as f64;
        let max_possible_h = s * self.height_fraction.max(0.0) + (s * 0.1);

        // 2. Fast Sky Rejection
        if y_bottom > max_possible_h {
            return Some(Ok(None));
        }

        // 3. Sampling Grid
        // We only sample a coarse grid of heights to estimate the min/max height in this chunk.
        // For chunks <= 32, we don't hint because the overhead of hinting rivals just building it.
        if size < 32 {
            return None;
        }

        let grid_steps = if size >= 256 { 5 } else { 3 }; // 5x5 or 3x3 samples
        let gx = (grid_steps - 1) as f64;
        let step_x = (x1.saturating_sub(x0).max(1)) as f64 / gx;
        let step_z = (z1.saturating_sub(z0).max(1)) as f64 / gx;

        let mut min_h = f64::INFINITY;
        let mut max_h = f64::NEG_INFINITY;

        for iz in 0..grid_steps {
            for ix in 0..grid_steps {
                let h = self.height_at(
                    (x0 as f64) + (ix as f64) * step_x,
                    (z0 as f64) + (iz as f64) * step_z,
                );
                if h < min_h {
                    min_h = h;
                }
                if h > max_h {
                    max_h = h;
                }
            }
        }

        // Pad the height bounds slightly to account for Perlin frequency variance between sample points
        // (The '10.0' is a heuristic safety margin)
        if y_bottom > max_h + 10.0 {
            // Entirely above highest terrain point -> Empty Air (or water)
            if y_bottom > s * 0.2 {
                return Some(Ok(None));
            }
        }

        // Entirely below lowest terrain point -> Solid Stone
        // (Only safe if no caves are generated, OR if we accept caves might be missed in "Solid" hints.
        // If caves are enabled, we technically can't promise Uniform Solid, only Uniform-ish.
        // But usually, we only return Solid hint if caves are disabled or we are VERY deep).
        if allow_solid {
            if y_top < min_h - 10.0 {
                return Some(Ok(Some(ca16::pack(CellType::Stone, 0, ca16::QTY_MAX))));
            }
        }

        // Mixed content
        Some(Err(()))
    }
}

// Private Noise helpers
#[inline]
fn fbm2d(
    n: &Perlin,
    x: f64,
    z: f64,
    base_freq: f64,
    octaves: u32,
    lacunarity: f64,
    gain: f64,
) -> f64 {
    let mut freq = base_freq.max(f64::EPSILON);
    let mut amp = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    for _ in 0..octaves {
        sum += amp * n.get([x * freq, z * freq]);
        norm += amp;
        freq *= lacunarity;
        amp *= gain;
    }
    if norm > 0.0 {
        sum / norm
    } else {
        0.0
    }
}

#[inline]
fn fbm3d(
    n: &Perlin,
    x: f64,
    y: f64,
    z: f64,
    base_freq: f64,
    octaves: u32,
    lacunarity: f64,
    gain: f64,
) -> f64 {
    let mut freq = base_freq.max(f64::EPSILON);
    let mut amp = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    for _ in 0..octaves {
        sum += amp * n.get([x * freq, y * freq, z * freq]);
        norm += amp;
        freq *= lacunarity;
        amp *= gain;
    }
    if norm > 0.0 {
        sum / norm
    } else {
        0.0
    }
}

// --- Debug World ---

#[derive(Clone, Copy, Debug)]
struct Blob {
    cx: i32,
    cy: i32,
    cz: i32,
    r: f64,
    // Optimization: Radius squared limits
    max_r_sq: i32, // If dist_sq > this, definitely outside
    min_r_sq: i32, // If dist_sq < this, definitely inside (skip noise)
    max_r_int: i32, // Integer radius for fast AABB checks
    // Random offset into the noise field so every blob looks unique
    noise_offset: [f64; 3], 
    payload: u16,
}

struct SpatialGrid {
    cell_shift: u32,
    grid_dim: u32,
    cell_offsets: Vec<u32>,
    cell_counts: Vec<u32>,
    cell_indices: Vec<u32>,
}

pub struct DebugWorld {
    pub requested_size: u32,
    pub stone_thickness: u32,
    blobs: Vec<Blob>,
    grid: SpatialGrid,
    // Persistent noise instance for shape distortion
    shape_noise: Perlin, 
}

// --- DebugWorld Implementation ---

impl DebugWorld {
    pub fn new(
        requested_size: u32,
        seed: u32,
        stone_thickness: u32,
        blob_count: u32,
        min_radius: u32,
        max_radius: u32,
    ) -> Self {
        // 1. Setup RNGs
        // rng_placement: Used as a PRNG to pick random coordinates/sizes
        let rng_placement = Perlin::new(seed);
        // shape_noise: Used at runtime to distort the blobs
        let shape_noise = Perlin::new(seed.wrapping_add(12345)); 
        
        let mats = [CellType::Dirt, CellType::Veget, CellType::Water, CellType::Stone];
        let n = requested_size as i32;

        // Constants for blob shape
        let distortion_factor = 0.4; // Max distortion (+/- 40%)
        let min_factor = 1.0 - distortion_factor;
        let max_factor = 1.0 + distortion_factor;

        // Helper to map noise [-1, 1] to integer range [min, max]
        let get_random = |idx: usize, offset: f64, min: i32, max: i32| -> i32 {
            let x = (idx as f64) * 17.37 + offset; 
            let y = (idx as f64) * 0.123;
            // Perlin returns roughly -1.0 to 1.0
            let val = rng_placement.get([x, y]);
            // Normalize to 0.0 - 1.0
            let norm = (val + 1.0) * 0.5;
            let range = (max - min) as f64;
            let result = (min as f64) + (norm * range);
            result.round().clamp(min as f64, max as f64) as i32
        };

        // 2. Generate Blobs
        let mut blobs = Vec::with_capacity(blob_count as usize);

        // We define a weighted list where Water appears only once, 
        // but other elements appear multiple times.
        // Total items: 8. Water chance: 1/8 (12.5%).
        // Previous chance was 1/4 (25%). This effectively halves the water blobs.
        let weighted_mats = [
            CellType::Dirt, CellType::Dirt,  // 2 slots Dirt
            CellType::Veget, CellType::Veget,// 2 slots Veget
            CellType::Stone, CellType::Stone, CellType::Stone, // 3 slots Stone (makes mountains slightly more common)
            CellType::Water                  // 1 slot Water
        ];

        if n > 0 {
            for i in 0..(blob_count as usize) {
                let r = get_random(i, 0.0, min_radius as i32, max_radius as i32) as f64;
                let cx = get_random(i, 100.0, 0, n - 1);
                let cy = get_random(i, 200.0, 0, n - 1);
                let cz = get_random(i, 300.0, 0, n - 1);
                
                // Random noise offset
                let nx = get_random(i, 500.0, -10000, 10000) as f64;
                let ny = get_random(i, 600.0, -10000, 10000) as f64;
                let nz = get_random(i, 700.0, -10000, 10000) as f64;

                let mat_idx = get_random(i, 400.0, 0, (weighted_mats.len() - 1) as i32);
                let ty = weighted_mats[mat_idx as usize];

                // Pre-calculate radii for optimization
                let max_r = (r * max_factor).ceil();
                let min_r = (r * min_factor).floor();

                blobs.push(Blob {
                    cx,
                    cy,
                    cz,
                    r,
                    max_r_sq: (max_r * max_r) as i32,
                    min_r_sq: (min_r * min_r) as i32,
                    max_r_int: max_r as i32 + 1, // +1 for safety margin
                    noise_offset: [nx, ny, nz],
                    payload: ca16::pack(ty, 0, ca16::QTY_MAX),
                });
            }
        }

        // 3. Build Spatial Grid
        // Determine grid cell size based on largest possible blob
        // We look at the largest radius requested * distortion
        let largest_possible = (max_radius as f64 * max_factor * 2.0).ceil() as u32;
        let cell_size = (largest_possible.next_power_of_two().max(32)).min(128);
        
        let cell_shift = cell_size.trailing_zeros();
        let grid_dim = (requested_size + cell_size - 1) / cell_size;
        let cell_count = (grid_dim * grid_dim * grid_dim) as usize;

        let mut counts = vec![0u32; cell_count];

        // Pass 1: Count
        for blob in &blobs {
            iter_blob_cells(blob, cell_size, grid_dim, |idx| {
                if idx < cell_count {
                    counts[idx] += 1;
                }
            });
        }

        // Calculate Offsets
        let mut offsets = vec![0u32; cell_count];
        let mut total_indices = 0;
        for i in 0..cell_count {
            offsets[i] = total_indices;
            total_indices += counts[i];
        }

        // Pass 2: Fill Indices
        let mut indices = vec![0u32; total_indices as usize];
        let mut current_fill = offsets.clone(); // running pointers

        for (b_idx, blob) in blobs.iter().enumerate() {
            iter_blob_cells(blob, cell_size, grid_dim, |idx| {
                if idx < cell_count {
                    let write_pos = current_fill[idx] as usize;
                    indices[write_pos] = b_idx as u32;
                    current_fill[idx] += 1;
                }
            });
        }

        Self {
            requested_size,
            stone_thickness: stone_thickness.max(1),
            blobs,
            grid: SpatialGrid {
                cell_shift,
                grid_dim,
                cell_offsets: offsets,
                cell_counts: counts,
                cell_indices: indices,
            },
            shape_noise,
        }
    }

    #[inline(always)]
    fn get_cell_index(&self, x: u32, y: u32, z: u32) -> Option<usize> {
        if x >= self.requested_size || y >= self.requested_size || z >= self.requested_size {
            return None;
        }
        let gx = x >> self.grid.cell_shift;
        let gy = y >> self.grid.cell_shift;
        let gz = z >> self.grid.cell_shift;
        let dim = self.grid.grid_dim;
        Some((gz * dim * dim + gy * dim + gx) as usize)
    }
}

// --- VoxelSource Trait Implementation ---

impl VoxelSource for DebugWorld {
    #[inline]
    fn voxel(&self, x: u32, y: u32, z: u32) -> Option<u16> {
        if y < self.stone_thickness {
            if x < self.requested_size && z < self.requested_size {
                return Some(ca16::pack(CellType::Stone, 0, ca16::QTY_MAX));
            }
            return None;
        }

        // Fast spatial lookup
        if let Some(cell_idx) = self.get_cell_index(x, y, z) {
            let start = self.grid.cell_offsets[cell_idx] as usize;
            let count = self.grid.cell_counts[cell_idx] as usize;

            if count == 0 {
                return None;
            }

            let (xi, yi, zi) = (x as i32, y as i32, z as i32);
            let end = start + count;

            // Constants for noise calculation
            let noise_scale = 0.08; 
            let noise_amp = 0.4; 

            // Iterate ONLY blobs in this grid cell
            for &b_idx in &self.grid.cell_indices[start..end] {
                let b = &self.blobs[b_idx as usize];

                // OPTIMIZATION 1: Integer AABB Check
                // Checks if we are roughly near the blob before doing distance math
                if xi < b.cx - b.max_r_int || xi > b.cx + b.max_r_int ||
                   yi < b.cy - b.max_r_int || yi > b.cy + b.max_r_int ||
                   zi < b.cz - b.max_r_int || zi > b.cz + b.max_r_int {
                    continue;
                }

                let dx = xi - b.cx;
                let dy = yi - b.cy;
                let dz = zi - b.cz;
                let dist_sq = dx*dx + dy*dy + dz*dz;

                // OPTIMIZATION 2: Outer Rejection
                // If we are outside the maximum possible distorted radius, skip
                if dist_sq > b.max_r_sq {
                    continue;
                }

                // OPTIMIZATION 3: Inner Core Acceptance
                // If we are deep inside the blob (radius * 0.6), we are definitely solid.
                // This skips the expensive sqrt and noise call for 90% of the blob's volume.
                if dist_sq <= b.min_r_sq {
                    return Some(b.payload);
                }

                // --- Expensive "Crust" Check ---
                // We are in the boundary layer where noise determines the surface.
                let dist = (dist_sq as f64).sqrt();

                // Sample noise relative to blob offset
                let nx = (xi as f64 + b.noise_offset[0]) * noise_scale;
                let ny = (yi as f64 + b.noise_offset[1]) * noise_scale;
                let nz = (zi as f64 + b.noise_offset[2]) * noise_scale;

                let noise_val = self.shape_noise.get([nx, ny, nz]); // -1.0 to 1.0
                
                let effective_radius = b.r + (b.r * noise_amp * noise_val);

                if dist <= effective_radius {
                    return Some(b.payload);
                }
            }
        }
        None
    }

    /// Optimized hint using the spatial grid to reject empty chunks quickly
    fn uniform_hint(
        &self,
        x0: u32,
        y0: u32,
        z0: u32,
        size: u32,
    ) -> Option<Result<Option<u16>, ()>> {
        // 1. Check Stone Floor
        if y0 + size <= self.stone_thickness {
            return Some(Ok(Some(ca16::pack(CellType::Stone, 0, ca16::QTY_MAX))));
        }

        let floor_intersect = y0 < self.stone_thickness;

        // 2. Check Empty Sky via Grid
        let shift = self.grid.cell_shift;
        let dim = self.grid.grid_dim;

        let min_gx = x0 >> shift;
        let max_gx = (x0 + size - 1) >> shift;
        let min_gy = y0 >> shift;
        let max_gy = (y0 + size - 1) >> shift;
        let min_gz = z0 >> shift;
        let max_gz = (z0 + size - 1) >> shift;

        // If out of bounds, it's empty
        if min_gx >= dim || min_gy >= dim || min_gz >= dim {
            return Some(Ok(None));
        }

        let mut has_blobs = false;

        'outer: for gz in min_gz..=max_gz.min(dim - 1) {
            let z_off = gz * dim * dim;
            for gy in min_gy..=max_gy.min(dim - 1) {
                let y_off = gy * dim;
                for gx in min_gx..=max_gx.min(dim - 1) {
                    let idx = (z_off + y_off + gx) as usize;
                    if self.grid.cell_counts[idx] > 0 {
                        has_blobs = true;
                        break 'outer;
                    }
                }
            }
        }

        if !has_blobs && !floor_intersect {
            // Completely empty air
            return Some(Ok(None));
        }

        None
    }
}

// --- Helpers ---

#[inline]
fn iter_blob_cells<F>(b: &Blob, cell_size: u32, grid_dim: u32, mut func: F)
where
    F: FnMut(usize),
{
    // AABB Bounds using the integer max radius
    let r = b.max_r_int;
    
    let min_x = (b.cx - r).max(0) as u32 / cell_size;
    let max_x = (b.cx + r).max(0) as u32 / cell_size;
    let min_y = (b.cy - r).max(0) as u32 / cell_size;
    let max_y = (b.cy + r).max(0) as u32 / cell_size;
    let min_z = (b.cz - r).max(0) as u32 / cell_size;
    let max_z = (b.cz + r).max(0) as u32 / cell_size;

    let dim = grid_dim;

    for z in min_z..=max_z.min(dim - 1) {
        let z_offset = z * dim * dim;
        for y in min_y..=max_y.min(dim - 1) {
            let y_offset = y * dim;
            for x in min_x..=max_x.min(dim - 1) {
                func((z_offset + y_offset + x) as usize);
            }
        }
    }
}