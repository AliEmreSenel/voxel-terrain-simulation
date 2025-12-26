use crate::ca::ca16::{self, CellType};
use noise::{NoiseFn, Perlin};
use std::time::Instant;

/* ==================== CPU SVO ==================== */

/// Compact SVO node stored in a single arena (CPU side).
///  - tag: 1 = Leaf(value), 2 = Internal(child_mask, first_child)
///  - child_mask: bitmask of present children (octant order 0..7)
///  - first_child: index into `children` where present children start (in octant order)
///  - value: up to 8 bytes of payload for leaves (GPU uses low 32 bits for color/material)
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

/// Optional build progress
pub struct BuildProgress {
    pub on: bool,
    start: Instant,
    last_flush: Instant,
    flush_ms: u64,
    pub nodes: u64,
    pub leaves: u64,
    pub internals: u64,
    pub empties: u64,
    pub child_ptrs: u64,
}
impl BuildProgress {
    pub fn new(on: bool, flush_ms: u64) -> Self {
        let now = Instant::now();
        Self {
            on,
            start: now,
            last_flush: now,
            flush_ms,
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
        self.maybe();
    }
    #[inline]
    pub fn add_empty(&mut self) {
        self.empties += 1;
        self.maybe();
    }
    fn maybe(&mut self) {
        if !self.on {
            return;
        }
        let now = Instant::now();
        if (now - self.last_flush).as_millis() as u64 >= self.flush_ms {
            self.last_flush = now;
            let bytes = self.nodes as usize * std::mem::size_of::<Node>()
                + self.child_ptrs as usize * std::mem::size_of::<u32>();
            eprintln!(
                "[build] nodes {:>9} (leaf {:>9}, internal {:>9}) | child_ptrs {:>9} | ~{:.2} MB | {:.1?}",
                self.nodes, self.leaves, self.internals, self.child_ptrs,
                bytes as f64 / (1024.0*1024.0), now - self.start
            );
        }
    }
    pub fn finish(&self) {
        if !self.on {
            return;
        }
        let bytes = self.nodes as usize * std::mem::size_of::<Node>()
            + self.child_ptrs as usize * std::mem::size_of::<u32>();
        eprintln!(
            "[build] DONE nodes={} (leaf={}, internal={}), child_ptrs={}, ~{:.2} MB, elapsed {:.2?}",
            self.nodes, self.leaves, self.internals, self.child_ptrs,
            bytes as f64 / (1024.0*1024.0), self.start.elapsed()
        );
    }
}

/* ==================== Voxel source ==================== */

/// VoxelSource lets you plug in any generator.
pub trait VoxelSource {
    /// None = empty, Some(u64) = solid payload (<=8B)
    fn voxel(&self, x: u32, y: u32, z: u32) -> Option<u16>;

    /// Optional uniformity oracle for a block:
    /// - Ok(None)       => provably all empty
    /// - Ok(Some(v))    => provably uniform with value v
    /// - Err(())        => provably mixed (force subdivide)
    /// - None           => unknown; builder may sample
    fn uniform_hint(
        &self,
        _x0: u32,
        _y0: u32,
        _z0: u32,
        _size: u32,
    ) -> Option<Result<Option<u16>, ()>> {
        None
    }
}

/// Perlin heightmap + optional caves.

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
    } // back to ~[-1,1]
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
}
impl VoxelSource for PerlinWorld {
    #[inline]
    fn voxel(&self, x: u32, y: u32, z: u32) -> Option<u16> {
        if !self.in_bounds(x, y, z) {
            return None;
        }
        let xf = x as f64;
        let yf = y as f64;
        let zf = z as f64;

        let h = self.height_at(xf, zf);
        let mut solid = yf <= h;

        if solid && self.cave_scale > 0.0 {
            let n3 = fbm3d(
                &self.c3d,
                xf,
                yf,
                zf,
                self.cave_scale / self.requested_size as f64,
                self.cave_octaves,
                self.cave_lacunarity,
                self.cave_persistence,
            );
            if n3 > self.cave_threshold {
                solid = false;
            }
        }

        if solid {
            // grass / dirt / stone
            // subtype is yours to define; using 0 for now.
            let qty = ca16::QTY_MAX; // or any meaningful density you want
            if h <= yf + 1.0 {
                Some(ca16::pack(CellType::Grass, 0, qty))
            } else if yf >= h - 4.0 {
                Some(ca16::pack(CellType::Dirt, 0, qty))
            } else {
                Some(ca16::pack(CellType::Stone, 0, qty))
            }
        } else {
            // global water plane
            let water_level = self.requested_size as f64 * 0.2;
            if yf <= water_level {
                Some(ca16::pack(CellType::Water, 0, ca16::QTY_MAX))
            } else {
                None // air => empty
            }
        }
    }

    /// Height-only oracle (safe solid+empty when caves OFF; empty-only when caves ON).
    /// Region [x0..x0+size)×[y0..y0+size)×[z0..z0+size):
    ///  - if y_top   <= min_h(x,z) => definitely SOLID
    ///  - if y_bottom > max_h(x,z) => definitely EMPTY
    fn uniform_hint(
        &self,
        x0: u32,
        y0: u32,
        z0: u32,
        size: u32,
    ) -> Option<Result<Option<u16>, ()>> {
        // If caves are enabled, only EMPTY can be safely proven (solid can be carved).
        let allow_solid = self.cave_scale == 0.0;

        // Out-of-bounds XZ is empty.
        if x0 >= self.requested_size || z0 >= self.requested_size {
            return Some(Ok(None));
        }

        let x1 = (x0 + size - 1).min(self.requested_size - 1);
        let z1 = (z0 + size - 1).min(self.requested_size - 1);

        let y_bottom = y0 as f64;
        let y_top = (y0 + size - 1) as f64;

        // Sample grid to bound heights (conservative).
        let grid = if size >= 256 {
            8
        } else if size >= 64 {
            5
        } else {
            4
        };
        let gx = (grid - 1) as f64;
        let step_x = (x1.saturating_sub(x0).max(1)) as f64 / gx;
        let step_z = (z1.saturating_sub(z0).max(1)) as f64 / gx;

        let mut min_h = f64::INFINITY;
        let mut max_h = f64::NEG_INFINITY;
        for iz in 0..grid {
            let z = (z0 as f64) + (iz as f64) * step_z;
            for ix in 0..grid {
                let x = (x0 as f64) + (ix as f64) * step_x;
                let h = self.height_at(x, z);
                if h < min_h {
                    min_h = h;
                }
                if h > max_h {
                    max_h = h;
                }
            }
        }
        if y_bottom > self.requested_size as f64 * 0.2 && y_bottom > max_h {
            return Some(Ok(None)); // definitely above terrain: empty
        }
        if allow_solid && min_h > size as f64 * 0.5 && y_top <= min_h - 4.0 {
            return Some(Ok(Some(ca16::pack(CellType::Stone, 0, ca16::QTY_MAX))));
        }
        Some(Err(())) // mixed
    }
}

/* ==================== Deferred-commit builder ==================== */

// ========= parallel builder (add below your existing code) =========
use rayon::join;

// tune: below this cube size we switch to serial to avoid overhead
const PAR_CUTOFF: u32 = 32;

#[derive(Default, Clone, Debug)]
struct Subtree {
    nodes: Vec<Node>,
    children: Vec<u32>,
    root: Option<u32>,
    // stats for (coarse) progress aggregation
    leaves: u64,
    internals: u64,
    empties: u64,
}

#[derive(Clone, Debug)]
enum OutPar {
    Empty { empties: u64 },
    Leaf(u16),
    Tree(Subtree),
}

// Lightweight return type for recursion (fits in CPU registers)
#[derive(Clone, Copy)]
enum BuildResult {
    Empty { count: u64 },
    Leaf(u16),
    Node(u32), // Index into workspace.build_nodes
}

fn build_rec_flat<S: VoxelSource + Sync>(
    src: &S,
    ws: &mut SimulationWorkspace,
    x0: u32,
    y0: u32,
    z0: u32,
    size: u32,
    total_empties: &mut u64,
) -> BuildResult {
    // 1. Uniformity Hints (Fast Path)
    if let Some(h) = src.uniform_hint(x0, y0, z0, size) {
        match h {
            Ok(None) => {
                return BuildResult::Empty {
                    count: (size as u64).pow(3),
                }
            }
            Ok(Some(v)) => return BuildResult::Leaf(v),
            Err(()) => {}
        }
    }

    // 2. Base Case
    if size == 1 {
        return match src.voxel(x0, y0, z0) {
            Some(v) => BuildResult::Leaf(v),
            None => BuildResult::Empty { count: 1 },
        };
    }

    let h = size >> 1;

    // 3. Recurse
    // We collect results into a stack array (very fast)
    let mut kids = [BuildResult::Empty { count: 0 }; 8];

    for oct in 0..8 {
        let dx = ((oct & 1) as u32) * h;
        let dy = (((oct >> 1) & 1) as u32) * h;
        let dz = (((oct >> 2) & 1) as u32) * h;
        kids[oct] = build_rec_flat(src, ws, x0 + dx, y0 + dy, z0 + dz, h, total_empties);
    }

    // 4. Merge Logic
    let mut mask: u8 = 0;
    let mut all_empty = true;
    let mut all_leaf_same = true;
    let mut first_leaf: Option<u16> = None;
    let mut local_empties: u64 = 0;
    let mut type_count: [u8; 8] = [0; 8];

    for (i, res) in kids.iter().enumerate() {
        match res {
            BuildResult::Empty { count } => {
                local_empties += count;
            }
            BuildResult::Leaf(v) => {
                all_empty = false;
                mask |= 1 << i;
                bump_type(*v, &mut type_count);
                match first_leaf {
                    None => first_leaf = Some(*v),
                    Some(fv) if fv != *v => all_leaf_same = false,
                    _ => {}
                }
            }
            BuildResult::Node(idx) => {
                all_empty = false;
                all_leaf_same = false;
                mask |= 1 << i;
                // Peek at the node we just wrote to the workspace
                let val = ws.build_nodes[*idx as usize].value;
                bump_type(val, &mut type_count);
            }
        }
    }

    // Compression Checks
    if all_empty {
        return BuildResult::Empty {
            count: local_empties,
        };
    }
    if mask == 0xFF && all_leaf_same {
        return BuildResult::Leaf(first_leaf.unwrap());
    }

    // 5. Construct Parent Node (Write directly to Workspace)
    let first_child_ptr = ws.build_children.len() as u32;

    for res in kids.iter() {
        match res {
            BuildResult::Empty { count } => *total_empties += count,
            BuildResult::Leaf(v) => {
                // Promote Leaf -> Node
                let idx = ws.build_nodes.len() as u32;
                ws.build_nodes.push(Node {
                    tag: 1,
                    child_mask: 0,
                    first_child: 0,
                    value: *v,
                });
                ws.build_children.push(idx);
            }
            BuildResult::Node(idx) => {
                // Just link existing node
                ws.build_children.push(*idx);
            }
        }
    }

    let parent_val = calculate_parent_value(&type_count);
    let parent_idx = ws.build_nodes.len() as u32;

    ws.build_nodes.push(Node {
        tag: 2,
        child_mask: mask,
        first_child: first_child_ptr,
        value: parent_val,
    });

    BuildResult::Node(parent_idx)
}

// --- Helpers (Same as before) ---
#[inline(always)]
fn bump_type(v: u16, type_count: &mut [u8; 8]) {
    let ty = (ca16::ty_raw(v) & 0x7) as usize;
    type_count[ty] = type_count[ty].wrapping_add(1);
}

#[inline(always)]
fn calculate_parent_value(type_count: &[u8; 8]) -> u16 {
    let grass_ty: usize = 3;
    //    if type_count[grass_ty] > 0 { return grass_ty as u16; }
    if type_count[grass_ty] > 0 {
        return ca16::pack(ca16::CellType::Grass, 0, ca16::QTY_MAX);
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
        1 => ca16::CellType::Stone,
        2 => ca16::CellType::Dirt,
        3 => ca16::CellType::Grass,
        4 => ca16::CellType::Water,
        _ => ca16::CellType::Air,
    };
    ca16::pack(parent_cty, 0, ca16::QTY_MAX)
}

fn build_rec_parallel<S: VoxelSource + Sync>(
    src: &S,
    x0: u32,
    y0: u32,
    z0: u32,
    size: u32,
) -> OutPar {
    // 1. Uniformity Hint (Oracle Check) - Early Exit
    // We check this even in parallel mode to skip massive empty chunks immediately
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

    // 2. Switch to Optimized Serial Builder
    // If the chunk is small enough, we stop spawning threads and use the fast vector-builder.
    if size <= PAR_CUTOFF {
        // Create a thread-local workspace for this chunk.
        // This replaces thousands of tiny Vec allocations with 1 medium allocation.
        let mut local_ws = SimulationWorkspace::new();

        // Use the optimized flat builder we defined previously
        let mut total_empties = 0;
        let res = build_rec_flat(src, &mut local_ws, x0, y0, z0, size, &mut total_empties);

        // Convert the efficient 'BuildResult' back to the heavy 'OutPar' format
        return match res {
            BuildResult::Empty { count } => OutPar::Empty { empties: count },
            BuildResult::Leaf(v) => OutPar::Leaf(v),
            BuildResult::Node(root_idx) => {
                // Move the vectors out of the workspace into the Tree struct
                // This is a move, not a copy (cheap)
                OutPar::Tree(Subtree {
                    nodes: local_ws.build_nodes,
                    children: local_ws.build_children,
                    root: Some(root_idx),
                    // You can calculate these exact stats if strictly needed
                    leaves: 0,
                    internals: 0,
                    empties: total_empties,
                })
            }
        };
    }

    // 3. Base Case (Size 1)
    if size == 1 {
        return match src.voxel(x0, y0, z0) {
            Some(v) => OutPar::Leaf(v),
            None => OutPar::Empty { empties: 1 },
        };
    }

    // 4. Parallel Recursive Step (Rayon)
    let h = size / 2;

    let (a, b) = join(
        || {
            let (a0, a1) = join(
                || build_rec_parallel(src, x0, y0, z0, h),
                || build_rec_parallel(src, x0 + h, y0, z0, h),
            );
            let (a2, a3) = join(
                || build_rec_parallel(src, x0, y0 + h, z0, h),
                || build_rec_parallel(src, x0 + h, y0 + h, z0, h),
            );
            [a0, a1, a2, a3]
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

    let kids: [OutPar; 8] = [
        a[0].clone(),
        a[1].clone(),
        a[2].clone(),
        a[3].clone(),
        b[0].clone(),
        b[1].clone(),
        b[2].clone(),
        b[3].clone(),
    ];

    // Merge the 8 parallel branches
    // Note: Since this only happens for high-level nodes, the allocation cost here is negligible.
    merge_subtrees(kids)
}

fn merge_subtrees(kids: [OutPar; 8]) -> OutPar {
    let mut mask: u8 = 0;
    let mut all_empty = true;
    let mut all_leaf_same = true;
    let mut first_leaf: Option<u16> = None;
    let mut total_empties = 0;

    // 1. Analyze children to see if we can simplify
    for (i, k) in kids.iter().enumerate() {
        match k {
            OutPar::Empty { empties } => {
                total_empties += empties;
            }
            OutPar::Leaf(v) => {
                all_empty = false;
                mask |= 1 << i;
                match first_leaf {
                    None => first_leaf = Some(*v),
                    Some(fv) if fv != *v => all_leaf_same = false,
                    _ => {}
                }
            }
            OutPar::Tree(_) => {
                all_empty = false;
                all_leaf_same = false;
                mask |= 1 << i;
            }
        }
    }

    // 2. Fast Path: Return simplified node
    if all_empty {
        return OutPar::Empty {
            empties: total_empties,
        };
    }
    if mask == 0xFF && all_leaf_same {
        return OutPar::Leaf(first_leaf.unwrap());
    }

    // 3. Complex Path: Build a new Tree structure
    // We must merge the vectors from all child trees into one new set of vectors.
    let mut st = Subtree::default();

    // Heuristic capacity: Assume average tree density to avoid reallocs
    st.nodes.reserve(1024);
    st.children.reserve(4096);

    // Temp buffer for the parent's immediate child pointers
    let mut parent_child_indices = Vec::with_capacity(8);

    // Type counting for the parent node value (Voting)
    let mut type_count = [0u8; 8];

    for k in kids {
        match k {
            OutPar::Empty { empties } => {
                st.empties += empties;
            }
            OutPar::Leaf(v) => {
                // Leaf becomes a Node in the tree
                bump_type(v, &mut type_count);

                let node_idx = st.nodes.len() as u32;
                st.nodes.push(Node {
                    tag: 1, // Leaf tag
                    child_mask: 0,
                    first_child: 0,
                    value: v,
                });
                st.leaves += 1;
                parent_child_indices.push(node_idx);
            }
            OutPar::Tree(mut child_tree) => {
                // Merge an entire subtree
                if let Some(root_idx) = child_tree.root {
                    let root_val = child_tree.nodes[root_idx as usize].value;
                    bump_type(root_val, &mut type_count);
                }

                // Important: Offset indices before appending!
                let node_offset = st.nodes.len() as u32;
                let child_offset = st.children.len() as u32;

                // 1. Fix indices inside the child tree's nodes
                for node in &mut child_tree.nodes {
                    if node.tag == 2 {
                        // If internal node
                        node.first_child += child_offset;
                    }
                }

                // 2. Fix indices inside the child tree's children array (pointers to nodes)
                for child_ptr in &mut child_tree.children {
                    *child_ptr += node_offset;
                }

                // 3. Append data
                st.nodes.extend(child_tree.nodes);
                st.children.extend(child_tree.children);
                st.leaves += child_tree.leaves;
                st.internals += child_tree.internals;
                st.empties += child_tree.empties;

                // 4. Link the child's root
                if let Some(r) = child_tree.root {
                    parent_child_indices.push(r + node_offset);
                } else {
                    // Should be unreachable for a valid Tree variant, but safe fallback
                    parent_child_indices.push(0);
                }
            }
        }
    }

    // Finalize Parent Node
    let first_child_ptr = st.children.len() as u32;
    st.children.extend(parent_child_indices);

    let parent_val = calculate_parent_value(&type_count);

    let parent_idx = st.nodes.len() as u32;
    st.nodes.push(Node {
        tag: 2,
        child_mask: mask,
        first_child: first_child_ptr,
        value: parent_val,
    });

    st.internals += 1;
    st.root = Some(parent_idx);

    OutPar::Tree(st)
}

/// Parallel SVO build. Keeps your memory layout and child ordering.
///
/// Notes:
/// - Requires `S: Sync`.
/// - Progress is aggregated at the end (not streamed); `prog.finish()` is still called.
/// - If the world is completely empty, `root` will be `None` (same as your serial variant).
pub fn build_svo_par<S: VoxelSource + Sync>(
    src: &S,
    requested_size: u32,
    prog: &mut BuildProgress,
) -> Svo {
    let padded = requested_size.next_power_of_two();
    let t0 = Instant::now();

    // build the whole subtree (parallel)
    let out = build_rec_parallel(src, 0, 0, 0, padded);

    // turn Subtree into Svo
    let mut svo = Svo {
        nodes: Vec::new(),
        children: Vec::new(),
        root: None,
        padded_size: padded,
        requested_size,
    };

    match out {
        OutPar::Empty { empties } => {
            // nothing to append
            prog.empties += empties;
            // match your serial builder: count one empty at root
            prog.add_empty();
        }
        OutPar::Leaf(v) => {
            let idx = 0u32;
            svo.nodes.push(Node {
                tag: 1,
                child_mask: 0,
                first_child: 0,
                value: v,
            });
            svo.root = Some(idx);
            prog.add_leaf();
        }
        OutPar::Tree(mut st) => {
            // already fully assembled; just move it over
            // root index is correct relative to st.nodes start (0), so keep as-is.
            svo.nodes = std::mem::take(&mut st.nodes);
            svo.children = std::mem::take(&mut st.children);
            svo.root = st.root;

            // aggregate progress once to avoid contention
            prog.nodes += svo.nodes.len() as u64;
            prog.leaves += st.leaves;
            prog.internals += st.internals;
            prog.empties += st.empties;
            prog.child_ptrs += svo.children.len() as u64;
        }
    }

    eprintln!(
        "SVO(par) built in {:.2?}: nodes={}, child_ptrs={}, ~{:.2} MB (root={:?})",
        t0.elapsed(),
        svo.nodes.len(),
        svo.children.len(),
        (svo.nodes.len() * std::mem::size_of::<Node>()
            + svo.children.len() * std::mem::size_of::<u32>()) as f64
            / (1024.0 * 1024.0),
        svo.root
    );
    prog.finish();
    svo
}
/* ==================== GPU packing ==================== */

/// GPU-friendly node (16 bytes). WGSL expects this exact layout in the storage buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuNode {
    pub first_child: u32,
    pub data: u32,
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
        // If empty: create a dummy AIR leaf so GPU always has a valid root.
        if s.root.is_none() {
            let air_leaf = GpuNode {
                // tag=1 (leaf) in top byte, child_mask=0, value=0 (AIR payload)
                data: (1u32 << 24) | (0u32 << 16) | 0u32,
                first_child: 0,
            };
            return Self {
                nodes: vec![air_leaf],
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

// ==================== Debug world (stone floor + random spheres) ====================

#[derive(Clone, Copy, Debug)]
struct Sphere {
    cx: i32,
    cy: i32,
    cz: i32,
    r: i32,
    payload: u16,
}

pub struct DebugWorld {
    pub requested_size: u32,
    pub seed: u64,

    pub stone_thickness: u32, // bottom layer thickness in voxels (>=1 recommended)

    pub sphere_count: u32,
    pub min_radius: u32,
    pub max_radius: u32,

    spheres: Vec<Sphere>,
}

impl DebugWorld {
    pub fn new(
        requested_size: u32,
        seed: u32,
        stone_thickness: u32,
        sphere_count: u32,
        min_radius: u32,
        max_radius: u32,
    ) -> Self {
        let mut w = Self {
            requested_size,
            seed: seed as u64,
            stone_thickness: stone_thickness.max(1),

            sphere_count,
            min_radius: min_radius.max(1),
            max_radius: max_radius.max(min_radius.max(1)),

            spheres: Vec::new(),
        };

        w.regen_spheres();
        w
    }

    fn regen_spheres(&mut self) {
        self.spheres.clear();
        self.spheres.reserve(self.sphere_count as usize);

        let n = self.requested_size as i32;
        if n <= 0 {
            return;
        }

        // Deterministic RNG from seed
        let mut rng = SplitMix64::new(self.seed ^ 0xD1B54A32D192ED03u64);

        // Pick sphere materials (exclude Stone; floor already stone)
        let mats: [CellType; 3] = [CellType::Dirt, CellType::Grass, CellType::Water];

        for _ in 0..self.sphere_count {
            let r = rng.range_u32(self.min_radius, self.max_radius) as i32;

            // keep centers inside bounds; allow spheres to clip at edges naturally
            let cx = rng.range_i32(0, n - 1);
            let cy = rng.range_i32(0, n - 1);
            let cz = rng.range_i32(0, n - 1);

            let ty = mats[(rng.next_u32() as usize) % mats.len()];
            let payload = ca16::pack(ty, 0, ca16::QTY_MAX);

            self.spheres.push(Sphere {
                cx,
                cy,
                cz,
                r,
                payload,
            });
        }
    }

    #[inline]
    fn in_bounds(&self, x: u32, y: u32, z: u32) -> bool {
        x < self.requested_size && y < self.requested_size && z < self.requested_size
    }
}

// Simple fast deterministic RNG (no external crate needed)
struct SplitMix64 {
    state: u64,
}
impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15u64);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9u64);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EBu64);
        z ^ (z >> 31)
    }
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
    fn range_u32(&mut self, lo: u32, hi: u32) -> u32 {
        if lo >= hi {
            return lo;
        }
        let span = (hi - lo + 1) as u64;
        lo + (self.next_u64() % span) as u32
    }
    fn range_i32(&mut self, lo: i32, hi: i32) -> i32 {
        if lo >= hi {
            return lo;
        }
        let span = (hi - lo + 1) as u64;
        lo + (self.next_u64() % span) as i32
    }
}

impl VoxelSource for DebugWorld {
    #[inline]
    fn voxel(&self, x: u32, y: u32, z: u32) -> Option<u16> {
        if !self.in_bounds(x, y, z) {
            return None;
        }

        // 1) bottom stone layer
        if y < self.stone_thickness {
            return Some(ca16::pack(CellType::Stone, 0, ca16::QTY_MAX));
        }

        // 2) spheres (overlap allowed; last sphere wins)
        let xi = x as i32;
        let yi = y as i32;
        let zi = z as i32;

        let mut hit: Option<u16> = None;
        for s in &self.spheres {
            let dx = xi - s.cx;
            let dy = yi - s.cy;
            let dz = zi - s.cz;
            let d2 = dx * dx + dy * dy + dz * dz;
            let r2 = s.r * s.r;
            if d2 <= r2 {
                hit = Some(s.payload);
            }
        }

        hit
    }

    // Safe fast hint: if a whole region is below stone layer => uniform stone
    fn uniform_hint(
        &self,
        _x0: u32,
        y0: u32,
        _z0: u32,
        size: u32,
    ) -> Option<Result<Option<u16>, ()>> {
        if y0 + size <= self.stone_thickness {
            return Some(Ok(Some(ca16::pack(CellType::Stone, 0, ca16::QTY_MAX))));
        }
        None
    }
}

pub struct SimulationWorkspace {
    // Existing buffers for Physics/CA
    pub current: Vec<u16>,
    pub next: Vec<u16>,

    // NEW: Reusable buffers for SVO Construction
    pub build_nodes: Vec<Node>,
    pub build_children: Vec<u32>,
}

impl SimulationWorkspace {
    pub fn new() -> Self {
        Self {
            current: Vec::new(),
            next: Vec::new(),
            // Pre-allocate some reasonable capacity to avoid initial resizing
            build_nodes: Vec::with_capacity(10_000),
            build_children: Vec::with_capacity(40_000),
        }
    }
    /// Ensures buffers are large enough for the grid size N without reallocating if possible
    pub fn ensure_size(&mut self, n: usize) {
        let len = n * n * n;
        if self.current.len() != len {
            self.current.resize(len, 0);
            self.next.resize(len, 0);
        } else {
            // Fast clear (optional depending on how you overwrite,
            // but safer to zero out if logic relies on air being 0)
            self.current.fill(0);
            // We don't strictly need to clear 'next' if we overwrite it,
            // but for safety in sparse updates, we often clear it.
            self.next.fill(0);
        }
    }
}
