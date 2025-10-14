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

#[derive(Default, Debug)]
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
    pub fn add_internal(&mut self, present: u32) {
        self.internals += 1;
        self.nodes += 1;
        self.child_ptrs += present as u64;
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
    pub seed: u32,
    pub terrain_scale: f64,
    pub height_fraction: f64,
    pub cave_scale: f64,
    pub cave_threshold: f64,

    // NEW: fractal controls (with sane defaults)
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
            seed,
            terrain_scale,
            height_fraction,
            cave_scale,
            cave_threshold,
            // NEW defaults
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

    // Optional fluent setters so you don't break call sites:
    pub fn with_height_fractal(mut self, oct: u32, persistence: f64, lacunarity: f64) -> Self {
        self.height_octaves = oct.max(1);
        self.height_persistence = persistence;
        self.height_lacunarity = lacunarity;
        self
    }
    pub fn with_cave_fractal(mut self, oct: u32, persistence: f64, lacunarity: f64) -> Self {
        self.cave_octaves = oct.max(1);
        self.cave_persistence = persistence;
        self.cave_lacunarity = lacunarity;
        self
    }

    #[inline]
    fn in_bounds(&self, x: u32, y: u32, z: u32) -> bool {
        x < self.requested_size && y < self.requested_size && z < self.requested_size
    }
    #[inline]
    fn height_at(&self, x: f64, z: f64) -> f64 {
        let s = self.requested_size as f64;
        let h_max = (self.height_fraction.clamp(0.0, 1.0) * s).max(1.0);

        // OLD: single octave
        // let n = self.h2d.get([x * self.terrain_scale, z * self.terrain_scale]);

        // NEW: multi-octave fBm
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
            // OLD: single octave
            // let n3 = self.c3d.get([xf * self.cave_scale, yf * self.cave_scale, zf * self.cave_scale]);

            // NEW: multi-octave fBm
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
            if h <= yf + 1.0 {
                Some(3)
            } else if yf >= h - 4.0 {
                Some(2)
            } else {
                Some(1)
            }
        } else if h <= self.requested_size as f64 * 0.5 {
            Some(4)
        } else {
            None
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
        if y_bottom > self.requested_size as f64 * 0.5 && y_bottom > max_h {
            return Some(Ok(None)); // definitely above terrain: empty
        }
        if allow_solid && min_h > size as f64 * 0.5 && y_top <= min_h - 4.0 {
            return Some(Ok(Some(1u16))); // definitely below terrain everywhere: solid
        }
        Some(Err(())) // mixed
    }
}

/* ==================== Deferred-commit builder ==================== */

/// Result of attempting to build a subtree without committing allocations yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Out {
    Empty,
    Leaf(u16),
    Node(u32),
}

pub fn build_svo<S: VoxelSource>(src: &S, requested_size: u32, prog: &mut BuildProgress) -> Svo {
    let padded = requested_size.next_power_of_two();
    let mut svo = Svo {
        nodes: Vec::new(),
        children: Vec::new(),
        root: None,
        padded_size: padded,
        requested_size,
    };

    fn build_rec<S: VoxelSource>(
        svo: &mut Svo,
        src: &S,
        x0: u32,
        y0: u32,
        z0: u32,
        size: u32,
        prog: &mut BuildProgress,
    ) -> Out {
        // 1) Oracle first (definitive)
        if let Some(h) = src.uniform_hint(x0, y0, z0, size) {
            match h {
                Ok(None) => {
                    prog.add_empty();
                    return Out::Empty;
                }
                Ok(Some(v)) => {
                    return Out::Leaf(v);
                }
                Err(()) => {} // mixed, continue
            }
        }

        // 2) Base case
        if size == 1 {
            if let Some(v) = src.voxel(x0, y0, z0) {
                return Out::Leaf(v);
            }
            prog.add_empty();
            return Out::Empty;
        }

        // 3) Subdivide (deferred)
        let h = size / 2;
        let mut kids: [Out; 8] = [Out::Empty; 8];
        let mut mask: u8 = 0;
        for oct in 0..8 {
            let dx = if (oct & 1) != 0 { h } else { 0 };
            let dy = if (oct & 2) != 0 { h } else { 0 };
            let dz = if (oct & 4) != 0 { h } else { 0 };
            let out = build_rec(svo, src, x0 + dx, y0 + dy, z0 + dz, h, prog);
            kids[oct] = out;
            if !matches!(out, Out::Empty) {
                mask |= 1 << oct;
            }
        }

        // 4) Fast exits
        if mask == 0 {
            // all empty
            return Out::Empty;
        }

        // 5) Merge: if all 8 are Leaf with the same value, collapse to single Leaf
        let mut all_leaf = true;
        let mut first_val: Option<u16> = None;
        for oct in 0..8 {
            match kids[oct] {
                Out::Leaf(v) => match first_val {
                    None => first_val = Some(v),
                    Some(fv) if fv != v => {
                        all_leaf = false;
                        break;
                    }
                    _ => {}
                },
                _ => {
                    all_leaf = false;
                    break;
                }
            }
        }
        if all_leaf {
            return Out::Leaf(first_val.unwrap());
        }

        // 6) Commit: need a real internal node
        let first_child_ptr = svo.children.len() as u32;

        // Append present children in octant order; allocate Leaf nodes as needed
        for oct in 0..8 {
            match kids[oct] {
                Out::Empty => {}
                Out::Leaf(v) => {
                    let idx = svo.nodes.len() as u32;
                    svo.nodes.push(Node {
                        tag: 1,
                        child_mask: 0,
                        first_child: 0,
                        value: v,
                    });
                    svo.children.push(idx);
                    prog.add_leaf();
                }
                Out::Node(idx) => {
                    svo.children.push(idx);
                }
            }
        }

        let idx = svo.nodes.len() as u32;
        svo.nodes.push(Node {
            tag: 2,
            child_mask: mask,
            first_child: first_child_ptr,
            value: 0,
        });
        prog.add_internal(mask.count_ones());
        Out::Node(idx)
    }

    let t0 = Instant::now();
    let out = build_rec(&mut svo, src, 0, 0, 0, padded, prog);
    svo.root = match out {
        Out::Empty => {
            prog.add_empty();
            None
        }
        Out::Leaf(v) => {
            let idx = svo.nodes.len() as u32;
            svo.nodes.push(Node {
                tag: 1,
                child_mask: 0,
                first_child: 0,
                value: v,
            });
            prog.add_leaf();
            Some(idx)
        }
        Out::Node(i) => Some(i),
    };

    eprintln!(
        "SVO built in {:.2?}: nodes={}, child_ptrs={}, ~{:.2} MB (root={:?})",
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

// ========= parallel builder (add below your existing code) =========
use rayon::join;
use rayon::prelude::*;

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

impl Subtree {
    #[inline]
    fn with_leaf(v: u16) -> Self {
        let mut st = Subtree::default();
        st.nodes.push(Node {
            tag: 1,
            child_mask: 0,
            first_child: 0,
            value: v,
        });
        st.root = Some(0);
        st.leaves = 1;
        st
    }
}

#[inline]
fn merge8(
    mut kids: [OutPar; 8],
    // returns either Empty, Leaf, or an internal node Subtree assembled from kids
) -> OutPar {
    // mask of present children + quick exits
    let mut mask: u8 = 0;
    let mut all_empty = true;
    let mut all_leaf_same = true;
    let mut first_leaf: Option<u16> = None;

    let mut empties_acc = 0u64;

    for (oct, k) in kids.iter().enumerate() {
        match k {
            OutPar::Empty { empties } => {
                empties_acc += *empties;
            }
            OutPar::Leaf(v) => {
                all_empty = false;
                mask |= 1 << oct;
                match first_leaf {
                    None => first_leaf = Some(*v),
                    Some(fv) if fv != *v => all_leaf_same = false,
                    _ => {}
                }
            }
            OutPar::Tree(_) => {
                all_empty = false;
                all_leaf_same = false;
                mask |= 1 << oct;
            }
        }
    }

    if all_empty {
        return OutPar::Empty {
            empties: empties_acc,
        };
    }
    if mask == 0xFF && all_leaf_same {
        return OutPar::Leaf(first_leaf.unwrap());
    }

    // build parent subtree: append each child's subtree first (fixing indices), then parent child list, then parent node
    let mut st = Subtree::default();
    let mut parent_child_ptrs: Vec<u32> = Vec::with_capacity(mask.count_ones() as usize);

    for oct in 0..8 {
        match kids[oct].clone() {
            OutPar::Empty { empties } => {
                st.empties += empties;
            }
            OutPar::Leaf(v) => {
                let idx = st.nodes.len() as u32;
                st.nodes.push(Node {
                    tag: 1,
                    child_mask: 0,
                    first_child: 0,
                    value: v,
                });
                st.leaves += 1;
                parent_child_ptrs.push(idx);
            }
            OutPar::Tree(mut ch) => {
                // where this child's nodes/children will land in the combined buffers
                let base_node = st.nodes.len() as u32;
                let base_child = st.children.len() as u32;

                // adjust child's nodes' first_child to new children base
                for n in ch.nodes.iter_mut() {
                    if n.tag == 2 {
                        n.first_child = n.first_child + base_child;
                    }
                }
                // move nodes
                st.nodes.extend(ch.nodes.into_iter());
                // move children but fix their node indices
                st.children
                    .extend(ch.children.into_iter().map(|p| p + base_node));

                // pointer from this parent to the child's root
                parent_child_ptrs.push(base_node + ch.root.expect("child subtree must have root"));

                // aggregate stats
                st.leaves += ch.leaves;
                st.internals += ch.internals;
                st.empties += ch.empties;
            }
        }
    }

    // now append the parent’s child list segment
    let first_child = st.children.len() as u32;
    st.children.extend(parent_child_ptrs.into_iter());

    // finally append the parent internal node
    let parent_idx = st.nodes.len() as u32;
    st.nodes.push(Node {
        tag: 2,
        child_mask: mask,
        first_child,
        value: 0,
    });
    st.internals += 1;
    st.root = Some(parent_idx);

    OutPar::Tree(st)
}

fn build_rec_serial<S: VoxelSource + Sync>(
    src: &S,
    x0: u32,
    y0: u32,
    z0: u32,
    size: u32,
) -> OutPar {
    // 1) oracle
    if let Some(h) = src.uniform_hint(x0, y0, z0, size) {
        match h {
            Ok(None) => return OutPar::Empty { empties: 1 },
            Ok(Some(v)) => return OutPar::Leaf(v),
            Err(()) => {} // mixed
        }
    }

    // 2) base
    if size == 1 {
        return match src.voxel(x0, y0, z0) {
            Some(v) => OutPar::Leaf(v),
            None => OutPar::Empty { empties: 1 },
        };
    }

    // 3) subdivide
    let h = size / 2;
    let mut kids: [OutPar; 8] = std::array::from_fn(|_| OutPar::Empty { empties: 0 });
    for oct in 0..8 {
        let dx = if (oct & 1) != 0 { h } else { 0 };
        let dy = if (oct & 2) != 0 { h } else { 0 };
        let dz = if (oct & 4) != 0 { h } else { 0 };
        kids[oct] = build_rec_serial(src, x0 + dx, y0 + dy, z0 + dz, h);
    }
    merge8(kids)
}

fn build_rec_parallel<S: VoxelSource + Sync>(
    src: &S,
    x0: u32,
    y0: u32,
    z0: u32,
    size: u32,
) -> OutPar {
    // small nodes: do serial
    if size <= PAR_CUTOFF {
        return build_rec_serial(src, x0, y0, z0, size);
    }

    // try oracle early even in parallel path
    if let Some(h) = src.uniform_hint(x0, y0, z0, size) {
        match h {
            Ok(None) => return OutPar::Empty { empties: 1 },
            Ok(Some(v)) => return OutPar::Leaf(v),
            Err(()) => {}
        }
    }

    if size == 1 {
        return match src.voxel(x0, y0, z0) {
            Some(v) => OutPar::Leaf(v),
            None => OutPar::Empty { empties: 1 },
        };
    }

    let h = size / 2;

    let (a, b) = join(
        || {
            let (a0, a1) = join(
                || build_rec_parallel(src, x0, y0, z0, h),     // 0
                || build_rec_parallel(src, x0 + h, y0, z0, h), // 1
            );
            let (a2, a3) = join(
                || build_rec_parallel(src, x0, y0 + h, z0, h),     // 2
                || build_rec_parallel(src, x0 + h, y0 + h, z0, h), // 3
            );
            [a0, a1, a2, a3]
        },
        || {
            let (b0, b1) = join(
                || build_rec_parallel(src, x0, y0, z0 + h, h),     // 4
                || build_rec_parallel(src, x0 + h, y0, z0 + h, h), // 5
            );
            let (b2, b3) = join(
                || build_rec_parallel(src, x0, y0 + h, z0 + h, h), // 6
                || build_rec_parallel(src, x0 + h, y0 + h, z0 + h, h), // 7
            );
            [b0, b1, b2, b3]
        },
    );

    // ⬇️ move, not copy
    let [k0, k1, k2, k3] = a;
    let [k4, k5, k6, k7] = b;
    let kids: [OutPar; 8] = [k0, k1, k2, k3, k4, k5, k6, k7];

    merge8(kids)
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
