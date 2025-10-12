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
    pub tag: u8,
    pub child_mask: u8,
    _pad: u16,
    pub first_child: u32,
    pub value: u64,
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
    fn voxel(&self, x: u32, y: u32, z: u32) -> Option<u64>;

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
    ) -> Option<Result<Option<u64>, ()>> {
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
            seed,
            terrain_scale,
            height_fraction,
            cave_scale,
            cave_threshold,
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
        let n = self
            .h2d
            .get([x * self.terrain_scale, z * self.terrain_scale]); // [-1,1]
        ((n * 0.5 + 0.5) * h_max).clamp(0.0, s - 1.0)
    }
}
impl VoxelSource for PerlinWorld {
    #[inline]
    fn voxel(&self, x: u32, y: u32, z: u32) -> Option<u64> {
        if !self.in_bounds(x, y, z) {
            return None;
        }
        let xf = x as f64;
        let yf = y as f64;
        let zf = z as f64;

        let h = self.height_at(xf, zf);
        // Heightmap solidity
        let mut solid = yf <= h;

        // Optional caves carve empty
        if solid && self.cave_scale > 0.0 {
            let n3 = self.c3d.get([
                xf * self.cave_scale,
                yf * self.cave_scale,
                zf * self.cave_scale,
            ]);
            if n3 > self.cave_threshold {
                solid = false;
            }
        }

        if solid {
            if h <= yf + 1.0 {
                Some(3u64)
            } else if yf >= h - 4.0 {
                Some(2u64)
            } else {
                Some(1u64)
            }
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
    ) -> Option<Result<Option<u64>, ()>> {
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
            5
        } else if size >= 64 {
            4
        } else {
            3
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
        if y_bottom > max_h {
            return Some(Ok(None)); // definitely above terrain: empty
        }
        if allow_solid && y_top <= min_h - 4.0 {
            return Some(Ok(Some(1u64))); // definitely below terrain everywhere: solid
        }
        Some(Err(())) // mixed
    }
}

/* ==================== Deferred-commit builder ==================== */

/// Result of attempting to build a subtree without committing allocations yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Out {
    Empty,
    Leaf(u64),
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
        let mut first_val: Option<u64> = None;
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
                        _pad: 0,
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
            _pad: 0,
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
                _pad: 0,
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

/* ==================== GPU packing ==================== */

/// GPU-friendly node (16 bytes). WGSL expects this exact layout in the storage buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuNode {
    pub tag: u32,
    pub mask: u32,
    pub first_child: u32,
    pub value_low32: u32,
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
        debug_assert_eq!(std::mem::size_of::<GpuNode>(), 16);
        let nodes: Vec<GpuNode> = s
            .nodes
            .iter()
            .map(|n| GpuNode {
                tag: n.tag as u32,
                mask: n.child_mask as u32,
                first_child: n.first_child,
                value_low32: n.value as u32, // low 32 bits used in WGSL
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
