use noise::{NoiseFn, Perlin};
use std::time::Instant;

/// Compact SVO node stored in a single arena (CPU side).
///  - tag: 1 = Leaf(value), 2 = Internal(child_mask, first_child)
///  - child_mask: bitmask of present children (octant order 0..7)
///  - first_child: index into `children` vector where this node's children start (only present ones, in octant order)
///  - value: up to 8 bytes of payload for leaves (GPU renderer uses the low 32 bits for color/material)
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
    /// The index of the root node in `nodes`, if any (None if world fully empty).
    pub root: Option<u32>,
    /// Padded power-of-two side length actually used to build the octree.
    pub padded_size: u32,
    /// Logical requested size (<= padded_size). Space outside is treated empty.
    pub requested_size: u32,
}

/// Optional progress reporter (lightweight, single-threaded)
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

/// VoxelSource lets you plug in any generator. `voxel` returns None for empty or Some(u64) for a filled voxel.
pub trait VoxelSource {
    fn voxel(&self, x: u32, y: u32, z: u32) -> Option<u64>;
    /// Optional uniformity oracle for a block; if unknown return None.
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

/// A Perlin heightmap + optional caves source; easy default.
/// We don’t try to bound Perlin over regions, so we rely on sampling for collapse.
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
}
impl VoxelSource for PerlinWorld {
    #[inline]
    fn voxel(&self, x: u32, y: u32, z: u32) -> Option<u64> {
        if !self.in_bounds(x, y, z) {
            return None;
        }
        let s = self.requested_size as f64;
        let h_max = (self.height_fraction.clamp(0.0, 1.0) * s).max(1.0);
        let xf = x as f64;
        let yf = y as f64;
        let zf = z as f64;

        let n = self
            .h2d
            .get([xf * self.terrain_scale, zf * self.terrain_scale]); // [-1,1]
        let height = ((n * 0.5 + 0.5) * h_max).clamp(0.0, s - 1.0);

        let mut solid = yf <= height;
        if self.cave_scale > 0.0 {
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
            Some(1u64)
        } else {
            None
        }
    }
}

/// Uniformity sampler: corners + center + 6 face centers.
/// Returns Ok(None)=all empty, Ok(Some(v))=uniform value, Err()=mixed.
fn sample_uniform<S: VoxelSource>(
    src: &S,
    x0: u32,
    y0: u32,
    z0: u32,
    size: u32,
) -> Result<Option<u64>, ()> {
    if size == 1 {
        return Ok(src.voxel(x0, y0, z0));
    }
    let s = size - 1;
    let corners = [
        (x0, y0, z0),
        (x0 + s, y0, z0),
        (x0, y0 + s, z0),
        (x0, y0, z0 + s),
        (x0 + s, y0 + s, z0),
        (x0 + s, y0, z0 + s),
        (x0, y0 + s, z0 + s),
        (x0 + s, y0 + s, z0 + s),
    ];
    let first = src.voxel(corners[0].0, corners[0].1, corners[0].2);
    for &(cx, cy, cz) in &corners[1..] {
        if src.voxel(cx, cy, cz) != first {
            return Err(());
        }
    }
    let c = (x0 + s / 2, y0 + s / 2, z0 + s / 2);
    if src.voxel(c.0, c.1, c.2) != first {
        return Err(());
    }
    let faces = [
        (x0, y0 + s / 2, z0 + s / 2),
        (x0 + s, y0 + s / 2, z0 + s / 2),
        (x0 + s / 2, y0, z0 + s / 2),
        (x0 + s / 2, y0 + s, z0 + s / 2),
        (x0 + s / 2, y0 + s / 2, z0),
        (x0 + s / 2, y0 + s / 2, z0 + s),
    ];
    for &(fx, fy, fz) in &faces {
        if src.voxel(fx, fy, fz) != first {
            return Err(());
        }
    }
    Ok(first)
}

/// Build SVO (no streaming, no hash-dedup). Outside requested_size is empty.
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
    ) -> Option<u32> {
        if let Some(h) = src.uniform_hint(x0, y0, z0, size) {
            match h {
                Ok(None) => {
                    prog.add_empty();
                    return None;
                }
                Ok(Some(v)) => {
                    let idx = svo.nodes.len() as u32;
                    svo.nodes.push(Node {
                        tag: 1,
                        child_mask: 0,
                        _pad: 0,
                        first_child: 0,
                        value: v,
                    });
                    prog.add_leaf();
                    return Some(idx);
                }
                Err(()) => {}
            }
        }
        match sample_uniform(src, x0, y0, z0, size) {
            Ok(None) => {
                prog.add_empty();
                return None;
            }
            Ok(Some(v)) => {
                let idx = svo.nodes.len() as u32;
                svo.nodes.push(Node {
                    tag: 1,
                    child_mask: 0,
                    _pad: 0,
                    first_child: 0,
                    value: v,
                });
                prog.add_leaf();
                return Some(idx);
            }
            Err(()) => {}
        }
        if size == 1 {
            if let Some(v) = src.voxel(x0, y0, z0) {
                let idx = svo.nodes.len() as u32;
                svo.nodes.push(Node {
                    tag: 1,
                    child_mask: 0,
                    _pad: 0,
                    first_child: 0,
                    value: v,
                });
                prog.add_leaf();
                return Some(idx);
            } else {
                prog.add_empty();
                return None;
            }
        }

        let h = size / 2;
        let first_child_ptr = svo.children.len() as u32;
        let mut mask: u8 = 0;
        let mut local: [Option<u32>; 8] = [None; 8];

        for oct in 0..8 {
            let dx = if (oct & 1) != 0 { h } else { 0 };
            let dy = if (oct & 2) != 0 { h } else { 0 };
            let dz = if (oct & 4) != 0 { h } else { 0 };
            if let Some(ch) = build_rec(svo, src, x0 + dx, y0 + dy, z0 + dz, h, prog) {
                mask |= 1 << oct;
                local[oct] = Some(ch);
            }
        }
        if mask == 0 {
            prog.add_empty();
            return None;
        }
        for oct in 0..8 {
            if let Some(ch) = local[oct] {
                svo.children.push(ch);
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
        Some(idx)
    }

    let t0 = Instant::now();
    let root = build_rec(&mut svo, src, 0, 0, 0, padded, prog);
    let dt = t0.elapsed();
    svo.root = root;

    let bytes = svo.nodes.len() * std::mem::size_of::<Node>()
        + svo.children.len() * std::mem::size_of::<u32>();
    eprintln!(
        "SVO built in {:.2?}: nodes={}, child_ptrs={}, ~{:.2} MB (root={:?})",
        dt,
        svo.nodes.len(),
        svo.children.len(),
        bytes as f64 / (1024.0 * 1024.0),
        svo.root
    );
    prog.finish();
    svo
}

/* ---------------- GPU packing ---------------- */

/// GPU-friendly node (16 bytes), using 32-bit value for convenience in WGSL.
/// If your voxel uses 64-bit payloads, the renderer will use the **low 32 bits**.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuNode {
    pub tag: u32,
    pub mask: u32,
    pub first_child: u32,
    pub value_low32: u32,
}

pub struct GpuSvo {
    pub nodes: Vec<GpuNode>,
    pub children: Vec<u32>,
    pub root_index: u32,
    pub padded_size: u32,
    pub requested_size: u32,
}

impl From<&Svo> for GpuSvo {
    fn from(s: &Svo) -> Self {
        let nodes = s
            .nodes
            .iter()
            .map(|n| GpuNode {
                tag: n.tag as u32,
                mask: n.child_mask as u32,
                first_child: n.first_child,
                value_low32: n.value as u32,
            })
            .collect();
        Self {
            nodes,
            children: s.children.clone(),
            root_index: s.root.unwrap_or(0),
            padded_size: s.padded_size,
            requested_size: s.requested_size,
        }
    }
}
