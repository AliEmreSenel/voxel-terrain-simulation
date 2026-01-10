use crate::ca::ca16;
use crate::utils::decode_morton_32;
use log::debug;
use rayon::join;
use std::cell::RefCell;
use std::time::Instant;

use super::builder::FastBuilder;
use super::types::{Node, Svo};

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

pub trait VoxelSource {
    fn voxel(&self, x: u32, y: u32, z: u32) -> Option<u16>;
    fn uniform_hint(&self, _x: u32, _y: u32, _z: u32, _s: u32) -> Option<Result<Option<u16>, ()>> {
        None
    }
    fn fill_morton_buffer(&self, x0: u32, y0: u32, z0: u32, _size: u32, buffer: &mut [u16]) {
        for i in 0..buffer.len() {
            let (x, y, z) = decode_morton_32(i as u32);
            buffer[i] = self.voxel(x0 + x, y0 + y, z0 + z).unwrap_or(0);
        }
    }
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

impl Default for BuildProgress {
    fn default() -> Self {
        Self::new()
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

    if size == 1 {
        return match src.voxel(x0, y0, z0) {
            Some(v) => OutPar::Leaf(v),
            None => OutPar::Empty { empties: 1 },
        };
    }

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

    let mut parent_builder = FastBuilder::new(256);
    parent_builder.empties_cnt = total_empties;
    let mut parent_child_indices = [0u32; 8];
    let mut ptr = 0;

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

    morton_buf.0.resize(COUNT, 0);
    let buffer = &mut morton_buf.0[0..COUNT];

    if !src.fill_optimized(x0, y0, z0, buffer) {
        src.fill_morton_buffer(x0, y0, z0, SIZE, buffer);
    }

    let mut level_indices: Vec<BuildResult> = Vec::with_capacity(512);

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

#[inline(always)]
fn bump_type(v: u16, type_count: &mut [u8; ca16::MAX_TYPES]) {
    let ty = ca16::ty_raw(v) as usize;
    if ty < type_count.len() {
        type_count[ty] = type_count[ty].wrapping_add(1);
    }
}

#[inline(always)]
pub(crate) fn calculate_parent_value(type_count: &[u8; ca16::MAX_TYPES]) -> u16 {
    if type_count[ca16::Veget::ID as usize] > 0 {
        return ca16::Veget::new(0, ca16::QTY_MAX);
    }

    let mut best_t: u16 = 0;
    let mut best_c: u8 = 0;
    for t in 0..ca16::MAX_TYPES {
        if type_count[t] > best_c {
            best_c = type_count[t];
            best_t = t as u16;
        }
    }

    ca16::pack_raw(best_t, 0, ca16::QTY_MAX)
}
