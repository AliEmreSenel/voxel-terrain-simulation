use crate::svo::SimulationWorkspace;
use crate::svo::{Node, Svo};
use std::ops::{Add, Sub};
use std::vec::Vec;

/* ==================== CA payload (u16) ==================== */

pub mod ca16 {
    // Layout: [ type:3 | subtype:4 | quantity:9 ]
    pub const TYPE_BITS: u16 = 3;
    pub const SUBTYPE_BITS: u16 = 4;
    pub const QTY_BITS: u16 = 16 - TYPE_BITS - SUBTYPE_BITS; // 9
    pub const QTY_MAX: u16 = (1u16 << QTY_BITS) - 1; // 511

    pub const QTY_MASK: u16 = (1u16 << QTY_BITS) - 1;

    const SUBTYPE_MASK: u16 = (1u16 << SUBTYPE_BITS) - 1;
    const TYPE_MASK: u16 = (1u16 << TYPE_BITS) - 1;
    const SUBTYPE_SHIFT: u16 = QTY_BITS;
    const TYPE_SHIFT: u16 = QTY_BITS + SUBTYPE_BITS;

    #[repr(u16)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum CellType {
        Air = 0,
        Stone = 1,
        Dirt = 2,
        Grass = 3,
        Water = 4,
    }

    #[inline(always)]
    pub fn pack(ty: CellType, subtype: u16, qty: u16) -> u16 {
        ((ty as u16) << TYPE_SHIFT) | ((subtype & SUBTYPE_MASK) << SUBTYPE_SHIFT) | (qty & QTY_MASK)
    }

    #[inline(always)]
    pub fn ty_raw(v: u16) -> u16 {
        v >> TYPE_SHIFT
    }

    #[inline(always)]
    pub fn ty(v: u16) -> CellType {
        match v >> TYPE_SHIFT {
            1 => CellType::Stone,
            2 => CellType::Dirt,
            3 => CellType::Grass,
            4 => CellType::Water,
            _ => CellType::Air,
        }
    }

    #[inline(always)]
    pub fn subtype(v: u16) -> u16 {
        (v >> SUBTYPE_SHIFT) & SUBTYPE_MASK
    }

    #[inline(always)]
    pub fn qty(v: u16) -> u16 {
        v & QTY_MASK
    }

    #[inline(always)]
    pub fn with_qty(v: u16, qty: u16) -> u16 {
        (v & !QTY_MASK) | (qty.min(QTY_MAX) & QTY_MASK)
    }

    #[inline(always)]
    pub fn with_subtype(v: u16, subtype: u16) -> u16 {
        (v & !(SUBTYPE_MASK << SUBTYPE_SHIFT)) | ((subtype & SUBTYPE_MASK) << SUBTYPE_SHIFT)
    }

    #[inline(always)]
    pub fn is_air(v: u16) -> bool {
        (v >> TYPE_SHIFT) == 0
    }
}

/* ==================== Math Helpers ==================== */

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
/* ==================== Step stats ==================== */

#[derive(Clone, Copy, Debug, Default)]
pub struct StepStats {
    pub changed_cells: u32,
    pub moved_solids: u32,
    pub moved_water_units: u32,
}

/* ==================== Simulation Implementation ==================== */

impl Svo {
    pub fn step_terrain(&self, workspace: &mut SimulationWorkspace) -> Svo {
        self.step_terrain_with_stats(workspace).0
    }

    pub fn step_terrain_with_stats(&self, workspace: &mut SimulationWorkspace) -> (Svo, StepStats) {
        let n = self.padded_size;
        if n == 0 {
            return (self.clone(), StepStats::default());
        }

        // 1) Prepare Memory
        workspace.ensure_size(n as usize);
        let cur = &mut workspace.current;

        // Bounds tracking
        let mut min_b = IVec3::splat(n as i32);
        let mut max_b = IVec3::splat(-1);
        let mut has_content = false;

        // 2) Dense Reconstruction
        if let Some(root) = self.root {
            self.walk_leaves(root, 0, 0, 0, n, &mut |x0, y0, z0, sz, v| {
                if ca16::is_air(v) {
                    return;
                }
                has_content = true;

                // Expand bounds
                if (x0 as i32) < min_b.x {
                    min_b.x = x0 as i32;
                }
                if (y0 as i32) < min_b.y {
                    min_b.y = y0 as i32;
                }
                if (z0 as i32) < min_b.z {
                    min_b.z = z0 as i32;
                }

                let x1 = (x0 + sz) as i32;
                let y1 = (y0 + sz) as i32;
                let z1 = (z0 + sz) as i32;

                if x1 > max_b.x {
                    max_b.x = x1;
                }
                if y1 > max_b.y {
                    max_b.y = y1;
                }
                if z1 > max_b.z {
                    max_b.z = z1;
                }

                // Fill dense buffer
                let stride_y = n as usize;
                let stride_z = (n * n) as usize;
                let base_idx = x0 as usize + y0 as usize * stride_y + z0 as usize * stride_z;

                for dz in 0..sz as usize {
                    let z_offset = base_idx + dz * stride_z;
                    for dy in 0..sz as usize {
                        let y_offset = z_offset + dy * stride_y;
                        for dx in 0..sz as usize {
                            // Safe indexing: reconstruction is always within bounds
                            cur[y_offset + dx] = v;
                        }
                    }
                }
            });
        }

        if !has_content {
            return (self.clone(), StepStats::default());
        }

        // 3) Setup Iteration Bounds
        let b_min = (min_b - IVec3::ONE).max(IVec3::ZERO);
        let b_max = (max_b + IVec3::ONE).min(IVec3::splat(n as i32 - 1));

        // Copy current to next
        workspace.next.copy_from_slice(cur);
        let next_grid = &mut workspace.next;

        let n_usize = n as usize;
        let stride_y = n_usize;
        let stride_z = n_usize * n_usize;

        let mut stats = StepStats::default();

        // 4) Local Rules Pass
        // Removed UNSAFE. We use normal indexing.

        let s_xp1 = 1isize;
        let s_xm1 = -1isize;
        let s_yp1 = stride_y as isize;
        let s_ym1 = -(stride_y as isize);
        let s_zp1 = stride_z as isize;
        let s_zm1 = -(stride_z as isize);

        for z in b_min.z..=b_max.z {
            let z_idx = (z as usize) * stride_z;
            for y in b_min.y..=b_max.y {
                let y_idx = (y as usize) * stride_y;
                let row_start = z_idx + y_idx;

                for x in b_min.x..=b_max.x {
                    let idx = row_start + (x as usize);
                    let p = cur[idx];

                    if ca16::is_air(p) {
                        continue;
                    }

                    let ty = ca16::ty_raw(p);

                    let mut grass_n4 = 0u8;
                    let mut sum_qty_plane = 0u32;
                    let mut above_qty = 0u16;
                    let mut below_qty = 0u16;

                    // Safe helper macro using slice indexing
                    macro_rules! get_neigh {
                        ($cond:expr, $offset:expr) => {
                            if $cond {
                                cur[(idx as isize + $offset) as usize]
                            } else {
                                0
                            }
                        };
                    }

                    // Check neighbors
                    let p_xp = get_neigh!(x < n as i32 - 1, s_xp1);
                    let p_xm = get_neigh!(x > 0, s_xm1);
                    let p_zp = get_neigh!(z < n as i32 - 1, s_zp1);
                    let p_zm = get_neigh!(z > 0, s_zm1);

                    if ty == 3 {
                        // Grass
                        if ca16::ty_raw(p_xp) == 3 {
                            grass_n4 += 1;
                        }
                        if ca16::ty_raw(p_xm) == 3 {
                            grass_n4 += 1;
                        }
                        if ca16::ty_raw(p_zp) == 3 {
                            grass_n4 += 1;
                        }
                        if ca16::ty_raw(p_zm) == 3 {
                            grass_n4 += 1;
                        }
                    } else if ty == 2 {
                        // Dirt
                        if ca16::ty_raw(p_xp) == 3 {
                            grass_n4 += 1;
                        }
                        if ca16::ty_raw(p_xm) == 3 {
                            grass_n4 += 1;
                        }
                        if ca16::ty_raw(p_zp) == 3 {
                            grass_n4 += 1;
                        }
                        if ca16::ty_raw(p_zm) == 3 {
                            grass_n4 += 1;
                        }
                    }

                    if ty != 4 {
                        // Non-water
                        // ERROR FIX: QTY_MASK is now public
                        sum_qty_plane = (p_xp & ca16::QTY_MASK) as u32
                            + (p_xm & ca16::QTY_MASK) as u32
                            + (p_zp & ca16::QTY_MASK) as u32
                            + (p_zm & ca16::QTY_MASK) as u32;

                        let p_up = get_neigh!(y < n as i32 - 1, s_yp1);
                        above_qty = p_up & ca16::QTY_MASK;

                        let p_down = get_neigh!(y > 0, s_ym1);
                        below_qty = p_down & ca16::QTY_MASK;
                    }

                    // Static dispatch logic
                    let new_p = match ty {
                        1 => update_stone(p, below_qty, sum_qty_plane),
                        2 => update_dirt(p, below_qty, sum_qty_plane, above_qty, grass_n4),
                        3 => update_grass(idx as u32, p, below_qty, above_qty, grass_n4),
                        _ => p,
                    };

                    if new_p != p {
                        next_grid[idx] = new_p;
                        stats.changed_cells += 1;
                    }
                }
            }
        }

        // 5) Physics Transport (Bottom-Up)
        for y in b_min.y..=b_max.y {
            let y_idx = (y as usize) * stride_y;
            for z in b_min.z..=b_max.z {
                let z_idx = (z as usize) * stride_z;
                let row_start = z_idx + y_idx;
                for x in b_min.x..=b_max.x {
                    let idx = row_start + (x as usize);
                    let p = next_grid[idx];

                    if ca16::is_air(p) {
                        continue;
                    }
                    let ty = ca16::ty_raw(p);

                    // Skip blocks that don't move
                    if ty == 3 || ty == 1 {
                        continue;
                    }

                    let pos = IVec3::new(x, y, z);

                    if ty == 4 {
                        stats.moved_water_units += transport_water(next_grid, n, idx, pos, p);
                    } else {
                        stats.moved_solids += transport_solid(next_grid, n, idx, pos, p);
                    }
                }
            }
        }

        // 6) Rebuild SVO
        let out_svo = Svo::from_dense_grid(n, self.requested_size, &workspace.next);
        (out_svo, stats)
    }

    #[inline]
    fn walk_leaves(
        &self,
        node_idx: u32,
        x0: u32,
        y0: u32,
        z0: u32,
        size: u32,
        f: &mut impl FnMut(u32, u32, u32, u32, u16),
    ) {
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
                let child_idx = self.children[child_ptr as usize];

                let nx0 = x0 + if (oct & 1) != 0 { h } else { 0 };
                let ny0 = y0 + if (oct & 2) != 0 { h } else { 0 };
                let nz0 = z0 + if (oct & 4) != 0 { h } else { 0 };

                self.walk_leaves(child_idx, nx0, ny0, nz0, h, f);
            }
        }
    }

    pub fn from_dense_grid(padded_size: u32, requested_size: u32, grid: &[u16]) -> Svo {
        let mut svo = Svo {
            nodes: Vec::with_capacity(1024),
            children: Vec::with_capacity(1024),
            root: None,
            padded_size,
            requested_size,
        };
        if padded_size == 0 {
            return svo;
        }

        let root = build_node_dense_opt(&mut svo, grid, 0, 0, 0, padded_size);
        svo.root = root;
        svo
    }
}

/* ==================== Optimized SVO Builder ==================== */

fn build_node_dense_opt(
    svo: &mut Svo,
    grid: &[u16],
    x0: u32,
    y0: u32,
    z0: u32,
    size: u32,
) -> Option<u32> {
    let n = svo.padded_size;

    // Leaf check
    if size == 1 {
        // Safe indexing
        let idx_grid = (x0 + n * (y0 + n * z0)) as usize;
        let v = grid[idx_grid];
        if ca16::is_air(v) {
            return None;
        }
        let node_idx = svo.nodes.len() as u32;
        svo.nodes.push(Node {
            first_child: 0,
            tag: 1,
            child_mask: 0,
            value: v,
        });
        return Some(node_idx);
    }

    // Homogeneity check
    if let Some(v0) = check_uniformity(grid, x0, y0, z0, size, n) {
        let node_idx = svo.nodes.len() as u32;
        svo.nodes.push(Node {
            first_child: 0,
            tag: 1,
            child_mask: 0,
            value: v0,
        });
        return Some(node_idx);
    }

    let h = size >> 1;
    let mut child_mask: u8 = 0;

    let mut child_indices = [0u32; 8];
    let mut count = 0usize;

    for oct in 0..8 {
        let nx0 = x0 + if (oct & 1) != 0 { h } else { 0 };
        let ny0 = y0 + if (oct & 2) != 0 { h } else { 0 };
        let nz0 = z0 + if (oct & 4) != 0 { h } else { 0 };

        if let Some(ci) = build_node_dense_opt(svo, grid, nx0, ny0, nz0, h) {
            child_mask |= 1 << oct;
            child_indices[count] = ci;
            count += 1;
        }
    }

    if child_mask == 0 {
        return None;
    }

    let first_child = svo.children.len() as u32;
    svo.children.extend_from_slice(&child_indices[0..count]);

    let idx = svo.nodes.len() as u32;
    svo.nodes.push(Node {
        first_child,
        tag: 2,
        child_mask,
        value: 0,
    });

    Some(idx)
}

#[inline(always)]
fn check_uniformity(grid: &[u16], x0: u32, y0: u32, z0: u32, size: u32, n: u32) -> Option<u16> {
    let stride_y = n as usize;
    let stride_z = (n * n) as usize;

    let start_idx = (x0 as usize) + (y0 as usize) * stride_y + (z0 as usize) * stride_z;
    let v0 = grid[start_idx];

    if ca16::is_air(v0) {
        for dz in 0..size as usize {
            let z_off = start_idx + dz * stride_z;
            for dy in 0..size as usize {
                let y_off = z_off + dy * stride_y;
                for dx in 0..size as usize {
                    if !ca16::is_air(grid[y_off + dx]) {
                        return None;
                    }
                }
            }
        }
        return None; // All air -> no node
    }

    for dz in 0..size as usize {
        let z_off = start_idx + dz * stride_z;
        for dy in 0..size as usize {
            let y_off = z_off + dy * stride_y;
            for dx in 0..size as usize {
                if grid[y_off + dx] != v0 {
                    return None;
                }
            }
        }
    }
    Some(v0)
}

/* ==================== Inlined Logic (Devirtualized) ==================== */

#[inline(always)]
fn splitmix32(mut x: u32) -> u32 {
    x = x.wrapping_add(0x9E3779B9);
    let mut z = x;
    z = (z ^ (z >> 16)).wrapping_mul(0x85EBCA6B);
    z = (z ^ (z >> 13)).wrapping_mul(0xC2B2AE35);
    z ^ (z >> 16)
}

#[inline(always)]
fn update_stone(payload: u16, below_qty: u16, plane_sum: u32) -> u16 {
    let mut q = ca16::qty(payload) as i32;
    if below_qty == 0 {
        q -= 12;
    } else if plane_sum >= 1200 {
        q += 6;
    } else {
        q += 1;
    }
    if q < 0 {
        q = 0;
    } else if q > 511 {
        q = 511;
    }
    ca16::with_qty(payload, q as u16)
}

#[inline(always)]
fn update_dirt(payload: u16, below_qty: u16, plane_sum: u32, above_qty: u16, grass_n4: u8) -> u16 {
    let mut q = ca16::qty(payload) as i32;
    let mut st = ca16::subtype(payload);

    if below_qty == 0 {
        q -= 8;
    } else if plane_sum >= 800 {
        q += 6;
    } else {
        q += 2;
    }

    if grass_n4 >= 1 && above_qty == 0 {
        st |= 1;
    } else if grass_n4 == 0 {
        st &= !1;
    }

    if q < 0 {
        q = 0;
    } else if q > 511 {
        q = 511;
    }
    let out = ca16::with_qty(payload, q as u16);
    ca16::with_subtype(out, st)
}

#[inline(always)]
fn update_grass(
    pos_hash_input: u32,
    payload: u16,
    below_qty: u16,
    above_qty: u16,
    grass_n4: u8,
) -> u16 {
    let mut q = ca16::qty(payload) as i32;

    if below_qty == 0 {
        q -= 14;
    } else {
        if above_qty == 0 && grass_n4 >= 1 {
            q += 10;
        }
        if grass_n4 == 0 && (splitmix32(pos_hash_input) & 3) == 0 {
            q -= 6;
        }
    }

    if q < 0 {
        q = 0;
    } else if q > 511 {
        q = 511;
    }
    ca16::with_qty(payload, q as u16)
}

/* ==================== Transport Logic ==================== */

#[inline]
fn transport_solid(grid: &mut [u16], n: u32, idx: usize, pos: IVec3, p: u16) -> u32 {
    let stride_y = n as usize;
    // 1. Fall Down
    if pos.y > 0 {
        let down_idx = idx - stride_y;
        if ca16::is_air(grid[down_idx]) {
            grid[down_idx] = p;
            grid[idx] = 0; // Air
            return 1;
        }
    } else {
        return 0;
    }

    // 2. Slide
    let hash = splitmix32(idx as u32);
    let rot = (hash & 3) as usize;
    let dirs_x = [1, -1, 0, 0];
    let dirs_z = [0, 0, 1, -1];

    let ni = n as i32;

    for k in 0..4 {
        let i = (k + rot) & 3;
        let dx = dirs_x[i];
        let dz = dirs_z[i];

        let nx = pos.x + dx;
        let nz = pos.z + dz;

        if nx < 0 || nx >= ni || nz < 0 || nz >= ni {
            continue;
        }

        let stride_z = (n * n) as isize;
        let offset = -(stride_y as isize) + (dx as isize) + (dz as isize * stride_z);
        let dest_idx = (idx as isize + offset) as usize;

        if ca16::is_air(grid[dest_idx]) {
            grid[dest_idx] = p;
            grid[idx] = 0;
            return 1;
        }
    }
    0
}

#[inline]
fn transport_water(grid: &mut [u16], n: u32, idx: usize, pos: IVec3, p: u16) -> u32 {
    let mut moved_units = 0;
    let mut q = ca16::qty(p) as i32;
    let subtype = ca16::subtype(p);

    if q <= 0 {
        return 0;
    }

    let stride_y = n as usize;

    // 1. Vertical
    if pos.y > 0 {
        let down_idx = idx - stride_y;
        let target_p = grid[down_idx];
        let target_ty = ca16::ty_raw(target_p);

        if target_ty == 0 || target_ty == 4 {
            let bq = if target_ty == 0 {
                0
            } else {
                ca16::qty(target_p) as i32
            };
            let cap = 511 - bq;

            if cap > 0 {
                let moved = q.min(cap);
                if moved > 0 {
                    q -= moved;

                    if q > 0 {
                        // ERROR FIX: Use ca16::CellType explicitly
                        grid[idx] = ca16::pack(ca16::CellType::Water, subtype, q as u16);
                    } else {
                        grid[idx] = 0;
                    }

                    let target_st = if target_ty == 0 {
                        subtype
                    } else {
                        ca16::subtype(target_p)
                    };
                    grid[down_idx] =
                        ca16::pack(ca16::CellType::Water, target_st, (bq + moved) as u16);

                    return moved as u32;
                }
            }
        }
    }

    // 2. Lateral
    if q <= 0 {
        return moved_units;
    }

    let mut n_indices = [0usize; 4];
    let mut n_qtys = [0i32; 4];
    let mut n_is_air = [false; 4];
    let mut count = 0;

    let mut total_mass = q;
    let mut participants = 1;

    let ni = n as i32;
    let stride_z = (n * n) as isize;

    // Check neighbors safely
    // +X
    if pos.x < ni - 1 {
        let tidx = idx + 1;
        let tp = grid[tidx];
        let tty = ca16::ty_raw(tp);
        if tty == 0 {
            n_indices[count] = tidx;
            n_qtys[count] = 0;
            n_is_air[count] = true;
            count += 1;
            participants += 1;
        } else if tty == 4 {
            let tq = ca16::qty(tp) as i32;
            if tq < 511 {
                n_indices[count] = tidx;
                n_qtys[count] = tq;
                n_is_air[count] = false;
                count += 1;
                participants += 1;
                total_mass += tq;
            }
        }
    }
    // -X
    if pos.x > 0 {
        let tidx = idx - 1;
        let tp = grid[tidx];
        let tty = ca16::ty_raw(tp);
        if tty == 0 {
            n_indices[count] = tidx;
            n_qtys[count] = 0;
            n_is_air[count] = true;
            count += 1;
            participants += 1;
        } else if tty == 4 {
            let tq = ca16::qty(tp) as i32;
            if tq < 511 {
                n_indices[count] = tidx;
                n_qtys[count] = tq;
                n_is_air[count] = false;
                count += 1;
                participants += 1;
                total_mass += tq;
            }
        }
    }
    // +Z
    if pos.z < ni - 1 {
        let tidx = (idx as isize + stride_z) as usize;
        let tp = grid[tidx];
        let tty = ca16::ty_raw(tp);
        if tty == 0 {
            n_indices[count] = tidx;
            n_qtys[count] = 0;
            n_is_air[count] = true;
            count += 1;
            participants += 1;
        } else if tty == 4 {
            let tq = ca16::qty(tp) as i32;
            if tq < 511 {
                n_indices[count] = tidx;
                n_qtys[count] = tq;
                n_is_air[count] = false;
                count += 1;
                participants += 1;
                total_mass += tq;
            }
        }
    }
    // -Z
    if pos.z > 0 {
        let tidx = (idx as isize - stride_z) as usize;
        let tp = grid[tidx];
        let tty = ca16::ty_raw(tp);
        if tty == 0 {
            n_indices[count] = tidx;
            n_qtys[count] = 0;
            n_is_air[count] = true;
            count += 1;
            participants += 1;
        } else if tty == 4 {
            let tq = ca16::qty(tp) as i32;
            if tq < 511 {
                n_indices[count] = tidx;
                n_qtys[count] = tq;
                n_is_air[count] = false;
                count += 1;
                participants += 1;
                total_mass += tq;
            }
        }
    }

    if count == 0 {
        return moved_units;
    }

    let average = total_mass / participants;
    if q <= average {
        return moved_units;
    }

    let hash = splitmix32(idx as u32);
    let start_offset = (hash as usize) % count;

    for i in 0..count {
        if q <= 0 {
            break;
        }
        let idx_in_list = (start_offset + i) % count;

        let nidx = n_indices[idx_in_list];
        let nq = n_qtys[idx_in_list];
        let is_air = n_is_air[idx_in_list];

        if nq >= average {
            continue;
        }

        let wanted = average - nq;
        let cap = 511 - nq;
        let move_amt = wanted.min(cap).min(q);

        if move_amt > 0 {
            q -= move_amt;
            moved_units += move_amt as u32;

            let target_st = if is_air {
                subtype
            } else {
                ca16::subtype(grid[nidx])
            };
            grid[nidx] = ca16::pack(ca16::CellType::Water, target_st, (nq + move_amt) as u16);
        }
    }

    if q > 0 {
        grid[idx] = ca16::pack(ca16::CellType::Water, subtype, q as u16);
    } else {
        grid[idx] = 0;
    }

    moved_units
}

