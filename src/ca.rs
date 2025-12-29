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
            if n == 0 { return (self.clone(), StepStats::default()); }

            // 1-3) Preparation & Reconstruction (Same as before)
            workspace.ensure_size(n as usize);
            let cur = &mut workspace.current;
            let mut min_b = IVec3::splat(n as i32);
            let mut max_b = IVec3::splat(-1);
            let mut has_content = false;

            if let Some(root) = self.root {
                self.walk_leaves(root, 0, 0, 0, n, &mut |x0, y0, z0, sz, v| {
                    if ca16::is_air(v) { return; }
                    has_content = true;
                    min_b.x = min_b.x.min(x0 as i32); min_b.y = min_b.y.min(y0 as i32); min_b.z = min_b.z.min(z0 as i32);
                    max_b.x = max_b.x.max((x0 + sz) as i32); max_b.y = max_b.y.max((y0 + sz) as i32); max_b.z = max_b.z.max((z0 + sz) as i32);
                    
                    let stride_y = n as usize;
                    let stride_z = (n * n) as usize;
                    let base_idx = x0 as usize + y0 as usize * stride_y + z0 as usize * stride_z;
                    for dz in 0..sz as usize {
                        let z_offset = base_idx + dz * stride_z;
                        for dy in 0..sz as usize {
                            let y_offset = z_offset + dy * stride_y;
                            for dx in 0..sz as usize {
                                cur[y_offset + dx] = v;
                            }
                        }
                    }
                });
            }

            if !has_content { return (self.clone(), StepStats::default()); }

            let b_min = (min_b - IVec3::ONE).max(IVec3::ZERO);
            let b_max = (max_b + IVec3::ONE).min(IVec3::splat(n as i32 - 1));

            workspace.next.copy_from_slice(cur);
            let next_grid = &mut workspace.next;

            let n_usize = n as usize;
            let stride_y = n_usize;
            let stride_z = n_usize * n_usize;
            let mut stats = StepStats::default();

            // 4) Local Rules Pass (Using 3x3 Neighborhood)
            let s_yp1 = stride_y as isize;
            let s_ym1 = -(stride_y as isize);
            let s_zp1 = stride_z as isize;
            
            // Pre-compute horizontal neighbor offsets (8 neighbors)
            // dx: -1, 0, 1 | dz: -1, 0, 1
            let mut neigh_offsets = [0isize; 8];
            let mut k = 0;
            for dz in -1..=1 {
                for dx in -1..=1 {
                    if dx == 0 && dz == 0 { continue; }
                    neigh_offsets[k] = dx + (dz * s_zp1);
                    k += 1;
                }
            }

            for z in b_min.z..=b_max.z {
                let z_idx = (z as usize) * stride_z;
                for y in b_min.y..=b_max.y {
                    let y_idx = (y as usize) * stride_y;
                    let row_start = z_idx + y_idx;

                    for x in b_min.x..=b_max.x {
                        let idx = row_start + (x as usize);
                        let p = cur[idx];

                        if ca16::is_air(p) { continue; }
                        let ty = ca16::ty_raw(p);

                        // Skip costly checks for Water (4) as it doesn't use update_* functions
                        if ty != 4 {
                            let mut grass_neighbors = 0u8;
                            let mut sum_qty_plane = 0u32;
                            
                            // Check 8 neighbors in the plane
                            // Careful with bounds at edges of chunk
                            let x_ok_min = x > 0;
                            let x_ok_max = x < n as i32 - 1;
                            let z_ok_min = z > 0;
                            let z_ok_max = z < n as i32 - 1;

                            // Unroll the loop manually or check bounds flags?
                            // For speed in Rust, simple coordinate logic is often fine.
                            
                            // Iterate -1..=1 for dz, dx
                            for dz in -1..=1 {
                                if dz == -1 && !z_ok_min { continue; }
                                if dz == 1 && !z_ok_max { continue; }
                                
                                let z_off_local = (dz as isize) * (stride_z as isize);
                                
                                for dx in -1..=1 {
                                    if dx == -1 && !x_ok_min { continue; }
                                    if dx == 1 && !x_ok_max { continue; }
                                    if dx == 0 && dz == 0 { continue; }

                                    let n_idx = (idx as isize + dx as isize + z_off_local) as usize;
                                    let np = cur[n_idx];
                                    
                                    if !ca16::is_air(np) {
                                        sum_qty_plane += ca16::qty(np) as u32;
                                        if ca16::ty_raw(np) == 3 {
                                            grass_neighbors += 1;
                                        }
                                    }
                                }
                            }

                            let p_up = if y < n as i32 - 1 { cur[idx + stride_y] } else { 0 };
                            let above_qty = ca16::qty(p_up);
                            let p_down = if y > 0 { cur[idx - stride_y] } else { 0 };
                            let below_qty = ca16::qty(p_down);

                            let new_p = match ty {
                                1 => update_stone(p, below_qty, sum_qty_plane),
                                2 => update_dirt(p, below_qty, sum_qty_plane, above_qty, grass_neighbors),
                                3 => update_grass(idx as u32, p, below_qty, above_qty, grass_neighbors),
                                _ => p,
                            };

                            if new_p != p {
                                next_grid[idx] = new_p;
                                stats.changed_cells += 1;
                            }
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

                        if ca16::is_air(p) { continue; }
                        let ty = ca16::ty_raw(p);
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
fn update_stone(payload: u16, _below_qty: u16, _plane_sum: u32) -> u16 {
    payload
}

#[inline(always)]
fn update_dirt(
    payload: u16, 
    _below_qty: u16, 
    _plane_sum: u32, 
    _above_qty: u16, 
    _grass_n4: u8
) -> u16 {
    payload
}

#[inline(always)]
fn update_grass(
    _pos_hash: u32,
    payload: u16,
    _below_qty: u16,
    _above_qty: u16,
    _grass_n4: u8,
) -> u16 {
    payload
}

/* ==================== Transport Logic ==================== */
#[inline]
fn transport_solid(grid: &mut [u16], n: u32, idx: usize, pos: IVec3, p: u16) -> u32 {
    let stride_y = n as usize;

    // 1. Fall Down (Gravity) - Priority #1
    if pos.y > 0 {
        let down_idx = idx - stride_y;
        let target = grid[down_idx];
        let target_ty = ca16::ty_raw(target); 

        if target_ty == 0 {
            grid[down_idx] = p;
            grid[idx] = 0;
            return 1;
        } else if target_ty == 4 {
            // Swap with water
            grid[down_idx] = p;
            grid[idx] = target; 
            return 1;
        }
    } else {
        return 0; // Hit floor
    }

    // 2. Slide / Topple (3x3 Neighborhood)
    // Check all 8 surrounding spots one level down
    let hash = splitmix32(idx as u32);
    let rot = (hash & 7) as usize; // Modulo 8

    // 8 Directions: N, S, E, W, NE, NW, SE, SW
    let dirs_x = [1, -1, 0, 0,  1, -1,  1, -1];
    let dirs_z = [0, 0, 1, -1,  1,  1, -1, -1];

    let ni = n as i32;
    let stride_z = (n * n) as isize;

    for k in 0..8 {
        let i = (k + rot) & 7;
        let dx = dirs_x[i];
        let dz = dirs_z[i];

        let nx = pos.x + dx;
        let nz = pos.z + dz;

        // Bounds check
        if nx < 0 || nx >= ni || nz < 0 || nz >= ni { continue; }

        // Offset = Down 1 + Direction Offset
        let offset = -(stride_y as isize) + (dx as isize) + (dz as isize * stride_z);
        let dest_idx = (idx as isize + offset) as usize;

        let target = grid[dest_idx];
        let target_ty = ca16::ty_raw(target);

        if target_ty == 0 {
            grid[dest_idx] = p;
            grid[idx] = 0;
            return 1;
        } else if target_ty == 4 {
            grid[dest_idx] = p;
            grid[idx] = target;
            return 1;
        }
    }
    0
}

#[inline]
fn transport_water(grid: &mut [u16], n: u32, idx: usize, pos: IVec3, p: u16) -> u32 {
    let mut q = ca16::qty(p) as i32;
    if q <= 0 { return 0; }
    
    let initial_q = q;
    let subtype = ca16::subtype(p);
    let stride_y = n as usize;
    let stride_z = (n * n) as usize;

    // --- 1. Vertical Flow ---
    if pos.y > 0 {
        let down_idx = idx - stride_y;
        let target_p = grid[down_idx];
        let target_ty = ca16::ty_raw(target_p);

        if target_ty == 0 || target_ty == 4 {
            let bq = if target_ty == 0 { 0 } else { ca16::qty(target_p) as i32 };
            let cap = 511 - bq;
            if cap > 0 {
                let move_amt = q.min(cap);
                q -= move_amt;
                let target_st = if target_ty == 0 { subtype } else { ca16::subtype(target_p) };
                grid[down_idx] = ca16::pack(ca16::CellType::Water, target_st, (bq + move_amt) as u16);
                
                if q <= 0 {
                    grid[idx] = 0;
                    return (initial_q - q) as u32;
                }
            }
        }
    }

    // --- 2. Diagonal Flow (3x3 Neighborhood) ---
    // Try to slide down into any of the 8 neighbors below
    if pos.y > 0 && q > 0 {
        let hash = splitmix32(idx as u32);
        let rot = (hash & 7) as usize;
        let dirs_x = [1, -1, 0, 0,  1, -1,  1, -1];
        let dirs_z = [0, 0, 1, -1,  1,  1, -1, -1];
        let ni = n as i32;

        for k in 0..8 {
            if q <= 0 { break; }
            let i = (k + rot) & 7;
            
            let nx = pos.x + dirs_x[i];
            let nz = pos.z + dirs_z[i];

            if nx < 0 || nx >= ni || nz < 0 || nz >= ni { continue; }

            let dir_offset = (dirs_x[i] as isize) + (dirs_z[i] as isize * stride_z as isize);
            let diag_idx = (idx as isize - stride_y as isize + dir_offset) as usize;

            let target_p = grid[diag_idx];
            let target_ty = ca16::ty_raw(target_p);

            if target_ty == 0 || target_ty == 4 {
                let bq = if target_ty == 0 { 0 } else { ca16::qty(target_p) as i32 };
                let cap = 511 - bq;
                if cap > 0 {
                    let move_amt = q.min(cap);
                    q -= move_amt;
                    let target_st = if target_ty == 0 { subtype } else { ca16::subtype(target_p) };
                    grid[diag_idx] = ca16::pack(ca16::CellType::Water, target_st, (bq + move_amt) as u16);
                }
            }
        }
    }

    // --- 3. Lateral Equalization (3x3 Neighborhood) ---
    // Spread to any of the 8 neighbors on the same level
    if q > 0 {
        let ni = n as i32;
        let stride_z_isize = stride_z as isize;
        
        let mut n_indices = [0usize; 8];
        let mut n_qtys = [0i32; 8];
        let mut n_is_air = [false; 8];
        let mut count = 0;
        let mut total_mass = q;
        let mut participants = 1;

        // Helper for 8 directions
        let offsets = [
            1, -1, stride_z_isize, -stride_z_isize, // Cardinals
            1 + stride_z_isize, 1 - stride_z_isize, -1 + stride_z_isize, -1 - stride_z_isize // Diagonals
        ];

        // Bounds Check Helper (since offsets are relative, we need coordinate checks)
        let check_coords = [
            (pos.x < ni - 1), (pos.x > 0), (pos.z < ni - 1), (pos.z > 0),
            (pos.x < ni - 1 && pos.z < ni - 1), (pos.x < ni - 1 && pos.z > 0),
            (pos.x > 0 && pos.z < ni - 1),      (pos.x > 0 && pos.z > 0)
        ];

        for i in 0..8 {
            if !check_coords[i] { continue; }
            
            let off = offsets[i];
            let tidx = (idx as isize + off) as usize;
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

        if count > 0 {
            let average = total_mass / participants;
            if q > average {
                let hash = splitmix32(idx as u32);
                let start_offset = (hash as usize) % count;

                for i in 0..count {
                    if q <= average { break; }
                    let idx_in_list = (start_offset + i) % count;
                    let nidx = n_indices[idx_in_list];
                    let nq = n_qtys[idx_in_list];
                    let is_air = n_is_air[idx_in_list];

                    if nq < average {
                        let wanted = average - nq;
                        let my_excess = q - average;
                        let cap = 511 - nq;
                        let move_amt = wanted.min(cap).min(my_excess);
                        
                        if move_amt > 0 {
                            q -= move_amt;
                            let target_st = if is_air { subtype } else { ca16::subtype(grid[nidx]) };
                            grid[nidx] = ca16::pack(ca16::CellType::Water, target_st, (nq + move_amt) as u16);
                        }
                    }
                }
            }
        }
    }

    if q > 0 {
        grid[idx] = ca16::pack(ca16::CellType::Water, subtype, q as u16);
    } else {
        grid[idx] = 0;
    }

    (initial_q - q) as u32
}