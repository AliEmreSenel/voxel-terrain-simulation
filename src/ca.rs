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
        Veget = 3,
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
    pub fn subtype(v: u16) -> u16 {
        (v >> SUBTYPE_SHIFT) & SUBTYPE_MASK
    }

    #[inline(always)]
    pub fn qty(v: u16) -> u16 {
        v & QTY_MASK
    }

    #[inline(always)]
    pub fn is_air(v: u16) -> bool {
        (v >> TYPE_SHIFT) == 0
    }

    /// Helper for the macro to pack using raw u16 type IDs
    #[inline(always)]
    pub fn pack_raw(ty: u16, subtype: u16, qty: u16) -> u16 {
        ((ty & TYPE_MASK) << TYPE_SHIFT) | 
        ((subtype & SUBTYPE_MASK) << SUBTYPE_SHIFT) | 
        (qty & QTY_MASK)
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

        workspace.ensure_size(n as usize);
        let cur = &mut workspace.current;
        let mut min_b = IVec3::splat(n as i32);
        let mut max_b = IVec3::splat(-1);
        let mut has_content = false;

        if let Some(root) = self.root {
            self.walk_leaves(root, 0, 0, 0, n, &mut |x0, y0, z0, sz, v| {
                if ca16::is_air(v) { return; }
                has_content = true;
                // Track active bounds
                min_b.x = min_b.x.min(x0 as i32); min_b.y = min_b.y.min(y0 as i32); min_b.z = min_b.z.min(z0 as i32);
                max_b.x = max_b.x.max((x0 + sz) as i32); max_b.y = max_b.y.max((y0 + sz) as i32); max_b.z = max_b.z.max((z0 + sz) as i32);
                
                // Fill dense grid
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

        // Copy current state to 'next' buffer (Physics still uses double-buffering)
        workspace.next.copy_from_slice(cur);

        let n_usize = n as usize;
        let stride_y = n_usize;
        let stride_z = n_usize * n_usize;
        let mut stats = StepStats::default();

        let scheduler = &mut workspace.scheduler;

        // [INIT] If T=0, schedule ALL non-air blocks for an update
        if scheduler.current_tick == 0 {
            for (idx, &val) in workspace.current.iter().enumerate() {
                if !ca16::is_air(val) {
                    scheduler.schedule(idx, 0);
                }
            }
        }

        // [PROCESS] Pop the batch for this tick
        if let Some(batch) = scheduler.pop_batch() {
            // Define boundary rock (Stone, Age 0) for edge handling
            let boundary_rock = ca16::pack(ca16::CellType::Stone, 0, 0);

            for idx in batch {
                // Read strictly from 'next' (which is a copy of cur at start) or 'current'.
                // For Event Systems, inplace modification on 'workspace.next' is common, 
                // but let's stick to reading 'cur' and writing 'next' to keep physics consistent.
                let p = workspace.next[idx]; 
                
                if ca16::is_air(p) { continue; }
                let ty = ca16::ty_raw(p);

                // Skip Water for rules (Physics handles it)
                if ty == 4 { continue; }

                // Decode position from index (needed for boundary checks)
                let z = (idx / stride_z) as i32;
                let rem = idx % stride_z;
                let y = (rem / stride_y) as i32;
                let x = (rem % stride_y) as i32;

                // --- GATHER NEIGHBORS ---
                let mut neighs = [0u16; 26];
                let mut k = 0;

                for dy in -1..=1 {
                    // [FIX 3] Boundary Condition: World Edges are STONE, not AIR.
                    // This prevents the "Square Dirt" bug where corners erode instantly.
                    if (dy == -1 && y == 0) || (dy == 1 && y == n as i32 - 1) {
                        let val = if dy == 1 { 0 } else { boundary_rock }; // Top is Air, Bottom is Bedrock
                        for _ in 0..9 { neighs[k] = val; k += 1; }
                        continue;
                    }
                    let y_offset = (dy as isize) * (stride_y as isize);

                    for dz in -1..=1 {
                        if (dz == -1 && z == 0) || (dz == 1 && z == n as i32 - 1) {
                            for _ in 0..3 { neighs[k] = boundary_rock; k += 1; } // Sides are Bedrock
                            continue;
                        }
                        let z_offset = (dz as isize) * (stride_z as isize);

                        for dx in -1..=1 {
                            if dx == 0 && dy == 0 && dz == 0 { continue; }

                            if (dx == -1 && x == 0) || (dx == 1 && x == n as i32 - 1) {
                                neighs[k] = boundary_rock; // Sides are Bedrock
                            } else {
                                let off = dx as isize + y_offset + z_offset;
                                neighs[k] = workspace.next[(idx as isize + off) as usize];
                            }
                            k += 1;
                        }
                    }
                }

                // --- CHECK RULES ---
                if let Some(res) = check_rules(p, &neighs) {
                    if res.new_val != p {
                        // 1. Apply Change
                        workspace.next[idx] = res.new_val;
                        stats.changed_cells += 1;

                        // 2. Schedule Future Update (Chain Reaction)
                        // If the rule has a delay, we schedule "self" to check again later.
                        if res.delay > 0 {
                            scheduler.schedule(idx, res.delay);
                        }

                        // 3. Wake Neighbors
                        // Any neighbor might need to react to this change.
                        // We must calculate neighbor indices manually here.
                        for dy in -1..=1 {
                            if y + dy < 0 || y + dy >= n as i32 { continue; }
                            for dz in -1..=1 {
                                if z + dz < 0 || z + dz >= n as i32 { continue; }
                                for dx in -1..=1 {
                                    if x + dx < 0 || x + dx >= n as i32 { continue; }
                                    if dx == 0 && dy == 0 && dz == 0 { continue; }
                                    
                                    let n_idx = ((x + dx) as isize 
                                        + (y + dy) as isize * stride_y as isize 
                                        + (z + dz) as isize * stride_z as isize) as usize;
                                    
                                    scheduler.wake_neighbor(n_idx);
                                }
                            }
                        }
                    }
                }
            }
        }

        // =========================================================================================
        // 3. Physics Transport (Continuous Pass)
        // =========================================================================================
        // Note: Physics runs every frame for liquid handling. 
        // Ideally, physics movements should ALSO trigger 'wake_neighbor', 
        // but for performance, we keep it separate for now.

        let b_min = (min_b - IVec3::ONE).max(IVec3::ZERO);
        let b_max = (max_b + IVec3::ONE).min(IVec3::splat(n as i32 - 1));
        const WATER_FLOW_SPEED: usize = 4;

        for sub_step in 0..WATER_FLOW_SPEED {
            for y in b_min.y..=b_max.y {
                let y_idx = (y as usize) * stride_y;
                let below_offset = -(stride_y as isize);

                for z in b_min.z..=b_max.z {
                    let z_idx = (z as usize) * stride_z;
                    let row_start = z_idx + y_idx;
                    for x in b_min.x..=b_max.x {
                        let idx = row_start + (x as usize);
                        let p = workspace.next[idx]; 

                        if ca16::is_air(p) { continue; }
                        let ty = ca16::ty_raw(p);
                        let pos = IVec3::new(x, y, z);

                        if sub_step == 0 {
                            if ty == 4 {
                                stats.moved_water_units += transport_water(&mut workspace.next, n, idx, pos, p);
                            } else {
                                stats.moved_solids += transport_solid(&mut workspace.next, n, idx, pos, p);
                            }
                        } else {
                            if ty == 4 {
                                let is_grounded = if y > 0 {
                                    let p_below = workspace.next[(idx as isize + below_offset) as usize];
                                    !ca16::is_air(p_below) && ca16::ty_raw(p_below) != 4 
                                } else { true };

                                if is_grounded {
                                    stats.moved_water_units += transport_water(&mut workspace.next, n, idx, pos, p);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 4. Rebuild SVO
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

/// A view into the 3x3x3 neighborhood (26 neighbors).
pub struct NeighborView<'a> {
    pub neighbors: &'a [u16; 26], 
}

impl<'a> NeighborView<'a> {
    /// Count neighbors of a specific material type (ignoring state/age)
    #[inline(always)]
    pub fn count_type(&self, ty_id: u16) -> usize {
        self.neighbors.iter()
            .filter(|&&v| ca16::ty_raw(v) == ty_id)
            .count()
    }

    /// Count how many neighbors are strictly ABOVE the current cell
    #[inline(always)]
    pub fn count_above(&self, ty_id: u16) -> usize {
        // Based on the iteration order in step_terrain:
        // k=0..8 (Below), k=9..16 (Same), k=17..25 (Above)
        self.neighbors[17..26].iter()
            .filter(|&&v| ca16::ty_raw(v) == ty_id)
            .count()
    }

    /// Count how many neighbors are on the SAME HEIGHT (adjacent horizontally)
    #[inline(always)]
    pub fn count_same_height(&self, ty_id: u16) -> usize {
        // Based on iteration order: k=0..9 (Below), k=9..17 (Same), k=17..26 (Above)
        // Note: Ranges in Rust [a..b] are exclusive at the end, so 9..17 covers indices 9 through 16.
        self.neighbors[9..17].iter()
            .filter(|&&v| ca16::ty_raw(v) == ty_id)
            .count()
    }
    
    /// Count neighbors of a specific type AND state (subtype)
    #[inline(always)]
    pub fn count_state(&self, ty_id: u16, state: u16) -> usize {
        self.neighbors.iter()
            .filter(|&&v| ca16::ty_raw(v) == ty_id && ca16::subtype(v) == state)
            .count()
    }
}

#[macro_export]
macro_rules! define_automata {
    (
        types { $($ty_name:ident = $ty_val:expr),* $(,)? }
        rules($neigh_var:ident) { 
            // FIX: Wrapped 'if $cond:expr' in $(...)? to make it optional
            $($from_ty:ident $(($from_st:pat))? -> $to_ty:ident $(($to_st:expr))? $(after $delay:literal)? $(if $cond:expr)?;)* }
    ) => {
        $( const $ty_name: u16 = $ty_val; )*

        #[derive(Clone, Copy, Debug)]
        pub struct RuleResult {
            pub new_val: u16,
            pub delay: u32,
        }

        #[inline(always)]
        pub fn check_rules(current: u16, neighbors_raw: &[u16; 26]) -> Option<RuleResult> {
            
            let ty = ca16::ty_raw(current);
            let state = ca16::subtype(current);
            let $neigh_var = NeighborView { neighbors: neighbors_raw };

            $(
                if ty == $from_ty {
                    // 1. Match Subtype (Optional pattern)
                    // If ($from_st) is missing, we match everything (true)
                    let state_match = true $( && matches!(state, $from_st) )?;
                    
                    if state_match {
                        // 2. Match Condition (Optional expr)
                        // FIX: If ($cond) is missing, default to true
                        if true $( && ($cond) )? {
                            
                            let target_st = 0 $(+ $to_st)?;
                            let delay = 0 $(+ $delay)?; // Default delay is 0
                            
                            return Some(RuleResult {
                                // Always reset age/qty to 0 for new state
                                new_val: ca16::pack_raw($to_ty, target_st, 0),
                                delay,
                            });
                        }
                    }
                }
            )*
            None
        }
    };
}

define_automata! {
    types {
        AIR = 0, STONE = 1, DIRT = 2, VEGET = 3, WATER = 4
    }
    rules(neighbors) {
        
        // =================================================================
        // 1. BIOSPHERE (Life Cycle)
        // =================================================================

        // RECOVERY: Old Soil exposed to Air eventually sprouts life
        DIRT(0) -> VEGET(0) after 300 if neighbors.count_above(AIR) > 0;

        // AGGRESSIVE ADAPTATION:
        // Grass touching water becomes Sand (Beach) quickly.
        VEGET(1) -> DIRT(2) after 20 if neighbors.count_same_height(WATER) > 0;

        // GROWTH: Decaying -> Land Grass (Air above)
        // Added check: Needs existing vegetation nearby to spread/grow
        VEGET(0) -> VEGET(1) after 50 if neighbors.count_type(VEGET) > 0 && neighbors.count_above(AIR) > 0;

        // GROWTH: Decaying -> Sea Grass (Water above)
        VEGET(0) -> VEGET(2) after 50 if neighbors.count_type(VEGET) > 0 && neighbors.count_above(WATER) > 0;

        // SPREAD: Shrub formation (Crowding check)
        VEGET(1) -> VEGET(3) after 200 if neighbors.count_type(VEGET) < 4;

        // --- MAINTENANCE (Immortality) ---
        // In the Event System, scheduling a self-update ("renew") effectively 
        // cancels any pending "Decay" event scheduled for later (T=500).
        // This keeps the plant alive as long as conditions are met.
        
        // Land Grass Renew
        VEGET(1) -> VEGET(1) after 400; 
        // Sea Grass Renew (Must have water above)
        VEGET(2) -> VEGET(2) after 400 if neighbors.count_above(WATER) > 0;
        // Shrub/Log/Leaf Renew
        VEGET(3) -> VEGET(3) after 400;
        VEGET(4) -> VEGET(4) after 400;
        VEGET(5) -> VEGET(5) after 400;

        // DECAY:
        // If Maintenance failed (didn't renew at 400), this hits at 500.
        VEGET(_) -> VEGET(0) after 500;
        
        // COMPOST: Dead plants become soil
        VEGET(0) -> DIRT(0) after 100;


        // =================================================================
        // 2. GEOLOGY (The Rock Loop)
        // =================================================================

        // WEATHERING: Stone erodes if exposed to Air OR Water
        // (Old rule had "&&" which is very strict, usually erosion is Air || Water. 
        // I kept the old logic strictness here, but usually it's ||).
        STONE(_) -> DIRT(0) after 400 if neighbors.count_above(AIR) > 0 && neighbors.count_type(WATER) > 0;

        // LITHIFICATION: Mud becomes Stone if buried
        DIRT(1) -> STONE(0) after 300 if neighbors.count_above(STONE) > 0 || neighbors.count_above(DIRT) > 0;


        // =================================================================
        // 3. CHAOTIC SEDIMENT (The Fix for Uniformity)
        // =================================================================

        // 1. GRAVEL CLUMPING: Sand -> Gravel if near Gravel
        DIRT(2) -> DIRT(3) after 100 if neighbors.count_state(DIRT, 3) > 2;

        // 2. SAND DEFENSE: Gravel -> Sand if surrounded by Sand
        DIRT(3) -> DIRT(2) after 100 if neighbors.count_state(DIRT, 2) > 4;

        // 3. SPONTANEOUS GRAVEL: Sand underwater rarely degrades
        DIRT(2) -> DIRT(3) after 450 if neighbors.count_above(WATER) > 0;

        // 4. MUD FORMATION: Soil -> Mud if under water
        DIRT(0) -> DIRT(1) after 50 if neighbors.count_above(WATER) > 0;

        // 5. MUD CLEANING: Mud -> Sand if near flowing water (many water neighbors)
        DIRT(1) -> DIRT(2) after 200 if neighbors.count_type(WATER) > 4;

        // 6. BEACH FORMATION: Soil -> Sand if touching water
        DIRT(0) -> DIRT(2) after 50 if neighbors.count_same_height(WATER) > 0;

        // 7. DRYING:
        // Mud -> Soil
        DIRT(1) -> DIRT(0) after 100 if neighbors.count_above(AIR) > 0;
        // Gravel -> Sand
        DIRT(3) -> DIRT(2) after 100 if neighbors.count_above(AIR) > 0;
    }
}