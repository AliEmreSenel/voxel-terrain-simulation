use glam::IVec3;

use crate::svo::EventScheduler;
use crate::svo::SimulationWorkspace;
use crate::svo::Svo;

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
        ((ty & TYPE_MASK) << TYPE_SHIFT)
            | ((subtype & SUBTYPE_MASK) << SUBTYPE_SHIFT)
            | (qty & QTY_MASK)
    }
}

/* ==================== Step stats ==================== */

#[derive(Clone, Copy, Debug, Default)]
pub struct StepStats {
    pub changed_cells: u32,
    pub moved_water_units: u32,
    pub scheduled_count: u32,
    pub total_non_air: u32,
}
/* ==================== Simulation Implementation ==================== */

impl Svo {
    pub fn step_terrain_with_stats(&self, workspace: &mut SimulationWorkspace) -> (Svo, StepStats) {
        let n = self.padded_size;
        if n == 0 {
            return (self.clone(), StepStats::default());
        }

        workspace.ensure_size(n as usize);

        let mut stats = StepStats::default();
        let mut total_volume = 0;

        // --- 1. Preparation & Reconstruction ---
        workspace.current.fill(0);

        let cur = &mut workspace.current;
        let mut min_b = IVec3::splat(n as i32);
        let mut max_b = IVec3::splat(-1);
        let mut has_content = false;

        let stride_y = n as usize;
        let stride_z = (n * n) as usize;

        if let Some(root) = self.root {
            self.walk_leaves(root, 0, 0, 0, n, &mut |x0, y0, z0, sz, v| {
                if ca16::is_air(v) {
                    return;
                }
                has_content = true;
                total_volume += (sz * sz * sz) as u32;

                min_b.x = min_b.x.min(x0 as i32);
                min_b.y = min_b.y.min(y0 as i32);
                min_b.z = min_b.z.min(z0 as i32);
                max_b.x = max_b.x.max((x0 + sz) as i32);
                max_b.y = max_b.y.max((y0 + sz) as i32);
                max_b.z = max_b.z.max((z0 + sz) as i32);

                let base_idx = x0 as usize + y0 as usize * stride_y + z0 as usize * stride_z;

                for dz in 0..sz as usize {
                    let z_offset = base_idx + dz * stride_z;
                    for dy in 0..sz as usize {
                        let row_start = z_offset + dy * stride_y;
                        cur[row_start..row_start + sz as usize].fill(v);
                    }
                }
            });
        }
        stats.total_non_air = total_volume;

        if !has_content {
            return (self.clone(), StepStats::default());
        }

        // Copy current to next state buffer
        workspace.next.copy_from_slice(cur);

        // --- DIRTY TRACKING INIT ---
        let mut dirty_min = IVec3::splat(n as i32);
        let mut dirty_max = IVec3::splat(-1);

        // --- 2. Event Processing ---
        let scheduler = &mut workspace.scheduler;

        // Initial population for T=0
        if scheduler.current_tick == 0 {
            for (idx, &val) in workspace.current.iter().enumerate() {
                if !ca16::is_air(val) {
                    scheduler.schedule(idx, 0);
                }
            }
        }

        if let Some(batch) = scheduler.pop_batch() {
            stats.scheduled_count = batch.len() as u32; // Approx, filtered below

            let ni = n as i32;
            let current_grid = &workspace.current;

            // Re-borrow to split mutable access
            let SimulationWorkspace {
                ref mut next,
                ref mut scheduler,
                ..
            } = workspace;

            for idx in batch {
                let p = next[idx]; // Use `next` to check current valid state

                if ca16::is_air(p) {
                    continue;
                }
                if ca16::ty_raw(p) == 4 {
                    continue;
                } // Water handled in transport

                // Decode Index
                let z = (idx / stride_z) as i32;
                let rem = idx % stride_z;
                let y = (rem / stride_y) as i32;
                let x = (rem % stride_y) as i32;

                // --- Optimized Neighbor Gathering ---
                let mut neighs = [0u16; 26];

                // Safety Optimization: Check if we are inside the volume (1..N-1)
                // If so, we can skip individual boundary checks.
                let is_safe_inner =
                    x > 0 && x < ni - 1 && y > 0 && y < ni - 1 && z > 0 && z < ni - 1;

                if is_safe_inner {
                    let mut n_ptr = 0;
                    for dy in -1..2 {
                        let y_off = idx as isize + (dy * stride_y as isize);
                        for dz in -1..2 {
                            let z_off = y_off + (dz * stride_z as isize);
                            for dx in -1..2 {
                                if dx == 0 && dy == 0 && dz == 0 {
                                    continue;
                                }
                                neighs[n_ptr] = current_grid[(z_off + dx) as usize];
                                n_ptr += 1;
                            }
                        }
                    }
                } else {
                    // Fallback for boundaries
                    let mut n_ptr = 0;
                    for dy in -1..2 {
                        let ny = y + dy as i32;
                        for dz in -1..2 {
                            let nz = z + dz as i32;
                            for dx in -1..2 {
                                if dx == 0 && dy == 0 && dz == 0 {
                                    continue;
                                }
                                let nx = x + dx as i32;
                                if nx >= 0 && nx < ni && ny >= 0 && ny < ni && nz >= 0 && nz < ni {
                                    let n_idx = (nx as usize)
                                        + (ny as usize * stride_y)
                                        + (nz as usize * stride_z);
                                    neighs[n_ptr] = current_grid[n_idx];
                                } else {
                                    neighs[n_ptr] = 0; // Out of bounds is AIR
                                }
                                n_ptr += 1;
                            }
                        }
                    }
                }

                // --- Rule Check ---
                if let Some(res) = check_rules(p, &neighs) {
                    if res.new_val != p {
                        next[idx] = res.new_val;
                        stats.changed_cells += 1;

                        dirty_min = dirty_min.min(IVec3::new(x, y, z));
                        dirty_max = dirty_max.max(IVec3::new(x, y, z));

                        if res.delay > 0 {
                            scheduler.schedule(idx, res.delay);
                        }

                        // Wake neighbors
                        wake_neighborhood(scheduler, n, x, y, z);
                    }
                }
            }
        }

        // --- 3. Physics Transport ---
        // OPTIMIZATION: Convert Inclusive Ranges to Exclusive by adding 1.
        // This removes the "RangeInclusive" iterator overhead.
        let b_min = (min_b - IVec3::ONE).max(IVec3::ZERO);
        let b_max = (max_b + IVec3::ONE).min(IVec3::splat(n as i32 - 1));

        // Exclusive upper bounds for iteration
        let start_x = b_min.x;
        let end_x = b_max.x + 1;
        let start_y = b_min.y;
        let end_y = b_max.y + 1;
        let start_z = b_min.z;
        let end_z = b_max.z + 1;

        const WATER_FLOW_SPEED: usize = 10;
        let below_idx_offset = -(stride_y as isize);

        let SimulationWorkspace {
            ref mut next,
            ref mut scheduler,
            ..
        } = workspace;

        for sub_step in 0..WATER_FLOW_SPEED {
            let forward = sub_step % 2 == 0;

            // OPTIMIZATION: Hoisted the 'forward' check outside the loops.
            // This prevents the CPU from mispredicting the branch 1000s of times per frame.
            if forward {
                for y in start_y..end_y {
                    let y_idx = (y as usize) * stride_y;
                    for z in start_z..end_z {
                        let z_idx = (z as usize) * stride_z;
                        let row_start = z_idx + y_idx;

                        // X is innermost for cache locality
                        for x in start_x..end_x {
                            let idx = row_start + (x as usize);
                            let p = next[idx];

                            if ca16::is_air(p) {
                                continue;
                            }

                            let ty = ca16::ty_raw(p);
                            let pos = IVec3::new(x, y, z);
                            let mut moved = 0;

                            if sub_step == 0 {
                                if ty == 4 {
                                    moved = transport_water(next, scheduler, n, idx, pos, p);
                                } else {
                                    moved = transport_solid(next, scheduler, n, idx, pos, p);
                                }
                            } else if ty == 4 {
                                // Grounded check optimization
                                let is_grounded = if y > 0 {
                                    let p_below = next[(idx as isize + below_idx_offset) as usize];
                                    !ca16::is_air(p_below) && ca16::ty_raw(p_below) != 4
                                } else {
                                    true
                                };

                                if is_grounded {
                                    moved = transport_water(next, scheduler, n, idx, pos, p);
                                }
                            }

                            if moved > 0 {
                                stats.moved_water_units += moved;
                                dirty_min = dirty_min.min(pos - IVec3::ONE);
                                dirty_max = dirty_max.max(pos + IVec3::ONE);
                            }
                        }
                    }
                }
            } else {
                // BACKWARD PASS: Using .rev() on standard Range is zero-cost
                for y in (start_y..end_y).rev() {
                    let y_idx = (y as usize) * stride_y;
                    for z in (start_z..end_z).rev() {
                        let z_idx = (z as usize) * stride_z;
                        let row_start = z_idx + y_idx;

                        for x in (start_x..end_x).rev() {
                            let idx = row_start + (x as usize);
                            let p = next[idx];

                            if ca16::is_air(p) {
                                continue;
                            }

                            let ty = ca16::ty_raw(p);
                            let pos = IVec3::new(x, y, z);
                            let mut moved = 0;

                            if sub_step == 0 {
                                if ty == 4 {
                                    moved = transport_water(next, scheduler, n, idx, pos, p);
                                } else {
                                    moved = transport_solid(next, scheduler, n, idx, pos, p);
                                }
                            } else if ty == 4 {
                                let is_grounded = if y > 0 {
                                    let p_below = next[(idx as isize + below_idx_offset) as usize];
                                    !ca16::is_air(p_below) && ca16::ty_raw(p_below) != 4
                                } else {
                                    true
                                };

                                if is_grounded {
                                    moved = transport_water(next, scheduler, n, idx, pos, p);
                                }
                            }

                            if moved > 0 {
                                stats.moved_water_units += moved;
                                dirty_min = dirty_min.min(pos - IVec3::ONE);
                                dirty_max = dirty_max.max(pos + IVec3::ONE);
                            }
                        }
                    }
                }
            }
        }

        // --- 4. Partial Reconstruction ---
        if dirty_min.x > dirty_max.x {
            return (self.clone(), stats);
        }

        dirty_min = dirty_min.max(IVec3::ZERO);
        dirty_max = dirty_max.min(IVec3::splat(n as i32 - 1));

        let out_svo = self.update_from_dense_grid(n, &workspace.next, dirty_min, dirty_max);
        (out_svo, stats)
    }

    #[inline]
    pub fn walk_leaves(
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

#[inline(always)]
fn wake_neighborhood(scheduler: &mut EventScheduler, n: u32, x: i32, y: i32, z: i32) {
    let ni = n as i32;
    let stride_y = n as usize;
    let stride_z = (n * n) as usize;

    // Unroll optimization: Check center bounds once
    if x > 0 && x < ni - 1 && y > 0 && y < ni - 1 && z > 0 && z < ni - 1 {
        // Safe inner volume path
        let base = (x as usize) + (y as usize * stride_y) + (z as usize * stride_z);
        for dy in -1..2 {
            let y_off = dy * stride_y as isize;
            for dz in -1..2 {
                let z_off = dz * stride_z as isize;
                for dx in -1..2 {
                    let off = dx + y_off + z_off;
                    scheduler.wake_neighbor((base as isize + off) as usize);
                }
            }
        }
    } else {
        // Boundary path
        for dy in -1..2 {
            let ny = y + dy;
            if ny < 0 || ny >= ni {
                continue;
            }
            for dz in -1..2 {
                let nz = z + dz;
                if nz < 0 || nz >= ni {
                    continue;
                }
                for dx in -1..2 {
                    let nx = x + dx;
                    if nx < 0 || nx >= ni {
                        continue;
                    }

                    let n_idx = (nx as usize) + (ny as usize * stride_y) + (nz as usize * stride_z);
                    scheduler.wake_neighbor(n_idx);
                }
            }
        }
    }
}

#[inline]
fn transport_solid(
    grid: &mut [u16],
    scheduler: &mut EventScheduler,
    n: u32,
    idx: usize,
    pos: IVec3,
    p: u16,
) -> u32 {
    let stride_y = n as usize;

    // 1. Fall Down (Gravity) - Priority #1
    if pos.y > 0 {
        let down_idx = idx - stride_y;
        let target = grid[down_idx];
        let target_ty = ca16::ty_raw(target);

        if target_ty == 0 || target_ty == 4 {
            // Swap (0=Air) or displace Water (4)
            grid[down_idx] = p;
            grid[idx] = target;

            wake_neighborhood(scheduler, n, pos.x, pos.y - 1, pos.z);
            wake_neighborhood(scheduler, n, pos.x, pos.y, pos.z);
            return 1;
        }
    } else {
        return 0; // Hit floor
    }

    // 2. Slide / Topple (3x3 Neighborhood)
    let hash = splitmix32(idx as u32);
    let rot = (hash & 7) as usize;

    // Precomputed directions
    const DIRS_X: [i32; 8] = [1, -1, 0, 0, 1, -1, 1, -1];
    const DIRS_Z: [i32; 8] = [0, 0, 1, -1, 1, 1, -1, -1];

    let ni = n as i32;
    let stride_z = (n * n) as isize;

    for k in 0..8 {
        let i = (k + rot) & 7;
        let dx = DIRS_X[i];
        let dz = DIRS_Z[i];

        let nx = pos.x + dx;
        let nz = pos.z + dz;

        // Bounds check
        if nx < 0 || nx >= ni || nz < 0 || nz >= ni {
            continue;
        }

        let offset = -(stride_y as isize) + (dx as isize) + (dz as isize * stride_z);
        let dest_idx = (idx as isize + offset) as usize;

        let target = grid[dest_idx];
        let target_ty = ca16::ty_raw(target);

        if target_ty == 0 || target_ty == 4 {
            grid[dest_idx] = p;
            grid[idx] = target;

            wake_neighborhood(scheduler, n, nx, pos.y - 1, nz);
            wake_neighborhood(scheduler, n, pos.x, pos.y, pos.z);
            return 1;
        }
    }
    0
}

#[inline]
fn transport_water(
    grid: &mut [u16],
    scheduler: &mut EventScheduler,
    n: u32,
    idx: usize,
    pos: IVec3,
    p: u16,
) -> u32 {
    let mut q = ca16::qty(p) as i32;
    if q <= 0 {
        return 0;
    }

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
            let bq = if target_ty == 0 {
                0
            } else {
                ca16::qty(target_p) as i32
            };
            let cap = 511 - bq;
            if cap > 0 {
                let move_amt = q.min(cap);
                q -= move_amt;
                let target_st = if target_ty == 0 {
                    subtype
                } else {
                    ca16::subtype(target_p)
                };

                grid[down_idx] =
                    ca16::pack(ca16::CellType::Water, target_st, (bq + move_amt) as u16);
                wake_neighborhood(scheduler, n, pos.x, pos.y - 1, pos.z);

                if q <= 0 {
                    grid[idx] = 0;
                    wake_neighborhood(scheduler, n, pos.x, pos.y, pos.z);
                    return (initial_q - q) as u32;
                }
            }
        }
    }

    // --- 2. Diagonal Flow ---
    if pos.y > 0 && q > 0 {
        let hash = splitmix32(idx as u32);
        let rot = (hash & 7) as usize;
        const DIRS_X: [i32; 8] = [1, -1, 0, 0, 1, -1, 1, -1];
        const DIRS_Z: [i32; 8] = [0, 0, 1, -1, 1, 1, -1, -1];
        let ni = n as i32;

        for k in 0..8 {
            if q <= 0 {
                break;
            }
            let i = (k + rot) & 7;
            let nx = pos.x + DIRS_X[i];
            let nz = pos.z + DIRS_Z[i];

            if nx < 0 || nx >= ni || nz < 0 || nz >= ni {
                continue;
            }

            // Manual offset calculation to avoid mul/div in loop
            let dir_offset = (DIRS_X[i] as isize) + (DIRS_Z[i] as isize * stride_z as isize);
            let diag_idx = (idx as isize - stride_y as isize + dir_offset) as usize;

            let target_p = grid[diag_idx];
            let target_ty = ca16::ty_raw(target_p);

            if target_ty == 0 || target_ty == 4 {
                let bq = if target_ty == 0 {
                    0
                } else {
                    ca16::qty(target_p) as i32
                };
                let cap = 511 - bq;
                if cap > 0 {
                    let move_amt = q.min(cap);
                    q -= move_amt;
                    let target_st = if target_ty == 0 {
                        subtype
                    } else {
                        ca16::subtype(target_p)
                    };
                    grid[diag_idx] =
                        ca16::pack(ca16::CellType::Water, target_st, (bq + move_amt) as u16);
                    wake_neighborhood(scheduler, n, nx, pos.y - 1, nz);
                }
            }
        }
    }

    // --- 3. Lateral Equalization ---
    if q > 0 {
        let ni = n as i32;
        let stride_z_isize = stride_z as isize;

        // Stack allocated buffers for equalization participants
        let mut n_indices = [0usize; 8];
        let mut n_qtys = [0i32; 8];
        let mut n_is_air = [false; 8];
        let mut count = 0;
        let mut total_mass = q;
        let mut participants = 1;

        // Relative offsets for the 8 neighbors on same plane
        let offsets = [
            1,
            -1,
            stride_z_isize,
            -stride_z_isize,
            1 + stride_z_isize,
            1 - stride_z_isize,
            -1 + stride_z_isize,
            -1 - stride_z_isize,
        ];

        // Bounds logic: Check if we are safely away from borders to skip coordinate checks
        let safe = pos.x > 0 && pos.x < ni - 1 && pos.z > 0 && pos.z < ni - 1;

        for i in 0..8 {
            // Boundary checks only if unsafe
            if !safe {
                // Map i to direction
                let (dx, dz) = match i {
                    0 => (1, 0),
                    1 => (-1, 0),
                    2 => (0, 1),
                    3 => (0, -1),
                    4 => (1, 1),
                    5 => (1, -1),
                    6 => (-1, 1),
                    7 => (-1, -1),
                    _ => (0, 0),
                };
                let nx = pos.x + dx;
                let nz = pos.z + dz;
                if nx < 0 || nx >= ni || nz < 0 || nz >= ni {
                    continue;
                }
            }

            let tidx = (idx as isize + offsets[i]) as usize;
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
                    if q <= average {
                        break;
                    }
                    let idx_in_list = (start_offset + i) % count;
                    let nidx = n_indices[idx_in_list];
                    let nq = n_qtys[idx_in_list];

                    if nq < average {
                        let wanted = average - nq;
                        let my_excess = q - average;
                        let move_amt = wanted.min(511 - nq).min(my_excess);

                        if move_amt > 0 {
                            q -= move_amt;
                            let target_st = if n_is_air[idx_in_list] {
                                subtype
                            } else {
                                ca16::subtype(grid[nidx])
                            };
                            grid[nidx] = ca16::pack(
                                ca16::CellType::Water,
                                target_st,
                                (nq + move_amt) as u16,
                            );

                            // Reconstruct coords for waking only when necessary
                            let rem = nidx % stride_z;
                            let nx = (rem % stride_y) as i32;
                            let nz = (nidx / stride_z) as i32;
                            wake_neighborhood(scheduler, n, nx, pos.y, nz);
                        }
                    }
                }
            }
        }
    }

    if q != initial_q {
        wake_neighborhood(scheduler, n, pos.x, pos.y, pos.z);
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
    #[inline(always)]
    pub fn count_type(&self, ty_id: u16) -> usize {
        // Linear scan over small array is fast
        let mut c = 0;
        for &v in self.neighbors {
            if ca16::ty_raw(v) == ty_id {
                c += 1;
            }
        }
        c
    }

    #[inline(always)]
    pub fn count_above(&self, ty_id: u16) -> usize {
        let mut c = 0;
        // Slice explicit for bounds check elimination
        if let Some(slice) = self.neighbors.get(17..26) {
            for &v in slice {
                if ca16::ty_raw(v) == ty_id {
                    c += 1;
                }
            }
        }
        c
    }

    #[inline(always)]
    pub fn count_same_height(&self, ty_id: u16) -> usize {
        let mut c = 0;
        if let Some(slice) = self.neighbors.get(9..17) {
            for &v in slice {
                if ca16::ty_raw(v) == ty_id {
                    c += 1;
                }
            }
        }
        c
    }

    #[inline(always)]
    pub fn count_state(&self, ty_id: u16, state: u16) -> usize {
        let mut c = 0;
        for &v in self.neighbors {
            if ca16::ty_raw(v) == ty_id && ca16::subtype(v) == state {
                c += 1;
            }
        }
        c
    }
}

#[macro_export]
macro_rules! define_automata {
    (
        types { $($ty_name:ident = $ty_val:expr),* $(,)? }
        rules($neigh_var:ident) {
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
                    let state_match = true $( && matches!(state, $from_st) )?;
                    if state_match {
                        if true $( && ($cond) )? {
                            let target_st = 0 $(+ $to_st)?;
                            let delay = 0 $(+ $delay)?;
                            return Some(RuleResult {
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
        DIRT(0) -> VEGET(0) after 30 if neighbors.count_above(AIR) > 0;
        VEGET(1) -> DIRT(2) after 2 if neighbors.count_same_height(WATER) > 0;
        VEGET(0) -> VEGET(1) after 5 if neighbors.count_above(AIR) > 0;
        VEGET(0) -> VEGET(2) after 5 if neighbors.count_above(WATER) > 0;
        VEGET(1) -> VEGET(3) after 20 if neighbors.count_type(VEGET) < 4;
        VEGET(1) -> VEGET(1) after 40;
        VEGET(2) -> VEGET(2) after 40 if neighbors.count_above(WATER) > 0;
        VEGET(3) -> VEGET(3) after 40;
        VEGET(4) -> VEGET(4) after 40;
        VEGET(5) -> VEGET(5) after 40;
        VEGET(_) -> VEGET(0) after 50;
        VEGET(0) -> DIRT(0) after 10;
        STONE(_) -> DIRT(0) after 40 if neighbors.count_above(AIR) > 0 && neighbors.count_type(WATER) > 0;
        DIRT(1) -> STONE(0) after 30 if neighbors.count_above(STONE) > 0 || neighbors.count_above(DIRT) > 0;
        DIRT(2) -> DIRT(3) after 10 if neighbors.count_state(DIRT, 3) > 2;
        DIRT(3) -> DIRT(2) after 10 if neighbors.count_state(DIRT, 2) > 4;
        DIRT(2) -> DIRT(3) after 45 if neighbors.count_above(WATER) > 0;
        DIRT(0) -> DIRT(1) after 5 if neighbors.count_above(WATER) > 0;
        DIRT(1) -> DIRT(2) after 20 if neighbors.count_type(WATER) > 4;
        DIRT(0) -> DIRT(2) after 5 if neighbors.count_same_height(WATER) > 0;
        DIRT(1) -> DIRT(0) after 10 if neighbors.count_above(AIR) > 0;
        DIRT(3) -> DIRT(2) after 10 if neighbors.count_above(AIR) > 0;
    }
}
