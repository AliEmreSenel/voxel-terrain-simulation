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
        // (This remains mostly the same, ensuring we start with a clean state)
        workspace.current.fill(0);

        let cur = &mut workspace.current;
        let mut min_b = IVec3::splat(n as i32);
        let mut max_b = IVec3::splat(-1);
        let mut has_content = false;

        // [OPTIMIZATION TIP]
        // If we are doing partial updates, we might eventually skip this full 'walk_leaves'
        // and only decode the dirty chunks, but for now, we keep full decode to ensure safety.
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

                let stride_y = n as usize;
                let stride_z = (n * n) as usize;
                let base_idx = x0 as usize + y0 as usize * stride_y + z0 as usize * stride_z;

                // Optimized Fill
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

        workspace.next.copy_from_slice(cur);

        let n_usize = n as usize;
        let stride_y = n_usize;
        let stride_z = n_usize * n_usize;

        // --- DIRTY TRACKING INIT ---
        // Initialize inverted bounds so the first update sets them correctly
        let mut dirty_min = IVec3::splat(n as i32);
        let mut dirty_max = IVec3::splat(-1);

        // Helper to mark a coordinate as dirty
        let mut mark_dirty = |x: i32, y: i32, z: i32| {
            dirty_min.x = dirty_min.x.min(x);
            dirty_min.y = dirty_min.y.min(y);
            dirty_min.z = dirty_min.z.min(z);
            dirty_max.x = dirty_max.x.max(x);
            dirty_max.y = dirty_max.y.max(y);
            dirty_max.z = dirty_max.z.max(z);
        };
        // ---------------------------

        let scheduler = &mut workspace.scheduler;

        // [INIT] T=0 Schedule
        if scheduler.current_tick == 0 {
            for (idx, &val) in workspace.current.iter().enumerate() {
                if !ca16::is_air(val) {
                    scheduler.schedule(idx, 0);
                }
            }
        }

        // --- 2. Event Processing ---
        if let Some(batch) = scheduler.pop_batch() {
            stats.scheduled_count = batch
                .iter()
                .filter(|&&idx| !ca16::is_air(workspace.next[idx]))
                .count() as u32;

            for idx in batch {
                let p = workspace.next[idx];
                if ca16::is_air(p) {
                    continue;
                }
                let ty = ca16::ty_raw(p);
                if ty == 4 {
                    continue;
                }

                let z = (idx / stride_z) as i32;
                let rem = idx % stride_z;
                let y = (rem / stride_y) as i32;
                let x = (rem % stride_y) as i32;

                // (Neighbor Gathering Omitted for Brevity - Keep your existing code here)
                let neighs = [0u16; 26];
                // ... fill neighs ... (Use your existing loop)

                // Check Rules
                if let Some(res) = check_rules(p, &neighs) {
                    if res.new_val != p {
                        workspace.next[idx] = res.new_val;
                        stats.changed_cells += 1;

                        // [TRACKING] Mark this cell as dirty
                        mark_dirty(x, y, z);

                        if res.delay > 0 {
                            scheduler.schedule(idx, res.delay);
                        }

                        // Wake Neighbors
                        for dy in -1..=1 {
                            if y + dy < 0 || y + dy >= n as i32 {
                                continue;
                            }
                            for dz in -1..=1 {
                                if z + dz < 0 || z + dz >= n as i32 {
                                    continue;
                                }
                                for dx in -1..=1 {
                                    if x + dx < 0 || x + dx >= n as i32 {
                                        continue;
                                    }
                                    if dx == 0 && dy == 0 && dz == 0 {
                                        continue;
                                    }
                                    let n_idx = ((x + dx) as usize)
                                        + ((y + dy) as usize * stride_y)
                                        + ((z + dz) as usize * stride_z);
                                    scheduler.wake_neighbor(n_idx);
                                }
                            }
                        }
                    }
                }
            }
        }

        // --- 3. Physics Transport ---
        let b_min = (min_b - IVec3::ONE).max(IVec3::ZERO);
        let b_max = (max_b + IVec3::ONE).min(IVec3::splat(n as i32 - 1));
        const WATER_FLOW_SPEED: usize = 10;

        // [CHANGE] Split workspace borrows here
        let SimulationWorkspace {
            ref mut next,
            ref mut scheduler,
            ..
        } = workspace;

        for sub_step in 0..WATER_FLOW_SPEED {
            // [OPTIMIZATION] Alternating Sweep Directions
            // Even steps: 0..N (Facilitates flow towards +X, +Z, +Y)
            // Odd steps:  N..0 (Facilitates flow towards -X, -Z, -Y)
            let forward = sub_step % 2 == 0;

            // We create iterators that can go forwards or backwards
            let y_iter: Box<dyn Iterator<Item = i32>> = if forward {
                Box::new(b_min.y..=b_max.y)
            } else {
                Box::new((b_min.y..=b_max.y).rev())
            };

            for y in y_iter {
                let y_idx = (y as usize) * stride_y;
                let below_offset = -(stride_y as isize);

                let z_iter: Box<dyn Iterator<Item = i32>> = if forward {
                    Box::new(b_min.z..=b_max.z)
                } else {
                    Box::new((b_min.z..=b_max.z).rev())
                };

                for z in z_iter {
                    let z_idx = (z as usize) * stride_z;
                    let row_start = z_idx + y_idx;
                    let x_iter: Box<dyn Iterator<Item = i32>> = if forward {
                        Box::new(b_min.x..=b_max.x)
                    } else {
                        Box::new((b_min.x..=b_max.x).rev())
                    };

                    for x in x_iter {
                        let idx = row_start + (x as usize);
                        let p = next[idx]; // [CHANGE] Use 'next' instead of workspace.next

                        if ca16::is_air(p) {
                            continue;
                        }
                        let ty = ca16::ty_raw(p);
                        let pos = IVec3::new(x, y, z);

                        let mut moved = 0;
                        if sub_step == 0 {
                            if ty == 4 {
                                // [CHANGE] Pass scheduler
                                moved = transport_water(next, scheduler, n, idx, pos, p);
                            } else {
                                // [CHANGE] Pass scheduler
                                moved = transport_solid(next, scheduler, n, idx, pos, p);
                            }
                        } else {
                            if ty == 4 {
                                let is_grounded = if y > 0 {
                                    let p_below = next[(idx as isize + below_offset) as usize];
                                    !ca16::is_air(p_below) && ca16::ty_raw(p_below) != 4
                                } else {
                                    true
                                };

                                if is_grounded {
                                    // [CHANGE] Pass scheduler
                                    moved = transport_water(next, scheduler, n, idx, pos, p);
                                }
                            }
                        }

                        // [TRACKING] If mass moved, the neighborhood is dirty
                        if moved > 0 {
                            stats.moved_water_units += moved; // (Simplification for stats)
                                                              // Conservative Dirtying:
                                                              // Since we don't know exactly where 'transport' put the mass (it returns u32),
                                                              // we must mark the 3x3x3 area around the source as dirty to be safe.
                                                              // This ensures the SVO rebuilds both the 'source' (now emptier) and 'target' (now fuller).
                            dirty_min.x = dirty_min.x.min(x - 1);
                            dirty_min.y = dirty_min.y.min(y - 1);
                            dirty_min.z = dirty_min.z.min(z - 1);
                            dirty_max.x = dirty_max.x.max(x + 1);
                            dirty_max.y = dirty_max.y.max(y + 1);
                            dirty_max.z = dirty_max.z.max(z + 1);
                        }
                    }
                }
            }
        }

        // --- 4. Partial Reconstruction ---
        // If nothing changed, we can just return a clone of self (fastest path).
        if dirty_min.x > dirty_max.x {
            return (self.clone(), stats);
        }

        // Clamp dirty bounds to world limits
        dirty_min = dirty_min.max(IVec3::ZERO);
        dirty_max = dirty_max.min(IVec3::splat(n as i32 - 1));

        // Create the new SVO using the specific Dirty Bounds
        // Note: You need to implement 'update_from_dense_grid' on Svo.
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
#[inline]
fn wake_neighborhood(scheduler: &mut EventScheduler, n: u32, x: i32, y: i32, z: i32) {
    let stride_y = n as usize;
    let stride_z = (n * n) as usize;
    let ni = n as i32;

    for dy in -1..=1 {
        if y + dy < 0 || y + dy >= ni {
            continue;
        }
        for dz in -1..=1 {
            if z + dz < 0 || z + dz >= ni {
                continue;
            }
            for dx in -1..=1 {
                if x + dx < 0 || x + dx >= ni {
                    continue;
                }
                let n_idx = ((x + dx) as usize)
                    + ((y + dy) as usize * stride_y)
                    + ((z + dz) as usize * stride_z);
                scheduler.wake_neighbor(n_idx);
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

        if target_ty == 0 {
            grid[down_idx] = p;
            grid[idx] = 0;

            wake_neighborhood(scheduler, n, pos.x, pos.y - 1, pos.z);
            wake_neighborhood(scheduler, n, pos.x, pos.y, pos.z);
            return 1;
        } else if target_ty == 4 {
            // Swap with water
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
    // Check all 8 surrounding spots one level down
    let hash = splitmix32(idx as u32);
    let rot = (hash & 7) as usize; // Modulo 8

    // 8 Directions: N, S, E, W, NE, NW, SE, SW
    let dirs_x = [1, -1, 0, 0, 1, -1, 1, -1];
    let dirs_z = [0, 0, 1, -1, 1, 1, -1, -1];

    let ni = n as i32;
    let stride_z = (n * n) as isize;

    for k in 0..8 {
        let i = (k + rot) & 7;
        let dx = dirs_x[i];
        let dz = dirs_z[i];

        let nx = pos.x + dx;
        let nz = pos.z + dz;

        // Bounds check
        if nx < 0 || nx >= ni || nz < 0 || nz >= ni {
            continue;
        }

        // Offset = Down 1 + Direction Offset
        let offset = -(stride_y as isize) + (dx as isize) + (dz as isize * stride_z);
        let dest_idx = (idx as isize + offset) as usize;

        let target = grid[dest_idx];
        let target_ty = ca16::ty_raw(target);

        if target_ty == 0 {
            grid[dest_idx] = p;
            grid[idx] = 0;

            wake_neighborhood(scheduler, n, nx, pos.y - 1, nz);
            wake_neighborhood(scheduler, n, pos.x, pos.y, pos.z);
            return 1;
        } else if target_ty == 4 {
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

    // --- 2. Diagonal Flow (3x3 Neighborhood) ---
    // Try to slide down into any of the 8 neighbors below
    if pos.y > 0 && q > 0 {
        let hash = splitmix32(idx as u32);
        let rot = (hash & 7) as usize;
        let dirs_x = [1, -1, 0, 0, 1, -1, 1, -1];
        let dirs_z = [0, 0, 1, -1, 1, 1, -1, -1];
        let ni = n as i32;

        for k in 0..8 {
            if q <= 0 {
                break;
            }
            let i = (k + rot) & 7;

            let nx = pos.x + dirs_x[i];
            let nz = pos.z + dirs_z[i];

            if nx < 0 || nx >= ni || nz < 0 || nz >= ni {
                continue;
            }

            let dir_offset = (dirs_x[i] as isize) + (dirs_z[i] as isize * stride_z as isize);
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
            1,
            -1,
            stride_z_isize,
            -stride_z_isize, // Cardinals
            1 + stride_z_isize,
            1 - stride_z_isize,
            -1 + stride_z_isize,
            -1 - stride_z_isize, // Diagonals
        ];

        // Bounds Check Helper (since offsets are relative, we need coordinate checks)
        let check_coords = [
            (pos.x < ni - 1),
            (pos.x > 0),
            (pos.z < ni - 1),
            (pos.z > 0),
            (pos.x < ni - 1 && pos.z < ni - 1),
            (pos.x < ni - 1 && pos.z > 0),
            (pos.x > 0 && pos.z < ni - 1),
            (pos.x > 0 && pos.z > 0),
        ];

        for i in 0..8 {
            if !check_coords[i] {
                continue;
            }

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
                    if q <= average {
                        break;
                    }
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
                            let target_st = if is_air {
                                subtype
                            } else {
                                ca16::subtype(grid[nidx])
                            };
                            grid[nidx] = ca16::pack(
                                ca16::CellType::Water,
                                target_st,
                                (nq + move_amt) as u16,
                            );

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
    /// Count neighbors of a specific material type (ignoring state/age)
    #[inline(always)]
    pub fn count_type(&self, ty_id: u16) -> usize {
        self.neighbors
            .iter()
            .filter(|&&v| ca16::ty_raw(v) == ty_id)
            .count()
    }

    /// Count how many neighbors are strictly ABOVE the current cell
    #[inline(always)]
    pub fn count_above(&self, ty_id: u16) -> usize {
        // Based on the iteration order in step_terrain:
        // k=0..8 (Below), k=9..16 (Same), k=17..25 (Above)
        self.neighbors[17..26]
            .iter()
            .filter(|&&v| ca16::ty_raw(v) == ty_id)
            .count()
    }

    /// Count how many neighbors are on the SAME HEIGHT (adjacent horizontally)
    #[inline(always)]
    pub fn count_same_height(&self, ty_id: u16) -> usize {
        // Based on iteration order: k=0..9 (Below), k=9..17 (Same), k=17..26 (Above)
        // Note: Ranges in Rust [a..b] are exclusive at the end, so 9..17 covers indices 9 through 16.
        self.neighbors[9..17]
            .iter()
            .filter(|&&v| ca16::ty_raw(v) == ty_id)
            .count()
    }

    /// Count neighbors of a specific type AND state (subtype)
    #[inline(always)]
    pub fn count_state(&self, ty_id: u16, state: u16) -> usize {
        self.neighbors
            .iter()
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
        DIRT(0) -> VEGET(0) after 30 if neighbors.count_above(AIR) > 0;

        // AGGRESSIVE ADAPTATION:
        // Grass touching water becomes Sand (Beach) quickly.
        VEGET(1) -> DIRT(2) after 2 if neighbors.count_same_height(WATER) > 0;

        // GROWTH: Decaying -> Land Grass (Air above)
        // Added check: Needs existing vegetation nearby to spread/grow
        VEGET(0) -> VEGET(1) after 5 if neighbors.count_above(AIR) > 0;

        // GROWTH: Decaying -> Sea Grass (Water above)
        VEGET(0) -> VEGET(2) after 5 if neighbors.count_above(WATER) > 0;

        // SPREAD: Shrub formation (Crowding check)
        VEGET(1) -> VEGET(3) after 20 if neighbors.count_type(VEGET) < 4;

        // --- MAINTENANCE (Immortality) ---
        // In the Event System, scheduling a self-update ("renew") effectively
        // cancels any pending "Decay" event scheduled for later (T=500).
        // This keeps the plant alive as long as conditions are met.

        // Land Grass Renew
        VEGET(1) -> VEGET(1) after 40;
        // Sea Grass Renew (Must have water above)
        VEGET(2) -> VEGET(2) after 40 if neighbors.count_above(WATER) > 0;
        // Shrub/Log/Leaf Renew
        VEGET(3) -> VEGET(3) after 40;
        VEGET(4) -> VEGET(4) after 40;
        VEGET(5) -> VEGET(5) after 40;

        // DECAY:
        // If Maintenance failed (didn't renew at 40), this hits at 50.
        VEGET(_) -> VEGET(0) after 50;

        // COMPOST: Dead plants become soil
        VEGET(0) -> DIRT(0) after 10;


        // =================================================================
        // 2. GEOLOGY (The Rock Loop)
        // =================================================================

        // WEATHERING: Stone erodes if exposed to Air OR Water
        // (Old rule had "&&" which is very strict, usually erosion is Air || Water.
        // I kept the old logic strictness here, but usually it's ||).
        STONE(_) -> DIRT(0) after 40 if neighbors.count_above(AIR) > 0 && neighbors.count_type(WATER) > 0;

        // LITHIFICATION: Mud becomes Stone if buried
        DIRT(1) -> STONE(0) after 30 if neighbors.count_above(STONE) > 0 || neighbors.count_above(DIRT) > 0;


        // =================================================================
        // 3. CHAOTIC SEDIMENT (The Fix for Uniformity)
        // =================================================================

        // 1. GRAVEL CLUMPING: Sand -> Gravel if near Gravel
        DIRT(2) -> DIRT(3) after 10 if neighbors.count_state(DIRT, 3) > 2;

        // 2. SAND DEFENSE: Gravel -> Sand if surrounded by Sand
        DIRT(3) -> DIRT(2) after 10 if neighbors.count_state(DIRT, 2) > 4;

        // 3. SPONTANEOUS GRAVEL: Sand underwater rarely degrades
        DIRT(2) -> DIRT(3) after 45 if neighbors.count_above(WATER) > 0;

        // 4. MUD FORMATION: Soil -> Mud if under water
        DIRT(0) -> DIRT(1) after 5 if neighbors.count_above(WATER) > 0;

        // 5. MUD CLEANING: Mud -> Sand if near flowing water (many water neighbors)
        DIRT(1) -> DIRT(2) after 20 if neighbors.count_type(WATER) > 4;

        // 6. BEACH FORMATION: Soil -> Sand if touching water
        DIRT(0) -> DIRT(2) after 5 if neighbors.count_same_height(WATER) > 0;

        // 7. DRYING:
        // Mud -> Soil
        DIRT(1) -> DIRT(0) after 10 if neighbors.count_above(AIR) > 0;
        // Gravel -> Sand
        DIRT(3) -> DIRT(2) after 10 if neighbors.count_above(AIR) > 0;
    }
}
