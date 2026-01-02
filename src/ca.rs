// ca.rs
use crate::svo::CircularScheduler;
use crate::svo::SimulationWorkspace;
use crate::svo::Svo;
use glam::IVec3;

/* ==================== 1. MACROS ==================== */

#[macro_export]
macro_rules! define_voxel_registry {
    (
        settings { type_bits: $type_bits:expr, subtype_bits: $subtype_bits:expr },
        materials {
            $(
                $name:ident = $id:expr => {
                    color: $base_color:expr
                    $(, subtypes {
                        $( $sub_name:ident = $sub_val:expr $( => color: $sub_color:expr )? ),* $(,)?
                    } )?
                }
            ),* $(,)?
        }
    ) => {
        pub mod ca16 {
            pub const TYPE_BITS: u16 = $type_bits;
            pub const SUBTYPE_BITS: u16 = $subtype_bits;
            pub const QTY_BITS: u16 = 16 - TYPE_BITS - SUBTYPE_BITS;
            pub const TOTAL_VARIANTS: usize = 1 << (TYPE_BITS + SUBTYPE_BITS);
            pub const MAX_TYPES: usize = 1 << TYPE_BITS;
            pub const QTY_MAX: u16 = (1u16 << QTY_BITS) - 1;
            pub const QTY_MASK: u16 = (1u16 << QTY_BITS) - 1;
            const SUBTYPE_MASK: u16 = (1u16 << SUBTYPE_BITS) - 1;
            const TYPE_MASK: u16 = (1u16 << TYPE_BITS) - 1;
            const SUBTYPE_SHIFT: u16 = QTY_BITS;
            const TYPE_SHIFT: u16 = QTY_BITS + SUBTYPE_BITS;

            #[repr(u16)] #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            pub enum CellType { $( $name = $id, )* }

            #[inline(always)] pub fn pack(ty: CellType, subtype: u16, qty: u16) -> u16 { ((ty as u16) << TYPE_SHIFT) | ((subtype & SUBTYPE_MASK) << SUBTYPE_SHIFT) | (qty & QTY_MASK) }
            #[inline(always)] pub fn pack_raw(ty: u16, subtype: u16, qty: u16) -> u16 { ((ty & TYPE_MASK) << TYPE_SHIFT) | ((subtype & SUBTYPE_MASK) << SUBTYPE_SHIFT) | (qty & QTY_MASK) }
            #[inline(always)] pub fn ty_raw(v: u16) -> u16 { v >> TYPE_SHIFT }
            #[inline(always)] pub fn subtype(v: u16) -> u16 { (v >> SUBTYPE_SHIFT) & SUBTYPE_MASK }
            #[inline(always)] pub fn qty(v: u16) -> u16 { v & QTY_MASK }
            #[inline(always)] pub fn is_air(v: u16) -> bool { (v >> TYPE_SHIFT) == 0 }

            $(
                #[allow(non_snake_case)] pub mod $name {
                    use super::*;
                    pub const ID: u16 = $id;
                    $( $( pub const $sub_name: u16 = $sub_val; )* )?

                    #[inline(always)] pub fn matches(v: u16) -> bool { ty_raw(v) == $id }

                    #[inline(always)] pub fn new(subtype: u16, qty: u16) -> u16 { pack(CellType::$name, subtype, qty) }

                    #[inline(always)] pub fn is_subtype(v: u16, s: u16) -> bool {
                        ty_raw(v) == ID && subtype(v) == s
                    }
                }
            )*

            const fn build_palette() -> [[f32; 4]; TOTAL_VARIANTS] {
                let mut p = [[1.0, 0.0, 1.0, 1.0]; TOTAL_VARIANTS];
                p[0] = [0.0, 0.0, 0.0, 0.0];
                $( {
                    let base_idx = ($id as usize) << SUBTYPE_BITS as usize;
                    let max_sub = (1 << SUBTYPE_BITS) as usize;
                    let mut i = 0;
                    while i < max_sub { p[base_idx + i] = $base_color; i += 1; }
                    $( $(
                        $(
                        let sub_idx = base_idx + ($sub_val as usize);
                        p[sub_idx] = $sub_color; )?
                    )* )?
                } )*
                p
            }
            pub const PALETTE: [[f32; 4]; TOTAL_VARIANTS] = build_palette();
        }
    };
}

#[macro_export]
macro_rules! check_subtype_match {
    ($val:expr, $ty:ident, _) => {
        true
    };
    ($val:expr, $ty:ident, $lit:literal) => {
        $val == $lit
    };
    ($val:expr, $ty:ident, $id:ident) => {
        $val == mat::$ty::$id
    };
}
#[macro_export]
macro_rules! expand_subtype_val {
    ($ty:ident, $lit:literal) => {
        $lit
    };
    ($ty:ident, $id:ident) => {
        mat::$ty::$id
    };
}

#[macro_export]
macro_rules! define_automata {
    (
        registry: $registry:path,
        // FIXED: Added `as $neigh_var` to let user name the variable, fixing hygiene issues
        neighborhood: $neigh_struct:ident as $neigh_var:ident,
        summary { $( $field_name:ident : $field_type:ty ),* $(,)? }
        rules {
            $(
                $src_ty:ident $( ( $src_st:tt ) )? => $dst_ty:ident $( ( $dst_st:tt ) )?
                $( after $delay:literal )?
                $( chance 1 / $chance:literal )?
                $( if $cond:expr )?;
            )*
        }
    ) => {
        use $registry as mat;

        #[derive(Default, Clone, Copy)]
        pub struct $neigh_struct {
            pub counts: [u8; mat::MAX_TYPES],
            pub above: [u8; mat::MAX_TYPES],
            pub same: [u8; mat::MAX_TYPES],
            $( pub $field_name : $field_type, )*
        }

        impl $neigh_struct {
            #[inline(always)]
            pub fn add(&mut self, v: u16, dy: isize) {
                let ty = mat::ty_raw(v) as usize;
                if ty < mat::MAX_TYPES {
                    self.counts[ty] += 1;
                    if dy == 1 { self.above[ty] += 1; }
                    else if dy == 0 { self.same[ty] += 1; }
                }
            }
        }

        #[derive(Clone, Copy, Debug)]
        pub struct RuleResult { pub new_val: u16, pub delay: u32 }

        #[inline(always)]
        pub fn check_rules(current_val: u16, $neigh_var: &$neigh_struct, rng_seed: u32) -> Option<RuleResult> {
            let ty = mat::ty_raw(current_val);
            let st = mat::subtype(current_val);

            // FIXED: Replaced `match` with sequential `if`s.
            // Using match generated duplicate arms for the same Type ID, making
            // subsequent rules for the same Material unreachable or creating compile errors.
            // Sequential `if`s ensure that if a specific subtype rule fails, we continue checking.
            $(
                if ty == mat::$src_ty::ID {
                    // Check Subtype Match
                    let subtype_match = true $( && check_subtype_match!(st, $src_ty, $src_st) )?;

                    if subtype_match {
                        // Check User Condition
                        let condition_met = true $( && ($cond) )?;

                        if condition_met {
                             // Check Chance
                             // Note: Original logic was `if (seed % chance) != 0 return None`.
                             // We invert this for positive flow control.
                             let chance_met = true $( && ((rng_seed % $chance) == 0) )?;

                             if chance_met {
                                let new_st = 0 $( + expand_subtype_val!($dst_ty, $dst_st) )?;
                                let delay_val = 0 $( + $delay )?;

                                return Some(RuleResult {
                                    new_val: mat::$dst_ty::new(new_st as u16, 0),
                                    delay: delay_val,
                                });
                             }
                        }
                    }
                }
            )*

            None
        }
    };
}

/* ==================== 2. REGISTRY DEFINITION ==================== */

define_voxel_registry! {
    settings { type_bits: 3, subtype_bits: 4 },
    materials {
        Air   = 0 => { color: [0.0, 0.0, 0.0, 0.0] },
        Stone = 1 => { color: [0.5, 0.5, 0.5, 1.0] },
        Dirt  = 2 => {
            color: [0.45, 0.30, 0.15, 1.0],
            subtypes {
                DRY = 0,
                MUD  = 1 => color: [0.25, 0.18, 0.13, 1.0],
                SAND  = 2 => color: [0.82, 0.78, 0.55, 1.0],
                GRAVEL  = 3 => color: [0.45, 0.45, 0.48, 1.0]
            }
        },
        Veget = 3 => {
            color: [0.1, 0.8, 0.1, 1.0],
            subtypes {
                DECAY     = 0 => color: [0.55, 0.45, 0.25, 1.0],
                GROW1     = 1,
                SEA_GRASS = 2 => color: [0.00, 0.60, 0.55, 1.0],
                SHRUB     = 3 => color: [0.06, 0.48, 0.06, 1.0],
                LOG       = 4 => color: [0.36, 0.25, 0.15, 1.0],
                LEAF      = 5 => color: [0.20, 0.75, 0.15, 1.0]
            }
        },
        Water = 4 => { color: [0.1, 0.4, 0.8, 0.5] }
    }
}

/* ==================== 3. AUTOMATA RULES ==================== */

define_automata! {
    registry: ca16,
    // FIXED: Explicitly aliasing Neighborhood as 'n' for use in rules
    neighborhood: Neighborhood as n,
    summary {
        dirt_s2_count: u8,
        dirt_s3_count: u8
    }
    rules {
        Dirt(DRY) => Veget(DECAY) after 30 if n.above[mat::Air::ID as usize] > 0;
        Veget(GROW1) => Dirt(SAND) after 2 if n.same[mat::Water::ID as usize] > 0;
        Veget(DECAY) => Veget(GROW1) after 5 if n.above[mat::Air::ID as usize] > 0;
        Veget(DECAY) => Veget(SEA_GRASS) after 5 if n.above[mat::Water::ID as usize] > 0;
        Veget(GROW1) => Veget(SHRUB) after 20 if n.counts[mat::Veget::ID as usize] < 4;
        Veget(GROW1) => Veget(GROW1) after 40;
        Veget(SEA_GRASS) => Veget(SEA_GRASS) after 40 if n.above[mat::Water::ID as usize] > 0;
        Veget(SHRUB) => Veget(SHRUB) after 40;
        Veget(LOG) => Veget(LOG) after 40;
        Veget(LEAF) => Veget(LEAF) after 40;
        Veget(_) => Veget(DECAY) after 50;
        Veget(DECAY) => Dirt(DRY) after 10;
        Stone(_) => Dirt(DRY) after 40 if n.above[mat::Air::ID as usize] > 0 && n.counts[mat::Water::ID as usize] > 0;
        Dirt(MUD) => Stone(0) after 30 if n.above[mat::Stone::ID as usize] > 0 || n.above[mat::Dirt::ID as usize] > 0;
        Dirt(SAND) => Dirt(GRAVEL) after 10 if n.dirt_s3_count > 2;
        Dirt(GRAVEL) => Dirt(SAND) after 10 if n.dirt_s2_count > 4;
        Dirt(SAND) => Dirt(GRAVEL) after 45 if n.above[mat::Water::ID as usize] > 0;
        Dirt(DRY) => Dirt(MUD) after 5 if n.above[mat::Water::ID as usize] > 0;
        Dirt(MUD) => Dirt(SAND) after 20 if n.counts[mat::Water::ID as usize] > 4;
        Dirt(DRY) => Dirt(SAND) after 5 if n.same[mat::Water::ID as usize] > 0;
        Dirt(MUD) => Dirt(DRY) after 10 if n.above[mat::Air::ID as usize] > 0;
        Dirt(GRAVEL) => Dirt(SAND) after 10 if n.above[mat::Air::ID as usize] > 0;
    }
}

/* ==================== 4. SIMULATION LOGIC ==================== */

#[derive(Clone, Copy, Debug, Default)]
pub struct StepStats {
    pub changed_cells: u32,
    pub moved_water_units: u32,
    pub scheduled_count: u32,
    pub total_non_air: u32,
}

#[inline(always)]
fn splitmix32(mut x: u32) -> u32 {
    x = x.wrapping_add(0x9E3779B9);
    let mut z = x;
    z = (z ^ (z >> 16)).wrapping_mul(0x85EBCA6B);
    z = (z ^ (z >> 13)).wrapping_mul(0xC2B2AE35);
    z ^ (z >> 16)
}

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

                min_b = min_b.min(IVec3::new(x0 as i32, y0 as i32, z0 as i32));
                max_b = max_b.max(IVec3::new(
                    (x0 + sz) as i32,
                    (y0 + sz) as i32,
                    (z0 + sz) as i32,
                ));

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

        workspace.next.copy_from_slice(cur);

        // --- DIRTY TRACKING INIT ---
        let mut dirty_min = IVec3::splat(n as i32);
        let mut dirty_max = IVec3::splat(-1);

        // --- 2. Event Processing ---

        // Initial schedule for T=0
        if workspace.scheduler.current_tick == 0 {
            for (idx, &val) in workspace.current.iter().enumerate() {
                if !ca16::is_air(val) {
                    workspace.scheduler.schedule(idx, 1);
                }
            }
        }

        // Collect events into the workspace's separate buffer.
        // This ends the mutable borrow on `scheduler` immediately after.
        workspace.processing_queue.clear();
        let has_events = workspace
            .scheduler
            .collect_batch(&mut workspace.processing_queue);
        let current_tick = workspace.scheduler.current_tick;

        if has_events {
            stats.scheduled_count = workspace.processing_queue.len() as u32;

            let ni = n as i32;
            let current_grid = &workspace.current; // Immutable borrow

            // Disjoint mutable borrow of workspace fields
            let SimulationWorkspace {
                ref mut next,
                ref mut scheduler,
                ref processing_queue,
                ..
            } = workspace;

            for &idx in processing_queue {
                // Verify validity
                if !scheduler.is_valid_event(idx, current_tick) {
                    continue;
                }
                scheduler.clear_lookup(idx);

                let p = next[idx];
                if ca16::is_air(p) {
                    continue;
                }
                if ca16::ty_raw(p) == 4 {
                    continue;
                }

                // Decode Index
                let z = (idx / stride_z) as i32;
                let rem = idx % stride_z;
                let y = (rem / stride_y) as i32;
                let x = (rem % stride_y) as i32;

                let is_safe_inner =
                    x > 0 && x < ni - 1 && y > 0 && y < ni - 1 && z > 0 && z < ni - 1;

                // --- Summary ---
                let mut neigh_summary = Neighborhood::default();

                if is_safe_inner {
                    for dy in -1..2 {
                        let y_off = idx as isize + (dy * stride_y as isize);
                        for dz in -1..2 {
                            let z_off = y_off + (dz * stride_z as isize);
                            for dx in -1..2 {
                                if dx == 0 && dy == 0 && dz == 0 {
                                    continue;
                                }
                                let val = current_grid[(z_off + dx) as usize];
                                neigh_summary.add(val, dy);

                                // FIXED: using is_subtype helper
                                if ca16::Dirt::is_subtype(val, ca16::Dirt::SAND) {
                                    neigh_summary.dirt_s2_count += 1;
                                } else if ca16::Dirt::is_subtype(val, ca16::Dirt::GRAVEL) {
                                    neigh_summary.dirt_s3_count += 1;
                                }
                            }
                        }
                    }
                } else {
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
                                    let val = current_grid[n_idx];
                                    neigh_summary.add(val, dy as isize);

                                    if ca16::Dirt::is_subtype(val, ca16::Dirt::SAND) {
                                        neigh_summary.dirt_s2_count += 1;
                                    } else if ca16::Dirt::is_subtype(val, ca16::Dirt::GRAVEL) {
                                        neigh_summary.dirt_s3_count += 1;
                                    }
                                } else {
                                    neigh_summary.add(0, dy as isize);
                                }
                            }
                        }
                    }
                }

                if let Some(res) = check_rules(p, &neigh_summary, splitmix32(idx as u32)) {
                    if res.new_val != p {
                        next[idx] = res.new_val;
                        stats.changed_cells += 1;

                        dirty_min = dirty_min.min(IVec3::new(x, y, z));
                        dirty_max = dirty_max.max(IVec3::new(x, y, z));

                        if res.delay > 0 {
                            scheduler.schedule(idx, res.delay);
                        }
                        wake_neighborhood(scheduler, n, x, y, z);
                    }
                }
            }
        }

        // --- 3. Physics Transport ---
        let b_min = (min_b - IVec3::ONE).max(IVec3::ZERO);
        let b_max = (max_b + IVec3::ONE).min(IVec3::splat(n as i32 - 1));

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
            if forward {
                for y in start_y..end_y {
                    let y_idx = (y as usize) * stride_y;
                    for z in start_z..end_z {
                        let z_idx = (z as usize) * stride_z;
                        let row_start = z_idx + y_idx;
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
}

/* ==================== Transport Logic ==================== */

#[inline(always)]
fn wake_neighborhood(scheduler: &mut CircularScheduler, n: u32, x: i32, y: i32, z: i32) {
    let ni = n as i32;
    let stride_y = n as usize;
    let stride_z = (n * n) as usize;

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
    scheduler: &mut CircularScheduler,
    n: u32,
    idx: usize,
    pos: IVec3,
    p: u16,
) -> u32 {
    let stride_y = n as usize;

    // 1. Fall Down (Gravity)
    if pos.y > 0 {
        let down_idx = idx - stride_y;
        let target = grid[down_idx];
        let target_ty = ca16::ty_raw(target);

        if target_ty == 0 || target_ty == 4 {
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
    scheduler: &mut CircularScheduler,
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

        let mut n_indices = [0usize; 8];
        let mut n_qtys = [0i32; 8];
        let mut n_is_air = [false; 8];
        let mut count = 0;
        let mut total_mass = q;
        let mut participants = 1;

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

        // Fast path check
        let safe = pos.x > 0 && pos.x < ni - 1 && pos.z > 0 && pos.z < ni - 1;

        for i in 0..8 {
            if !safe {
                // Map i to direction (replicated logic) to check bounds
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

                            // Wake neighbor logic simplified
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
