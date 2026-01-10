use crate::chunk::{CellLoc, SparseScheduler, SparseWorkspace, CHUNK_SIZE};
use crate::svo::Svo;
use glam::IVec3;
use rustc_hash::FxHashSet;

/* ==================== 1. MACROS ==================== */

#[macro_export]
macro_rules! define_voxel_registry {
    (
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
            // --- Hardcoded Bit Layout ---
            pub const TYPE_BITS: u16 = 8;
            pub const SUBTYPE_BITS: u16 = 4;
            pub const QTY_BITS: u16 = 16 - TYPE_BITS - SUBTYPE_BITS; // 4 bits

            pub const TOTAL_VARIANTS: usize = 1 << (TYPE_BITS + SUBTYPE_BITS);
            pub const MAX_TYPES: usize = 1 << TYPE_BITS;
            pub const QTY_MAX: u16 = (1u16 << QTY_BITS) - 1;
            pub const QTY_MASK: u16 = (1u16 << QTY_BITS) - 1;
            pub const SUBTYPE_MASK: u16 = (1u16 << SUBTYPE_BITS) - 1;
            pub const TYPE_MASK: u16 = (1u16 << TYPE_BITS) - 1;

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

                    #[inline(always)] pub fn matches(v: u16) -> bool { ty_raw(v) == ID }
                    #[inline(always)] pub fn new(subtype: u16, qty: u16) -> u16 { pack(CellType::$name, subtype, qty) }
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
                            p[sub_idx] = $sub_color;
                        )?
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
macro_rules! expand_rule_subtype {
    ($ty:ident, $lit:literal) => {
        $lit
    };
    ($ty:ident, $id:ident) => {
        mat::$ty::$id
    };
    ($ty:ident, ) => {
        0
    };
}

#[macro_export]
macro_rules! parse_rule_action {
    (Move, $($args:tt)*) => { { let arr = [ $($args)* ]; RuleAction::Move(IVec3::new(arr[0], arr[1], arr[2])) } };
    (Transfer, $($args:tt)*) => { { let arr = [ $($args)* ]; RuleAction::Transfer(IVec3::new(arr[0], arr[1], arr[2])) } };
    (Spread, $($args:tt)*) => { RuleAction::Spread };
    (Interact, $dx:expr, $dy:expr, $dz:expr, $target_ty:ident $( ( $($target_args:tt)* ) )? ) => {
        {
            let new_st = 0 + expand_rule_subtype!($target_ty, $($($target_args)*)?);
            RuleAction::Interact(
                IVec3::new($dx, $dy, $dz),
                mat::pack_raw(mat::$target_ty::ID, new_st as u16, 0)
            )
        }
    };
    ($ty:ident, $($args:tt)*) => {
        {
            let new_st = 0 + expand_rule_subtype!($ty, $($args)*);
            RuleAction::Set(mat::pack_raw(mat::$ty::ID, new_st as u16, 0))
        }
    };
}

#[macro_export]
macro_rules! define_automata {
    (
        registry: $registry:path,
        neighborhood: $neigh_struct:ident as $neigh_var:ident,
        rules {
            $(
                $src_ty:ident {
                    $(
                        $src_st:tt => $action:ident $( ( $($args:tt)* ) )?
                        $( after $delay:literal )?
                        $( chance 1 / $chance:literal )?
                        $( if $cond:expr )?;
                    )*
                }
            )*
        }
    ) => {
        use $registry as mat;

        #[derive(Clone, Copy)]
        pub struct $neigh_struct<'a> {
            pub grid: &'a [u16],
            pub center_idx: usize,
            pub n: i32,
            pub stride_y: usize,
            pub stride_z: usize,
            pub safe_bounds: bool,
            pub coords: IVec3, // Needed only if safe_bounds is false
            // Precomputed properties for extreme speed on common rules (gravity)
            pub below_is_empty: bool,
            pub below_is_solid: bool,
        }

        impl<'a> $neigh_struct<'a> {
            #[inline(always)]
            pub fn new(grid: &'a [u16], center_idx: usize, n: i32, coords: IVec3) -> Self {
                let stride_y = n as usize;
                let stride_z = (n as usize) * stride_y;
                let safe_bounds = coords.x > 0 && coords.x < n - 1 &&
                                  coords.y > 0 && coords.y < n - 1 &&
                                  coords.z > 0 && coords.z < n - 1;

                // Precompute below check
                let mut below_val = 0;
                if safe_bounds {
                     below_val = grid[center_idx - stride_y];
                } else if coords.y > 0 {
                     below_val = grid[center_idx - stride_y];
                }

                let below_is_empty = mat::is_air(below_val) || mat::Water::matches(below_val);

                Self {
                    grid,
                    center_idx,
                    n,
                    stride_y,
                    stride_z,
                    safe_bounds,
                    coords,
                    below_is_empty,
                    below_is_solid: !below_is_empty,
                }
            }

            #[inline(always)]
            pub fn get(&self, dx: isize, dy: isize, dz: isize) -> u16 {
                if self.safe_bounds {
                    // Optimized path: Direct pointer arithmetic (wrapped in safe slice index)
                    // We know bounds are safe, so just calculate offset.
                    let offset = dx + (dy * self.stride_y as isize) + (dz * self.stride_z as isize);
                    let idx = (self.center_idx as isize + offset) as usize;
                    return self.grid[idx];
                }

                // Slow path: Boundary checks
                let nx = self.coords.x as isize + dx;
                let ny = self.coords.y as isize + dy;
                let nz = self.coords.z as isize + dz;
                let nn = self.n as isize;

                if nx >= 0 && nx < nn && ny >= 0 && ny < nn && nz >= 0 && nz < nn {
                    let offset = dx + (dy * self.stride_y as isize) + (dz * self.stride_z as isize);
                    let idx = (self.center_idx as isize + offset) as usize;
                    self.grid[idx]
                } else {
                    0
                }
            }

            #[inline(always)] pub fn get_ty(&self, dx: isize, dy: isize, dz: isize) -> u16 { mat::ty_raw(self.get(dx, dy, dz)) }
            #[inline(always)] pub fn get_qty(&self, dx: isize, dy: isize, dz: isize) -> u16 { mat::qty(self.get(dx, dy, dz)) }

            // Lazy counting - replaces the expensive histogram calculation
            #[inline]
            pub fn count_ty(&self, ty: u16) -> u8 {
                let mut c = 0;
                // Unroll loop for common 3x3x3 neighborhood?
                // For now, simple loop is fine as it's only called when needed.
                for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            if self.get_ty(dx, dy, dz) == ty { c += 1; }
                        }
                    }
                }
                c
            }

            #[inline]
            pub fn count_variant(&self, ty: u16, st: u16) -> u8 {
                let mut c = 0;
                for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let v = self.get(dx, dy, dz);
                            if mat::ty_raw(v) == ty && mat::subtype(v) == st { c += 1; }
                        }
                    }
                }
                c
            }

            #[inline]
            pub fn count_above(&self, ty: u16) -> u8 {
                if self.get_ty(0, 1, 0) == ty { 1 } else { 0 }
            }

            #[inline]
            pub fn count_same_level(&self, ty: u16) -> u8 {
                let mut c = 0;
                for dz in -1..=1 {
                    for dx in -1..=1 {
                         // center is included in "same" logic of original code?
                         // Original code: if dy == 0 && dz == 0 && dx == 0 { self.same[ty] += 1; }
                         if self.get_ty(dx, 0, dz) == ty { c += 1; }
                    }
                }
                c
            }
        }

        #[derive(Clone, Copy, Debug)]
        pub enum RuleAction {
            Set(u16),
            Move(IVec3),
            Transfer(IVec3),
            Spread,
            Interact(IVec3, u16),
        }

        #[derive(Clone, Copy, Debug)]
        pub struct RuleResult { pub action: RuleAction, pub delay: u32 }

        #[inline(always)]
        pub fn check_rules(current_val: u16, $neigh_var: &$neigh_struct, _rng_seed: u32) -> Option<RuleResult> {
            let ty = mat::ty_raw(current_val);
            let st = mat::subtype(current_val);

            match ty {
                $(
                    mat::$src_ty::ID => {
                        $(
                            {
                                // Subtype Matcher
                                if check_subtype_match!(st, $src_ty, $src_st) {
                                    // Condition Matcher
                                    let condition_met = true $( && ($cond) )?;
                                    if condition_met {
                                        // Chance Matcher
                                        let chance_met = true $( && ($chance != 0) && ((_rng_seed % $chance) == 0) )?;
                                        if chance_met {
                                            let delay_val = 0 $( + $delay )?;
                                            return Some(RuleResult {
                                                action: parse_rule_action!($action, $($($args)*)?),
                                                delay: delay_val,
                                            });
                                        }
                                    }
                                }
                            }
                        )*
                    }
                )*
                _ => {}
            }
            None
        }
    };
}

/* ==================== 2. REGISTRY DEFINITION ==================== */
define_voxel_registry! {
    materials {
        Air   = 0 => { color: [0.0, 0.0, 0.0, 0.0] },
        Stone = 1 => { color: [0.5, 0.5, 0.5, 1.0] },
        Dirt  = 2 => {
            color: [0.45, 0.30, 0.15, 1.0],
            subtypes {
                DRY    = 0,
                MUD    = 1 => color: [0.25, 0.18, 0.13, 1.0],
                SAND   = 2 => color: [0.82, 0.78, 0.55, 1.0],
                GRAVEL = 3 => color: [0.45, 0.45, 0.48, 1.0]
            }
        },
        Veget = 3 => {
            color: [0.15, 0.90, 0.15, 1.0],
            subtypes {
                DECAY     = 0 => color: [0.55, 0.45, 0.25, 1.0],
                GROW1     = 1,
                SEA_GRASS = 2 => color: [0.00, 0.32, 0.30, 1.0],
                SHRUB     = 3 => color: [0.12, 0.70, 0.12, 1.0],
                LOG       = 4 => color: [0.36, 0.25, 0.15, 1.0],
                LEAF      = 5 => color: [0.35, 0.90, 0.25, 1.0]
            }
        },
        Water = 4 => { color: [0.1, 0.4, 0.8, 0.5] }
    }
}

/* ==================== 3. AUTOMATA RULES ==================== */
// Updated to use method calls (lazy eval) instead of array access
define_automata! {
    registry: ca16,
    neighborhood: Neighborhood as n,
    rules {
        Water {
            _ => Transfer(0, -1, 0) after 1
                if n.get_ty(0, -1, 0) == mat::Air::ID
                || (n.get_ty(0, -1, 0) == mat::Water::ID && n.get_qty(0, -1, 0) < mat::QTY_MAX);

            _ => Spread after 1;

            _ => Interact(0, -1, 0, Dirt(MUD)) after 5
                if n.get(0, -1, 0) == mat::Dirt::new(mat::Dirt::DRY, 0);

            _ => Air after 5
                if n.count_ty(mat::Water::ID) < 2
                && n.count_above(mat::Air::ID) > 0;
        }

        Stone {
            _ => Move(0, -1, 0) after 1 if n.below_is_empty;

            _ => Dirt(DRY) after 40
                if n.count_above(mat::Air::ID) > 0
                && n.count_ty(mat::Water::ID) > 0;
        }

        Dirt {
            _ => Move(0, -1, 0) after 1 if n.below_is_empty;

            _ => Move(1, 0, 0)  chance 1/8 if n.below_is_solid && n.get_ty(1, 0, 0) == mat::Air::ID;
            _ => Move(-1, 0, 0) chance 1/8 if n.below_is_solid && n.get_ty(-1, 0, 0) == mat::Air::ID;
            _ => Move(0, 0, 1)  chance 1/8 if n.below_is_solid && n.get_ty(0, 0, 1) == mat::Air::ID;
            _ => Move(0, 0, -1) chance 1/8 if n.below_is_solid && n.get_ty(0, 0, -1) == mat::Air::ID;

            DRY  => Veget(DECAY) after 30 if n.count_above(mat::Air::ID) > 0;
            DRY  => Dirt(MUD)    after 5  if n.count_above(mat::Water::ID) > 0;
            DRY  => Dirt(MUD)    after 5  if n.count_same_level(mat::Water::ID) > 0;

            MUD  => Stone(0)     after 30 if n.count_above(mat::Stone::ID) > 0 || n.count_above(mat::Dirt::ID) > 0;
            MUD  => Dirt(DRY)    after 10 if n.count_above(mat::Air::ID) > 0 && n.count_same_level(mat::Water::ID) == 0;

            SAND => Dirt(MUD)    after 120 if n.count_ty(mat::Water::ID) > 10;
            SAND => Dirt(DRY)    after 400 if n.count_ty(mat::Veget::ID) > 0 && n.count_same_level(mat::Water::ID) == 0;
        }
        Veget {
            GROW1     => Veget(SEA_GRASS) after 5  if n.count_above(mat::Water::ID) > 0 || n.count_same_level(mat::Water::ID) > 0;
            GROW1     => Stone(0)         after 20 chance 1/4 if n.count_above(mat::Water::ID) > 0 || n.count_same_level(mat::Water::ID) > 0;
            GROW1 => Move(0, -1, 0) after 1 if n.below_is_empty;
            DECAY => Move(0, -1, 0) after 1 if n.below_is_empty;
            SEA_GRASS => Move(0, -1, 0) after 1 if n.below_is_empty;
            SHRUB     => Move(0, -1, 0) after 1 if n.below_is_empty;

            GROW1 => Move(1, -1, 0)  chance 1/4 if n.below_is_solid && n.get_ty(1, -1, 0) == mat::Air::ID;
            GROW1 => Move(-1, -1, 0) chance 1/4 if n.below_is_solid && n.get_ty(-1, -1, 0) == mat::Air::ID;
            GROW1 => Move(0, -1, 1)  chance 1/4 if n.below_is_solid && n.get_ty(0, -1, 1) == mat::Air::ID;
            GROW1 => Move(0, -1, -1) chance 1/4 if n.below_is_solid && n.get_ty(0, -1, -1) == mat::Air::ID;

            DECAY => Move(1, -1, 0)  chance 1/4 if n.below_is_solid && n.get_ty(1, -1, 0) == mat::Air::ID;
            DECAY => Move(-1, -1, 0) chance 1/4 if n.below_is_solid && n.get_ty(-1, -1, 0) == mat::Air::ID;
            DECAY => Move(0, -1, 1)  chance 1/4 if n.below_is_solid && n.get_ty(0, -1, 1) == mat::Air::ID;
            DECAY => Move(0, -1, -1) chance 1/4 if n.below_is_solid && n.get_ty(0, -1, -1) == mat::Air::ID;

            DECAY => Move(1, 0, 0)  chance 1/12 if n.below_is_solid && n.get_ty(1, 0, 0) == mat::Air::ID;
            DECAY => Move(-1, 0, 0) chance 1/12 if n.below_is_solid && n.get_ty(-1, 0, 0) == mat::Air::ID;
            DECAY => Move(0, 0, 1)  chance 1/12 if n.below_is_solid && n.get_ty(0, 0, 1) == mat::Air::ID;
            DECAY => Move(0, 0, -1) chance 1/12 if n.below_is_solid && n.get_ty(0, 0, -1) == mat::Air::ID;

            GROW1     => Dirt(SAND)       after 2  if n.count_same_level(mat::Water::ID) > 0;
            GROW1     => Veget(LOG)       after 80 chance 1/64
                if n.get_ty(0, 1, 0) == mat::Air::ID
                && n.get(1, 0, 0) == mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(-1, 0, 0) == mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(0, 0, 1) == mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(0, 0, -1) == mat::Veget::new(mat::Veget::GROW1, 0);
            GROW1     => Veget(SHRUB)     after 20 chance 1/4 if n.count_ty(mat::Veget::ID) < 4;
            GROW1     => Veget(GROW1)     after 40;

            DECAY     => Veget(GROW1)     after 5  if n.count_above(mat::Air::ID) > 0;
            DECAY     => Veget(SEA_GRASS) after 5  if n.count_above(mat::Water::ID) > 0;
            DECAY     => Dirt(DRY)        after 10;

            SEA_GRASS => Veget(SEA_GRASS) after 40 if n.count_above(mat::Water::ID) > 0;
            SEA_GRASS => Dirt(DRY)        after 40 if n.count_ty(mat::Water::ID) <= 2;

            SHRUB     => Interact(0, 1, 0, Veget(SHRUB)) after 20 chance 1/20
                if n.get_ty(0, 1, 0) == mat::Air::ID
                && (n.get(1, 0, 0) == mat::Veget::new(mat::Veget::GROW1, 0)
                || n.get(-1, 0, 0) == mat::Veget::new(mat::Veget::GROW1, 0)
                || n.get(0, 0, 1) == mat::Veget::new(mat::Veget::GROW1, 0)
                || n.get(0, 0, -1) == mat::Veget::new(mat::Veget::GROW1, 0)
                || n.get(0, -1, 0) == mat::Veget::new(mat::Veget::GROW1, 0));
            SHRUB     => Interact(1, 0, 0, Veget(SHRUB)) chance 1/24 if n.get(1, 0, 0) == mat::Veget::new(mat::Veget::GROW1, 0);
            SHRUB     => Interact(-1, 0, 0, Veget(SHRUB)) chance 1/24 if n.get(-1, 0, 0) == mat::Veget::new(mat::Veget::GROW1, 0);
            SHRUB     => Interact(0, 0, 1, Veget(SHRUB)) chance 1/24 if n.get(0, 0, 1) == mat::Veget::new(mat::Veget::GROW1, 0);
            SHRUB     => Interact(0, 0, -1, Veget(SHRUB)) chance 1/24 if n.get(0, 0, -1) == mat::Veget::new(mat::Veget::GROW1, 0);
            SHRUB     => Veget(LOG)       after 120 chance 1/48
                if (n.get(1, 0, 0) == mat::Veget::new(mat::Veget::GROW1, 0)
                || n.get(-1, 0, 0) == mat::Veget::new(mat::Veget::GROW1, 0)
                || n.get(0, 0, 1) == mat::Veget::new(mat::Veget::GROW1, 0)
                || n.get(0, 0, -1) == mat::Veget::new(mat::Veget::GROW1, 0)
                || n.get(0, -1, 0) == mat::Veget::new(mat::Veget::GROW1, 0));
            SHRUB     => Veget(SHRUB)     after 40;

            LOG       => Interact(0, 1, 0, Veget(LOG)) after 24 chance 1/2
                if n.get_ty(0, 1, 0) == mat::Air::ID
                && n.get(0, -1, 0) == mat::Veget::new(mat::Veget::LOG, 0);
            LOG       => Interact(0, 1, 0, Veget(LOG)) after 30
                if n.get_ty(0, 1, 0) == mat::Air::ID
                && (n.get(1, 0, 0) == mat::Veget::new(mat::Veget::GROW1, 0)
                || n.get(-1, 0, 0) == mat::Veget::new(mat::Veget::GROW1, 0)
                || n.get(0, 0, 1) == mat::Veget::new(mat::Veget::GROW1, 0)
                || n.get(0, 0, -1) == mat::Veget::new(mat::Veget::GROW1, 0)
                || n.get(0, -1, 0) == mat::Veget::new(mat::Veget::GROW1, 0));
            LOG       => Interact(0, 1, 0, Veget(LEAF)) after 30
                if n.get_ty(0, 1, 0) == mat::Air::ID
                && n.get(1, 0, 0) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(-1, 0, 0) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(0, 0, 1) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(0, 0, -1) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(0, -1, 0) != mat::Veget::new(mat::Veget::GROW1, 0);
            LOG       => Interact(1, 0, 0, Veget(LEAF)) chance 1/1
                if n.get_ty(1, 0, 0) == mat::Air::ID
                && n.get_ty(1, -1, 0) == mat::Air::ID
                && n.get(1, 0, 0) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(-1, 0, 0) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(0, 0, 1) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(0, 0, -1) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(0, -1, 0) != mat::Veget::new(mat::Veget::GROW1, 0);
            LOG       => Interact(-1, 0, 0, Veget(LEAF)) chance 1/1
                if n.get_ty(-1, 0, 0) == mat::Air::ID
                && n.get_ty(-1, -1, 0) == mat::Air::ID
                && n.get(1, 0, 0) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(-1, 0, 0) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(0, 0, 1) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(0, 0, -1) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(0, -1, 0) != mat::Veget::new(mat::Veget::GROW1, 0);
            LOG       => Interact(0, 0, 1, Veget(LEAF)) chance 1/1
                if n.get_ty(0, 0, 1) == mat::Air::ID
                && n.get_ty(0, -1, 1) == mat::Air::ID
                && n.get(1, 0, 0) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(-1, 0, 0) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(0, 0, 1) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(0, 0, -1) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(0, -1, 0) != mat::Veget::new(mat::Veget::GROW1, 0);
            LOG       => Interact(0, 0, -1, Veget(LEAF)) chance 1/1
                if n.get_ty(0, 0, -1) == mat::Air::ID
                && n.get_ty(0, -1, -1) == mat::Air::ID
                && n.get(1, 0, 0) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(-1, 0, 0) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(0, 0, 1) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(0, 0, -1) != mat::Veget::new(mat::Veget::GROW1, 0)
                && n.get(0, -1, 0) != mat::Veget::new(mat::Veget::GROW1, 0);
            LOG       => Veget(DECAY)     after 900 chance 1/3
                if n.count_above(mat::Air::ID) > 0;
            LOG       => Dirt(DRY)        after 10 if n.count_ty(mat::Water::ID) > 2;
            LOG       => Veget(LOG)       after 40;
            LOG       => Veget(DECAY)     after 500 if n.count_ty(mat::Water::ID) > 0;
            LEAF      => Dirt(MUD)        after 10 if n.count_ty(mat::Water::ID) > 0;

            LEAF      => Interact(1, 0, 0, Veget(LEAF)) chance 1/8
                if n.get_ty(1, 0, 0) == mat::Air::ID
                && n.get_ty(1, -1, 0) == mat::Air::ID
                && n.count_variant(mat::Veget::ID, mat::Veget::LOG) > 0
                && n.count_variant(mat::Veget::ID, mat::Veget::LEAF) < 10;
            LEAF      => Interact(-1, 0, 0, Veget(LEAF)) chance 1/8
                if n.get_ty(-1, 0, 0) == mat::Air::ID
                && n.get_ty(-1, -1, 0) == mat::Air::ID
                && n.count_variant(mat::Veget::ID, mat::Veget::LOG) > 0
                && n.count_variant(mat::Veget::ID, mat::Veget::LEAF) < 10;
            LEAF      => Interact(0, 0, 1, Veget(LEAF)) chance 1/8
                if n.get_ty(0, 0, 1) == mat::Air::ID
                && n.get_ty(0, -1, 1) == mat::Air::ID
                && n.count_variant(mat::Veget::ID, mat::Veget::LOG) > 0
                && n.count_variant(mat::Veget::ID, mat::Veget::LEAF) < 10;
            LEAF      => Interact(0, 0, -1, Veget(LEAF)) chance 1/8
                if n.get_ty(0, 0, -1) == mat::Air::ID
                && n.get_ty(0, -1, -1) == mat::Air::ID
                && n.count_variant(mat::Veget::ID, mat::Veget::LOG) > 0
                && n.count_variant(mat::Veget::ID, mat::Veget::LEAF) < 10;
            LEAF      => Interact(1, 1, 0, Veget(LEAF)) chance 1/24
                if n.get_ty(1, 1, 0) == mat::Air::ID
                && n.get_ty(1, 0, 0) == mat::Air::ID
                && n.count_variant(mat::Veget::ID, mat::Veget::LOG) > 0
                && n.count_variant(mat::Veget::ID, mat::Veget::LEAF) < 10;
            LEAF      => Interact(-1, 1, 0, Veget(LEAF)) chance 1/24
                if n.get_ty(-1, 1, 0) == mat::Air::ID
                && n.get_ty(-1, 0, 0) == mat::Air::ID
                && n.count_variant(mat::Veget::ID, mat::Veget::LOG) > 0
                && n.count_variant(mat::Veget::ID, mat::Veget::LEAF) < 10;
            LEAF      => Interact(0, 1, 1, Veget(LEAF)) chance 1/24
                if n.get_ty(0, 1, 1) == mat::Air::ID
                && n.get_ty(0, 0, 1) == mat::Air::ID
                && n.count_variant(mat::Veget::ID, mat::Veget::LOG) > 0
                && n.count_variant(mat::Veget::ID, mat::Veget::LEAF) < 10;
            LEAF      => Interact(0, 1, -1, Veget(LEAF)) chance 1/24
                if n.get_ty(0, 1, -1) == mat::Air::ID
                && n.get_ty(0, 0, -1) == mat::Air::ID
                && n.count_variant(mat::Veget::ID, mat::Veget::LOG) > 0
                && n.count_variant(mat::Veget::ID, mat::Veget::LEAF) < 10;

            LEAF      => Move(0, -1, 0) after 1
                if n.get_ty(0, -1, 0) == mat::Air::ID
                && n.get(0, 1, 0) != mat::Veget::new(mat::Veget::LOG, 0)
                && n.get(0, 1, 0) != mat::Veget::new(mat::Veget::SHRUB, 0)
                && n.get(0, 1, 0) != mat::Veget::new(mat::Veget::LEAF, 0)
                && n.get(1, 0, 0) != mat::Veget::new(mat::Veget::LOG, 0)
                && n.get(1, 0, 0) != mat::Veget::new(mat::Veget::SHRUB, 0)
                && n.get(1, 0, 0) != mat::Veget::new(mat::Veget::LEAF, 0)
                && n.get(-1, 0, 0) != mat::Veget::new(mat::Veget::LOG, 0)
                && n.get(-1, 0, 0) != mat::Veget::new(mat::Veget::SHRUB, 0)
                && n.get(-1, 0, 0) != mat::Veget::new(mat::Veget::LEAF, 0)
                && n.get(0, 0, 1) != mat::Veget::new(mat::Veget::LOG, 0)
                && n.get(0, 0, 1) != mat::Veget::new(mat::Veget::SHRUB, 0)
                && n.get(0, 0, 1) != mat::Veget::new(mat::Veget::LEAF, 0)
                && n.get(0, 0, -1) != mat::Veget::new(mat::Veget::LOG, 0)
                && n.get(0, 0, -1) != mat::Veget::new(mat::Veget::SHRUB, 0)
                && n.get(0, 0, -1) != mat::Veget::new(mat::Veget::LEAF, 0);
            LEAF      => Veget(LEAF)      after 40;

            LEAF      => Dirt(MUD)        after 1  if n.count_above(mat::Water::ID) > 0 || n.count_same_level(mat::Water::ID) > 0;
            _         => Veget(DECAY)     after 50;
        }

    }
}

/* ==================== 4. SPARSE CHUNK-BASED SIMULATION ==================== */

/// Statistics for simulation step
#[derive(Clone, Copy, Debug, Default)]
pub struct StepStats {
    pub changed_cells: u32,
    pub moved_water_units: u32,
    pub scheduled_count: u32,
    pub chunks_loaded: u32,
    pub chunks_flushed: u32,
    pub cache_hits: u64,
    pub cache_misses: u64,
    /// Total number of chunks in the world
    pub total_chunks: u32,
    /// Number of chunks currently active (loaded in cache)
    pub active_chunks: u32,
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
    /// Sparse chunk-based simulation step
    pub fn step_terrain_with_stats(
        &self,
        workspace: &mut SparseWorkspace,
    ) -> (Svo, StepStats) {
        let n = self.padded_size;
        if n == 0 {
            return (self.clone(), StepStats::default());
        }

        let mut stats = StepStats::default();
        
        // Initialize workspace if needed
        if workspace.world_size != n {
            workspace.init(self);
        }

        // Update SVO snapshot for loading
        workspace.update_svo_snapshot(self.clone());

        // Tick the cache for LRU
        workspace.cache.tick();

        // --- Bootstrap: Schedule initial chunks if first tick ---
        if workspace.scheduler.current_tick == 0 {
            self.bootstrap_sparse_scheduler(workspace);
        }

        // --- Handle bootstrap mode: process scheduled chunks ---
        let current_tick = workspace.scheduler.current_tick + 1;  // Pre-increment for chunk collection
        if workspace.scheduler.bootstrap_mode {
            // Collect chunks ready for this tick
            let ready_chunks = workspace.scheduler.collect_chunks_for_tick(current_tick);
            
            // Expand each chunk to individual cell events
            for chunk_coords in ready_chunks {
                // Load chunk
                if !workspace.cache.is_loaded(chunk_coords) {
                    let chunk = workspace.load_chunk_from_svo(chunk_coords);
                    if let Some(evicted) = workspace.cache.insert(chunk) {
                        if evicted.dirty {
                            stats.chunks_flushed += 1;
                        }
                    }
                    stats.chunks_loaded += 1;
                }
                
                // Schedule all non-air cells in this chunk
                let world_base = SparseWorkspace::chunk_to_world(chunk_coords);
                for local_idx in 0..(CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE) as usize {
                    let (lx, ly, lz) = crate::chunk::Chunk::idx_to_local(local_idx);
                    let wx = world_base.x + lx as i32;
                    let wy = world_base.y + ly as i32;
                    let wz = world_base.z + lz as i32;
                    
                    let val = workspace.get_voxel(wx, wy, wz);
                    if !ca16::is_air(val) {
                        workspace.scheduler.schedule_world(wx, wy, wz, 1);
                    }
                }
            }
            
            // Disable bootstrap mode once all chunks are expanded
            if !workspace.scheduler.has_scheduled_chunks() {
                workspace.scheduler.bootstrap_mode = false;
            }
        }

        // --- Collect events for this tick ---
        let mut events = Vec::new();
        let has_events = workspace.scheduler.collect_batch(&mut events);

        if !has_events {
            return (self.clone(), stats);
        }

        stats.scheduled_count = events.len() as u32;
        let current_tick = workspace.scheduler.current_tick;

        // --- Process events ---
        // We need to track dirty chunks for the final SVO update
        let mut dirty_min = IVec3::splat(n as i32);
        let mut dirty_max = IVec3::splat(-1);

        for loc in events {
            if !workspace.scheduler.is_valid_event(&loc, current_tick) {
                continue;
            }
            workspace.scheduler.clear_lookup(&loc);

            // Get the cell position
            let world_pos = loc.to_world();
            
            // Ensure chunk is loaded
            let chunk_coords = SparseWorkspace::world_to_chunk(world_pos.x, world_pos.y, world_pos.z);
            
            // Load the chunk if not present
            if !workspace.cache.is_loaded(chunk_coords) {
                let chunk = workspace.load_chunk_from_svo(chunk_coords);
                if let Some(evicted) = workspace.cache.insert(chunk) {
                    if evicted.dirty {
                        stats.chunks_flushed += 1;
                    }
                }
                stats.chunks_loaded += 1;
            }

            // Get current value
            let p = workspace.get_voxel(world_pos.x, world_pos.y, world_pos.z);
            if ca16::is_air(p) {
                continue;
            }

            // Check rules and apply action
            let rng_seed = splitmix32(
                (loc.local_idx as u32)
                    .wrapping_add(current_tick as u32)
                    .wrapping_add((chunk_coords.x as u32) << 16)
                    .wrapping_add((chunk_coords.y as u32) << 8)
                    .wrapping_add(chunk_coords.z as u32)
            );

            // Create neighborhood and check rules
            // We need to use the dense-style neighborhood check since our rules use that interface
            let rule_result = {
                // Build a small local buffer for the neighborhood (3x3x3)
                // get_voxel handles chunk loading internally
                let mut local_grid = [0u16; 27];
                for (i, dz) in (-1i32..=1).enumerate() {
                    for (j, dy) in (-1i32..=1).enumerate() {
                        for (k, dx) in (-1i32..=1).enumerate() {
                            let nx = world_pos.x + dx;
                            let ny = world_pos.y + dy;
                            let nz = world_pos.z + dz;
                            let idx = k + j * 3 + i * 9;
                            local_grid[idx] = workspace.get_voxel(nx, ny, nz);
                        }
                    }
                }

                // Create neighborhood using the existing struct, with center at (1,1,1)
                // center_idx = 1 + 1*3 + 1*9 = 13
                let center_idx = 13;
                let neigh = Neighborhood::new(&local_grid, center_idx, 3, IVec3::ONE);
                check_rules(p, &neigh, rng_seed)
            };

            if let Some(res) = rule_result {
                apply_sparse_action(
                    res,
                    world_pos,
                    p,
                    n as i32,
                    workspace,
                    &mut stats,
                    &mut dirty_min,
                    &mut dirty_max,
                    current_tick,
                );
            }
        }

        // Update stats from cache
        stats.cache_hits = workspace.cache.stats.hits;
        stats.cache_misses = workspace.cache.stats.misses;
        
        // Cleanup chunks that haven't been accessed in 64 ticks
        // This keeps memory usage bounded while simulation is running
        workspace.cache.cleanup_old_chunks(64);
        
        // Update chunk stats
        stats.total_chunks = workspace.chunks_per_axis.pow(3);
        stats.active_chunks = workspace.cache.loaded_count() as u32;

        // --- Finalize: Build new SVO from dirty chunks ---
        if dirty_min.x > dirty_max.x {
            return (self.clone(), stats);
        }

        // Clamp dirty bounds to world size
        dirty_min = dirty_min.max(IVec3::ZERO);
        dirty_max = dirty_max.min(IVec3::splat(n as i32 - 1));

        let new_svo = workspace.finalize_with_bounds(dirty_min, dirty_max);
        workspace.update_svo_snapshot(new_svo.clone());

        (new_svo, stats)
    }

    /// Bootstrap the sparse scheduler with initial non-air cells
    /// Uses chunk-based scheduling to reduce memory overhead
    fn bootstrap_sparse_scheduler(&self, workspace: &mut SparseWorkspace) {
        let n = self.padded_size;
        let chunk_size = CHUNK_SIZE;
        let mut scheduled_chunks = FxHashSet::default();
        
        if let Some(root) = self.root {
            self.walk_leaves(root, 0, 0, 0, n, &mut |x0, y0, z0, _sz, v| {
                if ca16::is_air(v) {
                    return;
                }
                
                // Get chunk containing this leaf and schedule the whole chunk
                let cx = (x0 / chunk_size) as i32;
                let cy = (y0 / chunk_size) as i32;
                let cz = (z0 / chunk_size) as i32;
                let chunk_coords = IVec3::new(cx, cy, cz);
                
                if !scheduled_chunks.contains(&chunk_coords) {
                    scheduled_chunks.insert(chunk_coords);
                    workspace.scheduler.schedule_chunk(chunk_coords, 1);
                }
            });
        }
        
        // Enable bootstrap mode so the simulation knows to process chunks
        workspace.scheduler.bootstrap_mode = true;
        
        #[cfg(debug_assertions)]
        eprintln!("Bootstrap scheduled {} chunks", scheduled_chunks.len());
    }
}

/// Apply an action in sparse mode
#[allow(clippy::too_many_arguments)]
fn apply_sparse_action(
    res: RuleResult,
    pos: IVec3,
    p: u16,
    n: i32,
    workspace: &mut SparseWorkspace,
    stats: &mut StepStats,
    d_min: &mut IVec3,
    d_max: &mut IVec3,
    current_tick: u64,
) {
    let mut mark_dirty = |c: IVec3| {
        *d_min = d_min.min(c);
        *d_max = d_max.max(c);
    };

    let valid_pos = |p: IVec3| -> bool {
        p.x >= 0 && p.x < n && p.y >= 0 && p.y < n && p.z >= 0 && p.z < n
    };

    match res.action {
        RuleAction::Set(new_val) => {
            let current = workspace.get_voxel(pos.x, pos.y, pos.z);
            if current != new_val {
                workspace.set_voxel(pos.x, pos.y, pos.z, new_val);
                stats.changed_cells += 1;
                mark_dirty(pos);
                if res.delay > 0 {
                    let loc = CellLoc::from_world(pos.x, pos.y, pos.z);
                    workspace.scheduler.schedule(loc, res.delay);
                }
                sparse_wake_neighborhood(&mut workspace.scheduler, n, pos);
            }
        }
        RuleAction::Move(offset) => {
            let n_pos = pos + offset;
            if valid_pos(n_pos) {
                let t_val = workspace.get_voxel(n_pos.x, n_pos.y, n_pos.z);
                let t_ty = ca16::ty_raw(t_val);
                if t_ty == ca16::Air::ID || t_ty == ca16::Water::ID {
                    workspace.set_voxel(n_pos.x, n_pos.y, n_pos.z, p);
                    workspace.set_voxel(pos.x, pos.y, pos.z, t_val);
                    stats.changed_cells += 1;
                    mark_dirty(pos);
                    mark_dirty(n_pos);
                    if res.delay > 0 {
                        let loc = CellLoc::from_world(n_pos.x, n_pos.y, n_pos.z);
                        workspace.scheduler.schedule(loc, res.delay);
                    }
                    sparse_wake_neighborhood(&mut workspace.scheduler, n, pos);
                    sparse_wake_neighborhood(&mut workspace.scheduler, n, n_pos);
                } else if res.delay > 0 {
                    let loc = CellLoc::from_world(pos.x, pos.y, pos.z);
                    workspace.scheduler.schedule(loc, res.delay.max(2));
                }
            }
        }
        RuleAction::Transfer(offset) => {
            if !apply_sparse_fluid_physics(
                pos, p, offset, workspace, stats, n, d_min, d_max, current_tick,
            ) && res.delay > 0 {
                let loc = CellLoc::from_world(pos.x, pos.y, pos.z);
                workspace.scheduler.schedule(loc, res.delay);
            }
        }
        RuleAction::Spread => {
            // Find valid spread targets
            let mut air_dirs = [IVec3::ZERO; 4];
            let mut fluid_dirs = [IVec3::ZERO; 4];
            let mut ac = 0;
            let mut fc = 0;
            let src_ty = ca16::ty_raw(p);
            let src_st = ca16::subtype(p);
            let src_qty = ca16::qty(p) as i32;

            for dir in [IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z] {
                let n_pos = pos + dir;
                if valid_pos(n_pos) {
                    let n_val = workspace.get_voxel(n_pos.x, n_pos.y, n_pos.z);
                    let n_ty = ca16::ty_raw(n_val);
                    if n_ty == ca16::Air::ID {
                        air_dirs[ac] = dir;
                        ac += 1;
                    } else if n_ty == src_ty
                        && ca16::subtype(n_val) == src_st
                        && src_qty > ca16::qty(n_val) as i32
                    {
                        fluid_dirs[fc] = dir;
                        fc += 1;
                    }
                }
            }

            let mut did_flow = false;
            if ac > 0 {
                let r = splitmix32(pos.x as u32 + stats.changed_cells);
                did_flow = apply_sparse_fluid_physics(
                    pos, p, air_dirs[(r as usize) % ac],
                    workspace, stats, n, d_min, d_max, current_tick,
                );
            } else if fc > 0 {
                let r = splitmix32(pos.x as u32 + stats.changed_cells);
                did_flow = apply_sparse_fluid_physics(
                    pos, p, fluid_dirs[(r as usize) % fc],
                    workspace, stats, n, d_min, d_max, current_tick,
                );
            }

            if !did_flow && (ac > 0 || fc > 0) && res.delay > 0 {
                let loc = CellLoc::from_world(pos.x, pos.y, pos.z);
                workspace.scheduler.schedule(loc, res.delay);
            }
        }
        RuleAction::Interact(offset, new_val) => {
            let n_pos = pos + offset;
            if valid_pos(n_pos) {
                let current = workspace.get_voxel(n_pos.x, n_pos.y, n_pos.z);
                if current != new_val {
                    workspace.set_voxel(n_pos.x, n_pos.y, n_pos.z, new_val);
                    stats.changed_cells += 1;
                    mark_dirty(n_pos);
                    sparse_wake_neighborhood(&mut workspace.scheduler, n, n_pos);
                    let loc = CellLoc::from_world(pos.x, pos.y, pos.z);
                    workspace.scheduler.schedule(loc, 1);
                }
            }
        }
    }
}

/// Sparse fluid physics
#[allow(clippy::too_many_arguments)]
fn apply_sparse_fluid_physics(
    src_pos: IVec3,
    _src_val: u16,
    offset: IVec3,
    workspace: &mut SparseWorkspace,
    stats: &mut StepStats,
    n: i32,
    d_min: &mut IVec3,
    d_max: &mut IVec3,
    current_tick: u64,
) -> bool {
    let flip = (current_tick & 1) != 0;

    // Flip lateral directions alternating each tick
    let offset = if offset.y == 0 {
        if offset == IVec3::X {
            if flip { IVec3::NEG_X } else { IVec3::X }
        } else if offset == IVec3::NEG_X {
            if flip { IVec3::X } else { IVec3::NEG_X }
        } else if offset == IVec3::Z {
            if flip { IVec3::NEG_Z } else { IVec3::Z }
        } else if offset == IVec3::NEG_Z {
            if flip { IVec3::Z } else { IVec3::NEG_Z }
        } else {
            offset
        }
    } else {
        offset
    };

    // Get latest source value
    let src_val = workspace.get_voxel(src_pos.x, src_pos.y, src_pos.z);
    let src_ty = ca16::ty_raw(src_val);
    if src_ty == ca16::Air::ID {
        return false;
    }
    let src_st = ca16::subtype(src_val);
    let mut q = ca16::qty(src_val) as i32;
    if q <= 0 {
        return false;
    }

    let t_pos = src_pos + offset;
    if t_pos.x < 0 || t_pos.x >= n || t_pos.y < 0 || t_pos.y >= n || t_pos.z < 0 || t_pos.z >= n {
        return false;
    }

    let t_val = workspace.get_voxel(t_pos.x, t_pos.y, t_pos.z);
    let t_ty = ca16::ty_raw(t_val);

    let mut move_amt = 0;

    if t_ty == ca16::Air::ID {
        let mut has_water_above = false;
        if src_pos.y + 1 < n {
            let a_val = workspace.get_voxel(src_pos.x, src_pos.y + 1, src_pos.z);
            has_water_above = ca16::ty_raw(a_val) == src_ty && ca16::subtype(a_val) == src_st;
        }

        if offset.y < 0 {
            move_amt = q;
        } else if offset.y == 0 {
            move_amt = if has_water_above { q } else { (q + 1) / 2 };
        } else {
            move_amt = (q + 1) / 2;
        }
    } else if t_ty == src_ty && ca16::subtype(t_val) == src_st {
        let t_q = ca16::qty(t_val) as i32;
        if offset.y < 0 {
            let space = ca16::QTY_MAX as i32 - t_q;
            move_amt = q.min(space);
        } else if q > t_q {
            move_amt = (q - t_q + 1) / 2;
        }
    }

    if move_amt <= 0 {
        return false;
    }

    q -= move_amt;

    let target_base_q = if t_ty == ca16::Air::ID {
        0
    } else {
        ca16::qty(t_val) as i32
    };
    
    workspace.set_voxel(t_pos.x, t_pos.y, t_pos.z, 
        ca16::pack_raw(src_ty, src_st, (target_base_q + move_amt) as u16));

    if q > 0 {
        workspace.set_voxel(src_pos.x, src_pos.y, src_pos.z,
            ca16::pack_raw(src_ty, src_st, q as u16));
        let loc = CellLoc::from_world(src_pos.x, src_pos.y, src_pos.z);
        workspace.scheduler.schedule(loc, 1);
    } else {
        workspace.set_voxel(src_pos.x, src_pos.y, src_pos.z, 0);
    }

    stats.moved_water_units += move_amt as u32;
    *d_min = d_min.min(src_pos.min(t_pos));
    *d_max = d_max.max(src_pos.max(t_pos));

    sparse_wake_neighborhood(&mut workspace.scheduler, n, src_pos);
    sparse_wake_neighborhood(&mut workspace.scheduler, n, t_pos);

    let t_loc = CellLoc::from_world(t_pos.x, t_pos.y, t_pos.z);
    workspace.scheduler.schedule(t_loc, 1);

    // Wake above after falling
    if offset.y < 0 && src_pos.y + 1 < n {
        let a_loc = CellLoc::from_world(src_pos.x, src_pos.y + 1, src_pos.z);
        workspace.scheduler.schedule(a_loc, 0);
    }

    true
}

#[inline(always)]
fn sparse_wake_neighborhood(scheduler: &mut SparseScheduler, n: i32, pos: IVec3) {
    let min = pos - IVec3::ONE;
    let max = pos + IVec3::ONE;

    let sx = min.x.max(0);
    let ex = max.x.min(n - 1);
    let sy = min.y.max(0);
    let ey = max.y.min(n - 1);
    let sz = min.z.max(0);
    let ez = max.z.min(n - 1);

    for cz in sz..=ez {
        for cy in sy..=ey {
            for cx in sx..=ex {
                scheduler.wake_neighbor(cx, cy, cz);
            }
        }
    }
}
