use crate::svo::Svo;
use glam::IVec3;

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

        // --- 2. Populate Dense Grid ---
        workspace.current.fill(0);
        let mut min_b = IVec3::splat(n as i32);
        let mut max_b = IVec3::splat(-1);
        let mut has_content = false;
        let stride_y = n as usize;
        let stride_z = (n * n) as usize;

        if let Some(root) = self.root {
            let mut vol = 0;
            self.walk_leaves(root, 0, 0, 0, n, &mut |x0, y0, z0, sz, v| {
                if ca16::is_air(v) {
                    return;
                }
                has_content = true;
                vol += (sz * sz * sz) as u32;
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
                        workspace.current[row_start..row_start + sz as usize].fill(v);
                    }
                }
            });
            stats.total_non_air = vol;
        }

        if !has_content {
            return (self.clone(), StepStats::default());
        }

        workspace.next.copy_from_slice(&workspace.current);

        // --- 3. Initial Scheduling (Bootstrap) ---
        if workspace.scheduler.current_tick == 0 {
            for (idx, &val) in workspace.current.iter().enumerate() {
                if !ca16::is_air(val) {
                    workspace.scheduler.schedule(idx, 1);
                }
            }
        }

        // --- 4. Process Events ---
        workspace.processing_queue.clear();
        let has_events = workspace
            .scheduler
            .collect_batch(&mut workspace.processing_queue);

        let mut dirty_min = IVec3::splat(n as i32);
        let mut dirty_max = IVec3::splat(-1);

        if has_events {
            stats.scheduled_count = workspace.processing_queue.len() as u32;
            let current_tick = workspace.scheduler.current_tick;

            if (current_tick & 1) != 0 {
                let mut start = 0usize;
                while start < workspace.processing_queue.len() {
                    let idx0 = workspace.processing_queue[start];
                    let y0 = (idx0 % stride_z) / stride_y;

                    let mut end = start + 1;
                    while end < workspace.processing_queue.len() {
                        let yi = (workspace.processing_queue[end] % stride_z) / stride_y;
                        if yi != y0 {
                            break;
                        }
                        end += 1;
                    }

                    workspace.processing_queue[start..end].reverse();
                    start = end;
                }
            }

            let SimulationWorkspace {
                ref mut next,
                ref mut scheduler,
                ref processing_queue,
                ..
            } = workspace;

            // Immutable view for rules to read from (to avoid reading own writes in same tick/phase)
            // Note: In this specific architecture, rules read 'next' (which acts as current) and modify 'next'.
            // To be strictly correct, we should read 'current', but 'next' accumulates changes.
            // The optimization here passes 'next' as the read source for neighborhood.

            for &idx in processing_queue {
                if !scheduler.is_valid_event(idx, current_tick) {
                    continue;
                }
                scheduler.clear_lookup(idx);

                let p = next[idx];
                if ca16::is_air(p) {
                    continue;
                }

                // Decode Position
                let z = (idx / stride_z) as i32;
                let rem = idx % stride_z;
                let y = (rem / stride_y) as i32;
                let x = (rem % stride_y) as i32;

                // OPTIMIZED: Create lightweight View instead of massive struct copy
                // We pass `next` as the grid because changes happen in place here
                let neighborhood = Neighborhood::new(next, idx, n as i32, IVec3::new(x, y, z));

                if let Some(res) = check_rules(
                    p,
                    &neighborhood,
                    splitmix32(idx as u32 + current_tick as u32),
                ) {
                    apply_action(
                        res,
                        idx,
                        p,
                        x,
                        y,
                        z,
                        n as i32,
                        next,
                        scheduler,
                        &mut stats,
                        &mut dirty_min,
                        &mut dirty_max,
                        current_tick,
                    );
                }
            }
        }

        if dirty_min.x > dirty_max.x {
            return (self.clone(), stats);
        }

        dirty_min = dirty_min.max(IVec3::ZERO);
        dirty_max = dirty_max.min(IVec3::splat(n as i32 - 1));

        let out_svo = self.update_from_dense_grid(n, &workspace.next, dirty_min, dirty_max);
        (out_svo, stats)
    }
}

// --- Helper Functions to Simplify Main Loop ---

#[allow(clippy::too_many_arguments)]
fn apply_action(
    res: RuleResult,
    idx: usize,
    p: u16,
    x: i32,
    y: i32,
    z: i32,
    n: i32,
    next: &mut [u16], // Mutable access
    scheduler: &mut CircularScheduler,
    stats: &mut StepStats,
    d_min: &mut IVec3,
    d_max: &mut IVec3,
    current_tick: u64,
) {
    let stride_y = n as usize;
    let stride_z = (n * n) as usize;
    let coord = IVec3::new(x, y, z);

    let mut mark_dirty = |c: IVec3| {
        *d_min = d_min.min(c);
        *d_max = d_max.max(c);
    };

    let get_idx = |nx, ny, nz| {
        if nx >= 0 && nx < n && ny >= 0 && ny < n && nz >= 0 && nz < n {
            Some((nx as usize) + (ny as usize * stride_y) + (nz as usize * stride_z))
        } else {
            None
        }
    };

    match res.action {
        RuleAction::Set(new_val) => {
            if next[idx] != new_val {
                next[idx] = new_val;
                stats.changed_cells += 1;
                mark_dirty(coord);
                if res.delay > 0 {
                    scheduler.schedule(idx, res.delay);
                }
                wake_neighborhood(scheduler, n as u32, x, y, z);
            }
        }
        RuleAction::Move(offset) => {
            let n_coord = coord + offset;
            if let Some(target_idx) = get_idx(n_coord.x, n_coord.y, n_coord.z) {
                let t_val = next[target_idx];
                let t_ty = ca16::ty_raw(t_val);
                if t_ty == ca16::Air::ID || t_ty == ca16::Water::ID {
                    next[target_idx] = p;
                    next[idx] = t_val;
                    stats.changed_cells += 1;
                    mark_dirty(coord);
                    mark_dirty(n_coord);
                    if res.delay > 0 {
                        scheduler.schedule(target_idx, res.delay);
                    }
                    wake_neighborhood(scheduler, n as u32, x, y, z);
                    wake_neighborhood(scheduler, n as u32, n_coord.x, n_coord.y, n_coord.z);
                } else if res.delay > 0 {
                    scheduler.schedule(idx, res.delay.max(2));
                }
            }
        }
        RuleAction::Transfer(offset) => {
            if !apply_fluid_physics(
                idx,
                p,
                coord,
                offset,
                next,
                scheduler,
                stats,
                n,
                d_min,
                d_max,
                current_tick,
            ) && res.delay > 0
            {
                scheduler.schedule(idx, res.delay);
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

            // FIX: Create a temporary view scope just for reading
            {
                // Re-borrow `next` immutably for this block.
                // This is safe because we don't write to `next` inside this block.
                let neigh = Neighborhood::new(next, idx, n, coord);

                for dir in [IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z] {
                    let n_val = neigh.get(dir.x as isize, 0, dir.z as isize);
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
            } // `neigh` dropped here. Write access to `next` is restored.

            let mut did_flow = false;
            if ac > 0 {
                let r = splitmix32(idx as u32 + stats.changed_cells);
                did_flow = apply_fluid_physics(
                    idx,
                    p,
                    coord,
                    air_dirs[(r as usize) % ac],
                    next,
                    scheduler,
                    stats,
                    n,
                    d_min,
                    d_max,
                    current_tick,
                );
            } else if fc > 0 {
                let r = splitmix32(idx as u32 + stats.changed_cells);
                did_flow = apply_fluid_physics(
                    idx,
                    p,
                    coord,
                    fluid_dirs[(r as usize) % fc],
                    next,
                    scheduler,
                    stats,
                    n,
                    d_min,
                    d_max,
                    current_tick,
                );
            }

            if !did_flow && (ac > 0 || fc > 0) && res.delay > 0 {
                scheduler.schedule(idx, res.delay);
            }
        }
        RuleAction::Interact(offset, new_val) => {
            let n_coord = coord + offset;
            if let Some(t_idx) = get_idx(n_coord.x, n_coord.y, n_coord.z) {
                if next[t_idx] != new_val {
                    next[t_idx] = new_val;
                    stats.changed_cells += 1;
                    mark_dirty(n_coord);
                    wake_neighborhood(scheduler, n as u32, n_coord.x, n_coord.y, n_coord.z);
                    scheduler.schedule(idx, 1);
                }
            }
        }
    }
}

// Fluid logic extracted from main loop
#[allow(clippy::too_many_arguments)]
fn apply_fluid_physics(
    src_idx: usize,
    _src_val: u16,
    src_pos: IVec3,
    offset: IVec3,
    next: &mut [u16],
    scheduler: &mut CircularScheduler,
    stats: &mut StepStats,
    n: i32,
    d_min: &mut IVec3,
    d_max: &mut IVec3,
    current_tick: u64,
) -> bool {
    let flip = (current_tick & 1) != 0;

    // Only flip pure lateral offsets (y==0) and only for cardinal X/Z moves.
    // (+X <-> -X) and (+Z <-> -Z) alternate each tick, removing persistent right drift.
    let offset = if offset.y == 0 {
        if offset == IVec3::X {
            if flip {
                IVec3::NEG_X
            } else {
                IVec3::X
            }
        } else if offset == IVec3::NEG_X {
            if flip {
                IVec3::X
            } else {
                IVec3::NEG_X
            }
        } else if offset == IVec3::Z {
            if flip {
                IVec3::NEG_Z
            } else {
                IVec3::Z
            }
        } else if offset == IVec3::NEG_Z {
            if flip {
                IVec3::Z
            } else {
                IVec3::NEG_Z
            }
        } else {
            offset
        }
    } else {
        offset
    };

    // Always use latest value (prevents stale-src artifacts)
    let src_val = next[src_idx];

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

    let stride_y = n as usize;
    let stride_z = (n * n) as usize;
    let t_idx = (t_pos.x as usize) + (t_pos.y as usize * stride_y) + (t_pos.z as usize * stride_z);

    let t_val = next[t_idx];
    let t_ty = ca16::ty_raw(t_val);

    let mut move_amt = 0;

    if t_ty == ca16::Air::ID {
        // Determine if this cell is pressurized (water directly above it).
        // Only pressurized water gets "fast" sideways flow; surface water spreads normally.
        let mut has_water_above = false;
        if src_pos.y + 1 < n {
            let a_pos = src_pos + IVec3::new(0, 1, 0);
            let a_idx =
                (a_pos.x as usize) + (a_pos.y as usize * stride_y) + (a_pos.z as usize * stride_z);
            let a_val = next[a_idx];
            has_water_above = ca16::ty_raw(a_val) == src_ty && ca16::subtype(a_val) == src_st;
        }

        if offset.y < 0 {
            // Falling: always dump everything down
            move_amt = q;
        } else if offset.y == 0 {
            // Sideways into air:
            // - pressurized column: fast lateral flow
            // - surface water: normal spread (prevents directional drift/pile-up)
            move_amt = if has_water_above { q } else { (q + 1) / 2 };
        } else {
            // (rare) upward moves remain damped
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
    next[t_idx] = ca16::pack_raw(src_ty, src_st, (target_base_q + move_amt) as u16);

    if q > 0 {
        next[src_idx] = ca16::pack_raw(src_ty, src_st, q as u16);
        scheduler.schedule(src_idx, 1);
    } else {
        next[src_idx] = 0; // Air
    }

    stats.moved_water_units += move_amt as u32;
    *d_min = d_min.min(src_pos.min(t_pos));
    *d_max = d_max.max(src_pos.max(t_pos));

    wake_neighborhood(scheduler, n as u32, src_pos.x, src_pos.y, src_pos.z);
    wake_neighborhood(scheduler, n as u32, t_pos.x, t_pos.y, t_pos.z);

    scheduler.schedule(t_idx, 1);

    // Immediate wake above after falling (compression)
    if offset.y < 0 {
        let a_pos = src_pos + IVec3::new(0, 1, 0);
        if a_pos.x >= 0 && a_pos.x < n && a_pos.y >= 0 && a_pos.y < n && a_pos.z >= 0 && a_pos.z < n
        {
            let a_idx =
                (a_pos.x as usize) + (a_pos.y as usize * stride_y) + (a_pos.z as usize * stride_z);
            scheduler.schedule(a_idx, 0);
        }
    }

    true
}

#[inline(always)]
fn wake_neighborhood(scheduler: &mut CircularScheduler, n: u32, x: i32, y: i32, z: i32) {
    let ni = n as i32;
    let stride_y = n as usize;
    let stride_z = (n * n) as usize;
    let min = IVec3::new(x, y, z) - IVec3::ONE;
    let max = IVec3::new(x, y, z) + IVec3::ONE;

    let sx = min.x.max(0);
    let ex = max.x.min(ni - 1);
    let sy = min.y.max(0);
    let ey = max.y.min(ni - 1);
    let sz = min.z.max(0);
    let ez = max.z.min(ni - 1);

    for cz in sz..=ez {
        let z_idx = (cz as usize) * stride_z;
        for cy in sy..=ey {
            let row = z_idx + (cy as usize) * stride_y;
            for cx in sx..=ex {
                scheduler.wake_neighbor(row + (cx as usize));
            }
        }
    }
}

const SCHEDULER_WHEEL_SIZE: usize = 128;
const SCHEDULER_WHEEL_MASK: usize = SCHEDULER_WHEEL_SIZE - 1;

#[derive(Clone)]
pub struct CircularScheduler {
    buckets: Vec<Vec<usize>>,
    lookup: Vec<u64>,
    pub current_tick: u64,
}

impl Default for CircularScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl CircularScheduler {
    pub fn new() -> Self {
        let mut buckets = Vec::with_capacity(SCHEDULER_WHEEL_SIZE);
        for _ in 0..SCHEDULER_WHEEL_SIZE {
            buckets.push(Vec::with_capacity(64));
        }
        Self {
            buckets,
            lookup: Vec::new(),
            current_tick: 0,
        }
    }

    pub fn ensure_capacity(&mut self, n_cells: usize) {
        if self.lookup.len() < n_cells {
            self.lookup.resize(n_cells, 0);
        }
    }

    pub fn reset(&mut self) {
        self.lookup.fill(0);
        for b in &mut self.buckets {
            b.clear();
        }
        self.current_tick = 0;
    }

    #[inline(always)]
    pub fn schedule(&mut self, idx: usize, delay: u32) {
        let target_tick = self.current_tick + (delay as u64).max(1);

        let existing = self.lookup[idx];
        if existing != 0 && existing <= target_tick {
            return;
        }

        self.lookup[idx] = target_tick;
        let bucket_idx = (target_tick as usize) & SCHEDULER_WHEEL_MASK;
        self.buckets[bucket_idx].push(idx);
    }

    #[inline(always)]
    pub fn wake_neighbor(&mut self, idx: usize) {
        self.schedule(idx, 1);
    }

    pub fn collect_batch(&mut self, out_buffer: &mut Vec<usize>) -> bool {
        self.current_tick += 1;

        let bucket_idx = (self.current_tick as usize) & SCHEDULER_WHEEL_MASK;
        let bucket = &mut self.buckets[bucket_idx];

        if bucket.is_empty() {
            return false;
        }

        out_buffer.extend_from_slice(bucket);
        bucket.clear();

        true
    }

    #[inline(always)]
    pub fn is_valid_event(&self, idx: usize, tick: u64) -> bool {
        self.lookup[idx] == tick
    }

    #[inline(always)]
    pub fn clear_lookup(&mut self, idx: usize) {
        self.lookup[idx] = 0;
    }
}

#[derive(Clone)]
pub struct SimulationWorkspace {
    pub scheduler: CircularScheduler,
    pub current: Vec<u16>,
    pub next: Vec<u16>,
    pub processing_queue: Vec<usize>,
}

impl SimulationWorkspace {
    pub fn new() -> Self {
        Self {
            scheduler: CircularScheduler::new(),
            current: Vec::new(),
            next: Vec::new(),
            processing_queue: Vec::with_capacity(4096),
        }
    }

    pub fn ensure_size(&mut self, n: usize) {
        let len = n * n * n;

        if self.current.len() != len {
            self.current.resize(len, 0);
            self.next.resize(len, 0);
            self.scheduler.ensure_capacity(len);
            self.scheduler.reset();
        } else {
            self.scheduler.ensure_capacity(len);
        }

        self.processing_queue.clear();
    }
}
