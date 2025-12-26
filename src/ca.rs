use std::vec::Vec;
use crate::svo::{Node, Svo};

/* ==================== CA payload (u16) ==================== */

pub mod ca16 {
    // Layout: [ type:3 | subtype:4 | quantity:9 ]
    pub const TYPE_BITS: u16 = 3;
    pub const SUBTYPE_BITS: u16 = 4;
    pub const QTY_BITS: u16 = 16 - TYPE_BITS - SUBTYPE_BITS; // 9

    pub const QTY_MAX: u16 = (1u16 << QTY_BITS) - 1; // 511

    const QTY_MASK: u16 = (1u16 << QTY_BITS) - 1; // 0x01FF
    const SUBTYPE_MASK: u16 = (1u16 << SUBTYPE_BITS) - 1; // 0x000F
    const TYPE_MASK: u16 = (1u16 << TYPE_BITS) - 1; // 0x0007

    const SUBTYPE_SHIFT: u16 = QTY_BITS; // 9
    const TYPE_SHIFT: u16 = QTY_BITS + SUBTYPE_BITS; // 13

    #[repr(u16)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum CellType {
        Air = 0,
        Stone = 1,
        Dirt = 2,
        Grass = 3,
        Water = 4,
    }

    #[inline]
    pub fn pack(ty: CellType, subtype: u16, qty: u16) -> u16 {
        let t = (ty as u16) & TYPE_MASK;
        let st = subtype & SUBTYPE_MASK;
        let q = qty.min(QTY_MAX) & QTY_MASK;
        (t << TYPE_SHIFT) | (st << SUBTYPE_SHIFT) | q
    }

    #[inline]
    pub fn ty_raw(v: u16) -> u16 {
        (v >> TYPE_SHIFT) & TYPE_MASK
    }

    #[inline]
    pub fn ty(v: u16) -> CellType {
        match ty_raw(v) {
            1 => CellType::Stone,
            2 => CellType::Dirt,
            3 => CellType::Grass,
            4 => CellType::Water,
            _ => CellType::Air,
        }
    }

    #[inline]
    pub fn subtype(v: u16) -> u16 {
        (v >> SUBTYPE_SHIFT) & SUBTYPE_MASK
    }

    #[inline]
    pub fn qty(v: u16) -> u16 {
        v & QTY_MASK
    }

    #[inline]
    pub fn with_ty(v: u16, ty: CellType) -> u16 {
        let cleared = v & !(TYPE_MASK << TYPE_SHIFT);
        cleared | (((ty as u16) & TYPE_MASK) << TYPE_SHIFT)
    }

    #[inline]
    pub fn with_subtype(v: u16, subtype: u16) -> u16 {
        let cleared = v & !(SUBTYPE_MASK << SUBTYPE_SHIFT);
        cleared | ((subtype & SUBTYPE_MASK) << SUBTYPE_SHIFT)
    }

    #[inline]
    pub fn with_qty(v: u16, qty: u16) -> u16 {
        (v & !QTY_MASK) | (qty.min(QTY_MAX) & QTY_MASK)
    }

    #[inline]
    pub fn is_air(v: u16) -> bool {
        ty_raw(v) == 0
    }
}

/* ==================== CA step types ==================== */

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IVec3 {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}
impl IVec3 {
    #[inline]
    pub fn new(x: i32, y: i32, z: i32) -> Self {
        Self { x, y, z }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ScoreInput {
    pub same_plane_plus_sum: u32,
    pub above_qty: u16,
    pub below_qty: u16,
    pub pos_hash: u32,

    // enables grass<->dirt interaction without changing types
    pub grass_n4: u8,
}

/// Context passed to the transport rule.
/// Gives mutable access to the grid so the cell can move itself or neighbors.
pub struct TransportContext<'a> {
    pub grid: &'a mut [u16],
    pub n: u32,
    pub idx: usize,
    pub pos: IVec3,
}

/// Rule returns the next payload for THIS voxel (next_payload)
/// OR handles movement of the voxel (transport).
pub trait Rule {
    /// Calculate local state change (e.g. compression, growth).
    /// Returns the new payload value for `self`.
    fn next_payload(&self, pos: IVec3, self_payload: u16, s: ScoreInput) -> u16;

    /// Attempt to move this voxel (gravity, flow).
    /// This method can modify the grid directly (e.g. swap self with neighbor).
    /// Returns the quantity/count of units moved (for stats).
    fn transport(&self, _ctx: TransportContext) -> u32 {
        0
    }
}

pub struct Ruleset {
    pub air: Box<dyn Rule + Send + Sync>,
    pub stone: Box<dyn Rule + Send + Sync>,
    pub dirt: Box<dyn Rule + Send + Sync>,
    pub grass: Box<dyn Rule + Send + Sync>,
    pub water: Box<dyn Rule + Send + Sync>,
}

impl Ruleset {
    #[inline]
    fn rule_for(&self, ty: ca16::CellType) -> &dyn Rule {
        match ty {
            ca16::CellType::Stone => self.stone.as_ref(),
            ca16::CellType::Dirt => self.dirt.as_ref(),
            ca16::CellType::Grass => self.grass.as_ref(),
            ca16::CellType::Water => self.water.as_ref(),
            ca16::CellType::Air => self.air.as_ref(),
        }
    }
}

/* ==================== Step stats (to verify change) ==================== */

#[derive(Clone, Copy, Debug, Default)]
pub struct StepStats {
    pub changed_cells: u32,
    pub moved_solids: u32,
    pub moved_water_units: u32,
    pub checksum_before: u32,
    pub checksum_after: u32,
}

/* ==================== Step (leaves -> dense -> transport -> rebuild) ==================== */

impl Svo {
    pub fn step_terrain(&self, rules: &Ruleset) -> Svo {
        self.step_terrain_with_stats(rules).0
    }

    pub fn step_terrain_with_stats(&self, rules: &Ruleset) -> (Svo, StepStats) {
        let n = self.padded_size;
        if n == 0 {
            let empty = Svo {
                nodes: Vec::new(),
                children: Vec::new(),
                root: None,
                padded_size: self.padded_size,
                requested_size: self.requested_size,
            };
            return (empty, StepStats::default());
        }

        // 1) Dense current grid reconstruction
        let mut cur = vec![0u16; (n as usize) * (n as usize) * (n as usize)];
        if let Some(root) = self.root {
            self.walk_leaves(root, 0, 0, 0, n, &mut |x0, y0, z0, sz, v| {
                if ca16::is_air(v) {
                    return;
                }
                for dz in 0..sz {
                    for dy in 0..sz {
                        for dx in 0..sz {
                            cur[lin_idx(x0 + dx, y0 + dy, z0 + dz, n)] = v;
                        }
                    }
                }
            });
        }

        let checksum_before = checksum_u32(&cur);
        let mut changes = cur.clone(); // working buffer
        let ni = n as i32;

        // 2) Local rules pass (state updates)
        for z in 0..ni {
            for y in 0..ni {
                for x in 0..ni {
                    let idx = lin_idx(x as u32, y as u32, z as u32, n);
                    let p = cur[idx];
                    if ca16::is_air(p) {
                        continue;
                    }

                    let ty = ca16::ty(p);

                    // Neighbor data gathering
                    let p_xp = payload_at_dense(&cur, x + 1, y, z, n);
                    let p_xm = payload_at_dense(&cur, x - 1, y, z, n);
                    let p_zp = payload_at_dense(&cur, x, y, z + 1, n);
                    let p_zm = payload_at_dense(&cur, x, y, z - 1, n);

                    let mut grass_n4: u8 = 0;
                    for np in [p_xp, p_xm, p_zp, p_zm] {
                        match ca16::ty(np) {
                            ca16::CellType::Grass => grass_n4 += 1,
                            _ => {}
                        }
                    }

                    let s = ScoreInput {
                        same_plane_plus_sum: ca16::qty(p_xp) as u32
                            + ca16::qty(p_xm) as u32
                            + ca16::qty(p_zp) as u32
                            + ca16::qty(p_zm) as u32,
                            above_qty: qty_at_dense(&cur, x, y + 1, z, n),
                            below_qty: qty_at_dense(&cur, x, y - 1, z, n),
                        pos_hash: splitmix32(idx as u32),
                        grass_n4,
                    };

                    let candidate = rules.rule_for(ty).next_payload(IVec3::new(x, y, z), p, s);
                    let out = ca16::with_ty(candidate, ty); // ensure type didn't change

                    if out != p {
                        changes[idx] = out;
                    }
                }
            }
        }

        // 3) SOLID gravity transport
        // Iterated bottom-up so falling blocks don't teleport to bottom in one tick
        let mut moved_solids: u32 = 0;
        for y in 0..ni {
            for z in 0..ni {
                for x in 0..ni {
                    let idx = lin_idx(x as u32, y as u32, z as u32, n);
                    let p = changes[idx];
                    if ca16::is_air(p) {
                        continue;
                    }

                    let ty = ca16::ty(p);
                    // Only process solids in this phase
                    if ty == ca16::CellType::Water {
                        continue;
                    }

                    let ctx = TransportContext {
                        grid: &mut changes,
                        n,
                        idx,
                        pos: IVec3::new(x, y, z),
                    };

                    moved_solids += rules.rule_for(ty).transport(ctx);
                }
            }
        }

        // 4) WATER transport
        // Iterated bottom-up
        let mut moved_water_units: u32 = 0;
        for y in 0..ni {
            for z in 0..ni {
                for x in 0..ni {
                    let idx = lin_idx(x as u32, y as u32, z as u32, n);
                    let p = changes[idx];
                    if ca16::is_air(p) {
                        continue;
                    }

                    let ty = ca16::ty(p);
                    // Only process water in this phase
                    if ty != ca16::CellType::Water {
                        continue;
                    }

                    let ctx = TransportContext {
                        grid: &mut changes,
                        n,
                        idx,
                        pos: IVec3::new(x, y, z),
                    };

                    moved_water_units += rules.rule_for(ty).transport(ctx);
                }
            }
        }

        let checksum_after = checksum_u32(&changes);

        // 6) Stats: changed cells (compare original cur vs final changes)
        let mut changed_cells: u32 = 0;
        for i in 0..cur.len() {
            if cur[i] != changes[i] {
                changed_cells += 1;
            }
        }

        let stats = StepStats {
            changed_cells,
            moved_solids,
            moved_water_units,
            checksum_before,
            checksum_after,
        };

        // 7) Rebuild compact SVO
        let out_svo = Svo::from_dense_grid(n, self.requested_size, &changes);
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
        match n.tag {
            1 => f(x0, y0, z0, size, n.value),
            2 => {
                let h = size / 2;
                let mut rank = 0u32;
                for oct in 0u8..8 {
                    if (n.child_mask & (1 << oct)) == 0 {
                        continue;
                    }
                    let child_ptr_index = n.first_child + rank;
                    rank += 1;
                    let child_node_idx = self.children[child_ptr_index as usize];

                    let nx0 = x0 + if (oct & 1) != 0 { h } else { 0 };
                    let ny0 = y0 + if (oct & 2) != 0 { h } else { 0 };
                    let nz0 = z0 + if (oct & 4) != 0 { h } else { 0 };

                    self.walk_leaves(child_node_idx, nx0, ny0, nz0, h, f);
                }
            }
            _ => {}
        }
    }

    /// Build compact SVO from dense grid.
    pub fn from_dense_grid(padded_size: u32, requested_size: u32, grid: &[u16]) -> Svo {
        let mut svo = Svo {
            nodes: Vec::new(),
            children: Vec::new(),
            root: None,
            padded_size,
            requested_size,
        };
        if padded_size == 0 {
            return svo;
        }

        let root = build_node_dense(&mut svo, grid, 0, 0, 0, padded_size);
        svo.root = root;
        svo
    }
}

/* ==================== Dense rebuild ==================== */

fn build_node_dense(
    svo: &mut Svo,
    grid: &[u16],
    x0: u32,
    y0: u32,
    z0: u32,
    size: u32,
) -> Option<u32> {
    if size == 1 {
        let v = grid[lin_idx(x0, y0, z0, svo.padded_size)];
        if ca16::is_air(v) {
            return None;
        }
        let idx = svo.nodes.len() as u32;
        svo.nodes.push(Node {
            first_child: 0,
            tag: 1,
            child_mask: 0,
            value: v,
        });
        return Some(idx);
    }

    if let Some(v0) = region_uniform_value(grid, x0, y0, z0, size, svo.padded_size) {
        let idx = svo.nodes.len() as u32;
        svo.nodes.push(Node {
            first_child: 0,
            tag: 1,
            child_mask: 0,
            value: v0,
        });
        return Some(idx);
    }

    let h = size / 2;
    let mut child_mask: u8 = 0;
    let mut child_indices: Vec<u32> = Vec::with_capacity(8);

    for oct in 0u8..8 {
        let nx0 = x0 + if (oct & 1) != 0 { h } else { 0 };
        let ny0 = y0 + if (oct & 2) != 0 { h } else { 0 };
        let nz0 = z0 + if (oct & 4) != 0 { h } else { 0 };

        if let Some(ci) = build_node_dense(svo, grid, nx0, ny0, nz0, h) {
            child_mask |= 1 << oct;
            child_indices.push(ci);
        }
    }

    if child_mask == 0 {
        return None;
    }

    let first_child = svo.children.len() as u32;
    svo.children.extend(child_indices.iter().copied());

    let idx = svo.nodes.len() as u32;
    svo.nodes.push(Node {
        first_child,
        tag: 2,
        child_mask,
        value: 0,
    });

    Some(idx)
}

fn region_uniform_value(
    grid: &[u16],
    x0: u32,
    y0: u32,
    z0: u32,
    size: u32,
    n: u32,
) -> Option<u16> {
    let v0 = grid[lin_idx(x0, y0, z0, n)];
    if ca16::is_air(v0) {
        // All-air region => no node
        for dz in 0..size {
            for dy in 0..size {
                for dx in 0..size {
                    let v = grid[lin_idx(x0 + dx, y0 + dy, z0 + dz, n)];
                    if !ca16::is_air(v) {
                        return None; // mixed
                    }
                }
            }
        }
        return None;
    }

    for dz in 0..size {
        for dy in 0..size {
            for dx in 0..size {
                let v = grid[lin_idx(x0 + dx, y0 + dy, z0 + dz, n)];
                if v != v0 {
                    return None;
                }
            }
        }
    }
    Some(v0)
}

/* ==================== Helpers ==================== */

#[inline]
fn lin_idx(x: u32, y: u32, z: u32, n: u32) -> usize {
    (x + n * (y + n * z)) as usize
}

#[inline]
fn payload_at_dense(cur: &[u16], x: i32, y: i32, z: i32, n: u32) -> u16 {
    if x < 0 || y < 0 || z < 0 {
        return 0;
    }
    let (xu, yu, zu) = (x as u32, y as u32, z as u32);
    if xu >= n || yu >= n || zu >= n {
        return 0;
    }
    cur[lin_idx(xu, yu, zu, n)]
}

#[inline]
fn qty_at_dense(cur: &[u16], x: i32, y: i32, z: i32, n: u32) -> u16 {
    ca16::qty(payload_at_dense(cur, x, y, z, n))
}

#[inline]
fn splitmix32(mut x: u32) -> u32 {
    x = x.wrapping_add(0x9E3779B9);
    let mut z = x;
    z = (z ^ (z >> 16)).wrapping_mul(0x85EBCA6B);
    z = (z ^ (z >> 13)).wrapping_mul(0xC2B2AE35);
    z ^ (z >> 16)
}

#[inline]
fn checksum_u32(grid: &[u16]) -> u32 {
    // quick rolling hash: good enough to detect changes
    let mut h: u32 = 2166136261;
    for &v in grid {
        h ^= v as u32;
        h = h.wrapping_mul(16777619);
    }
    h
}

/* ==================== Rules ==================== */

// Common logic for solid block gravity (Stone, Dirt, Grass)
fn common_solid_transport(ctx: TransportContext) -> u32 {
    let p = ctx.grid[ctx.idx];
    
    // 1. Try falling straight down
    if ctx.pos.y > 0 {
        let bidx = lin_idx(ctx.pos.x as u32, (ctx.pos.y - 1) as u32, ctx.pos.z as u32, ctx.n);
        if ca16::is_air(ctx.grid[bidx]) {
            ctx.grid[bidx] = p;
            ctx.grid[ctx.idx] = ca16::pack(ca16::CellType::Air, 0, 0); // Explicitly clear to Air
            return 1;
        }
    } else {
        return 0; // Hit bottom of world
    }

    // 2. Try sliding diagonally
    let hash = splitmix32(ctx.idx as u32);
    let rot = (hash & 3) as usize;
    let dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    let ni = ctx.n as i32;

    for k in 0..4 {
        let (dx, dz) = dirs[(k + rot) & 3];
        let nx = ctx.pos.x + dx;
        let nz = ctx.pos.z + dz;
        if nx < 0 || nx >= ni || nz < 0 || nz >= ni {
            continue;
        }

        let didx = lin_idx(nx as u32, (ctx.pos.y - 1) as u32, nz as u32, ctx.n);
        if ca16::is_air(ctx.grid[didx]) {
            ctx.grid[didx] = p;
            ctx.grid[ctx.idx] = ca16::pack(ca16::CellType::Air, 0, 0); // Explicitly clear to Air
            return 1;
        }
    }
    0
}/// Identity: returns the original block unchanged.
pub struct AirRule;
impl Rule for AirRule {
    #[inline]
    fn next_payload(&self, _pos: IVec3, self_payload: u16, _s: ScoreInput) -> u16 {
        self_payload
    }
}

/// Stone
pub struct StoneRule;
impl Rule for StoneRule {
    fn next_payload(&self, _pos: IVec3, self_payload: u16, s: ScoreInput) -> u16 {
        let mut q = ca16::qty(self_payload) as i32;
        if s.below_qty == 0 {
            q -= 12;
        } else if s.same_plane_plus_sum >= 4 * 300 {
            q += 6;
        } else {
            q += 1;
        }
        q = q.clamp(0, ca16::QTY_MAX as i32);
        ca16::with_qty(self_payload, q as u16)
    }

    fn transport(&self, ctx: TransportContext) -> u32 {
        common_solid_transport(ctx)
    }
}

/// Dirt
pub struct DirtRule;
impl Rule for DirtRule {
    fn next_payload(&self, _pos: IVec3, self_payload: u16, s: ScoreInput) -> u16 {
        let mut q = ca16::qty(self_payload) as i32;
        let mut st = ca16::subtype(self_payload);

        if s.below_qty == 0 {
            q -= 8;
        } else if s.same_plane_plus_sum >= 4 * 200 {
            q += 6;
        } else {
            q += 2;
        }

        if s.grass_n4 >= 1 && s.above_qty == 0 {
            st |= 1;
        } else if s.grass_n4 == 0 {
            st &= !1;
        }

        q = q.clamp(0, ca16::QTY_MAX as i32);
        let out = ca16::with_qty(self_payload, q as u16);
        ca16::with_subtype(out, st)
    }

    fn transport(&self, ctx: TransportContext) -> u32 {
        common_solid_transport(ctx)
    }
}

/// Grass
pub struct GrassRule;
impl Rule for GrassRule {
    fn next_payload(&self, _pos: IVec3, self_payload: u16, s: ScoreInput) -> u16 {
        let mut q = ca16::qty(self_payload) as i32;

        if s.below_qty == 0 {
            q -= 14;
        } else {
            if s.above_qty == 0 && s.grass_n4 >= 1 {
                q += 10;
            }
            if s.grass_n4 == 0 && (s.pos_hash & 3) == 0 {
                q -= 6;
            }
        }

        q = q.clamp(0, ca16::QTY_MAX as i32);
        ca16::with_qty(self_payload, q as u16)
    }

    fn transport(&self, ctx: TransportContext) -> u32 {
        common_solid_transport(ctx)
    }
}

pub struct WaterRule;
impl Rule for WaterRule {
    #[inline]
    fn next_payload(&self, _pos: IVec3, self_payload: u16, _s: ScoreInput) -> u16 {
        self_payload
    }

    fn transport(&self, ctx: TransportContext) -> u32 {
        let mut moved_units = 0;
        let p = ctx.grid[ctx.idx];
        let mut q = ca16::qty(p) as i32;
        let subtype = ca16::subtype(p);

        if q <= 0 { return 0; }

        // ==========================================================
        // PHASE 1: Vertical Gravity (Unchanged - Fall First)
        // ==========================================================
        if ctx.pos.y > 0 {
            let bidx = lin_idx(ctx.pos.x as u32, (ctx.pos.y - 1) as u32, ctx.pos.z as u32, ctx.n);
            let target_p = ctx.grid[bidx];
            let target_ty = ca16::ty(target_p);

            let can_merge = target_ty == ca16::CellType::Air || target_ty == ca16::CellType::Water;

            if can_merge {
                let bq = if target_ty == ca16::CellType::Air { 0 } else { ca16::qty(target_p) as i32 };
                let cap = ca16::QTY_MAX as i32 - bq;

                if cap > 0 {
                    let moved = q.min(cap);
                    if moved > 0 {
                        // 1. Update Self
                        q -= moved;
                        if q > 0 {
                            ctx.grid[ctx.idx] = ca16::pack(ca16::CellType::Water, subtype, q as u16);
                        } else {
                            ctx.grid[ctx.idx] = ca16::pack(ca16::CellType::Air, 0, 0);
                        }

                        // 2. Update Target
                        let target_st = if target_ty == ca16::CellType::Air { subtype } else { ca16::subtype(target_p) };
                        ctx.grid[bidx] = ca16::pack(ca16::CellType::Water, target_st, (bq + moved) as u16);

                        // If we fell, we don't spread sideways this tick
                        return moved as u32; 
                    }
                }
            }
        }

        // ==========================================================
        // PHASE 2: Global Lateral Spread
        // ==========================================================
        if q <= 0 { return moved_units; }

        let dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)];
        let ni = ctx.n as i32;

        // 1. Survey: Calculate total mass and identify valid receivers.
        // We use a fixed array instead of heapless/alloc for performance.
        // storage: [ (index, current_qty, is_air) ]
        let mut receivers = [(0usize, 0i32, false); 4];
        let mut receiver_count = 0;
        
        let mut total_mass = q;
        let mut participant_count = 1; // Start with self

        for &(dx, dz) in &dirs {
            let nx = ctx.pos.x + dx;
            let nz = ctx.pos.z + dz;
            
            if nx < 0 || nx >= ni || nz < 0 || nz >= ni { continue; }

            let nidx = lin_idx(nx as u32, ctx.pos.y as u32, nz as u32, ctx.n);
            let np = ctx.grid[nidx];
            let n_ty = ca16::ty(np);

            if n_ty == ca16::CellType::Air {
                receivers[receiver_count] = (nidx, 0, true);
                receiver_count += 1;
                participant_count += 1;
            } else if n_ty == ca16::CellType::Water {
                let nq = ca16::qty(np) as i32;
                // We only include neighbors in the average if they are NOT full.
                if nq < ca16::QTY_MAX as i32 {
                    receivers[receiver_count] = (nidx, nq, false);
                    receiver_count += 1;
                    total_mass += nq;
                    participant_count += 1;
                }
            }
        }

        if receiver_count == 0 { return moved_units; }

        // 2. Calculate ideal average level
        let average = total_mass / participant_count;

        // If we are already below the average, we can't push water to equalize "up".
        // (Gravity drives this; we don't pull water from neighbors).
        if q <= average { return moved_units; }

        // 3. Distribute
        // We rotate the start index based on position hash to prevent directional bias
        // over multiple ticks (e.g., always filling North first).
        let hash = splitmix32(ctx.idx as u32);
        let start_offset = (hash as usize) % receiver_count;

        for i in 0..receiver_count {
            if q <= 0 { break; }
            
            let (nidx, nq, is_air) = receivers[(start_offset + i) % receiver_count];

            // If neighbor is already above average, skip
            if nq >= average { continue; }

            // Target: Bring neighbor up to average
            let wanted = average - nq;
            let cap = ca16::QTY_MAX as i32 - nq;
            
            // Move logic:
            // 1. Must not exceed what we have (q)
            // 2. Must not exceed neighbor capacity (cap)
            // 3. Try to satisfy 'wanted'
            let move_amt = wanted.min(cap).min(q);

            if move_amt > 0 {
                q -= move_amt;
                moved_units += move_amt as u32;

                // Update Neighbor
                let target_st = if is_air { subtype } else { ca16::subtype(ctx.grid[nidx]) };
                ctx.grid[nidx] = ca16::pack(ca16::CellType::Water, target_st, (nq + move_amt) as u16);
            }
        }

        // 4. Update Self with remaining water
        if q > 0 {
            ctx.grid[ctx.idx] = ca16::pack(ca16::CellType::Water, subtype, q as u16);
        } else {
            ctx.grid[ctx.idx] = ca16::pack(ca16::CellType::Air, 0, 0);
        }

        moved_units
    }
}