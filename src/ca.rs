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
    pub self_qty: u16,
    pub self_subtype: u16,
    pub pos_hash: u32,

    // enables grass<->dirt interaction without changing types
    pub grass_n4: u8,
    pub dirt_n4: u8,
}

/// Rule returns the next payload for THIS voxel.
/// Returned type is ignored; we force the voxel to keep its original type (“behavior-only rules”).
pub trait Rule {
    fn next_payload(&self, pos: IVec3, self_payload: u16, s: ScoreInput) -> u16;
}

pub struct Ruleset {
    pub air: Box<dyn Rule + Send + Sync>,
    pub stone: Box<dyn Rule + Send + Sync>,
    pub dirt: Box<dyn Rule + Send + Sync>,
    pub grass: Box<dyn Rule + Send + Sync>,
    pub water: Box<dyn Rule + Send + Sync>, // local-only; movement handled below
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
    /// Dense CA step + SOLID gravity + REAL water transport.
    ///
    /// Semantics:
    /// - Only TYPE==Air means empty.
    /// - qty==0 is allowed for non-air (still stored).
    /// - AirRule is identity (returns self_payload unchanged).
    pub fn step_terrain(&self, rules: &Ruleset,
        step_local_rules: bool,
        step_solid_gravity: bool,
        step_water_transport: bool,) -> Svo {
        self.step_terrain_with_stats(rules, step_local_rules, step_solid_gravity, step_water_transport).0
    }

    /// Same as `step_terrain`, but returns stats so you can print and confirm changes.
    pub fn step_terrain_with_stats(
        &self,
        rules: &Ruleset,
        step_local_rules: bool,
        step_solid_gravity: bool,
        step_water_transport: bool,
    ) -> (Svo, StepStats) {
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

        // 1) Dense current grid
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

        // 2) Local rules pass (optional):
        //    - solids (stone/dirt/grass) -> solids0
        //    - water -> water_q0 (+ subtype just kept at origin; optional)
        let len = cur.len();
        let mut solids0 = vec![0u16; len]; // non-water, non-air
        let mut water_q0 = vec![0u16; len];
        let mut water_st0 = vec![0u16; len];

        let ni = n as i32;

        if step_local_rules {
            for z in 0..ni {
                for y in 0..ni {
                    for x in 0..ni {
                        let idx = lin_idx(x as u32, y as u32, z as u32, n);
                        let p = cur[idx];
                        if ca16::is_air(p) {
                            continue;
                        }

                        let ty = ca16::ty(p);

                        if ty == ca16::CellType::Water {
                            water_q0[idx] = ca16::qty(p);
                            water_st0[idx] = ca16::subtype(p);
                            continue;
                        }

                        // neighbor payloads for grass/dirt counting
                        let p_xp = payload_at_dense(&cur, x + 1, y, z, n);
                        let p_xm = payload_at_dense(&cur, x - 1, y, z, n);
                        let p_zp = payload_at_dense(&cur, x, y, z + 1, n);
                        let p_zm = payload_at_dense(&cur, x, y, z - 1, n);

                        let mut grass_n4: u8 = 0;
                        let mut dirt_n4: u8 = 0;
                        for np in [p_xp, p_xm, p_zp, p_zm] {
                            match ca16::ty(np) {
                                ca16::CellType::Grass => grass_n4 += 1,
                                ca16::CellType::Dirt => dirt_n4 += 1,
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
                            self_qty: ca16::qty(p),
                            self_subtype: ca16::subtype(p),
                            pos_hash: splitmix32(idx as u32),
                            grass_n4,
                            dirt_n4,
                        };

                        let candidate =
                            rules.rule_for(ty).next_payload(IVec3::new(x, y, z), p, s);
                        let out = ca16::with_ty(candidate, ty);

                        if !ca16::is_air(out) {
                            solids0[idx] = out;
                        }
                    }
                }
            }
        } else {
            // Identity local pass: just split solids vs water without modifying payloads.
            for z in 0..ni {
                for y in 0..ni {
                    for x in 0..ni {
                        let idx = lin_idx(x as u32, y as u32, z as u32, n);
                        let p = cur[idx];
                        if ca16::is_air(p) {
                            continue;
                        }
                        let ty = ca16::ty(p);
                        if ty == ca16::CellType::Water {
                            water_q0[idx] = ca16::qty(p);
                            water_st0[idx] = ca16::subtype(p);
                        } else {
                            solids0[idx] = p;
                        }
                    }
                }
            }
        }

        // 3) SOLID gravity transport (optional)
        let mut moved_solids: u32 = 0;
        let solids1 = if step_solid_gravity {
            solids_gravity_step(n, &solids0, &mut moved_solids)
        } else {
            solids0
        };

        // 4) WATER transport (optional)
        let mut moved_water_units: u32 = 0;
        let water_q1 = if step_water_transport {
            let mut w = water_q0.clone();
            moved_water_units = water_transport_step_inplace(n, &solids1, &mut w);
            w
        } else {
            water_q0
        };

        // 5) Compose final dense grid: solids first, then water where empty.
        let mut next = solids1;
        for i in 0..len {
            if !ca16::is_air(next[i]) {
                continue; // solid blocks water
            }
            let q = water_q1[i];
            if q == 0 {
                continue;
            }
            let st = water_st0[i]; // simple: keep subtype if it originated here
            next[i] = ca16::pack(ca16::CellType::Water, st, q);
        }

        let checksum_after = checksum_u32(&next);

        // 6) Stats: changed cells
        let mut changed_cells: u32 = 0;
        for i in 0..len {
            if cur[i] != next[i] {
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
        let out_svo = Svo::from_dense_grid(n, self.requested_size, &next);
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
    /// - Air -> no nodes
    /// - merges uniform non-air regions into one leaf (compression)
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

/* ==================== SOLID gravity transport (1 cell/tick) ==================== */

fn solids_gravity_step(n: u32, solids0: &[u16], moved_solids: &mut u32) -> Vec<u16> {
    let len = solids0.len();
    let mut out = solids0.to_vec();

    let ni = n as i32;

    // Process bottom->top so moved blocks don't fall multiple steps in one tick.
    for y in 0..ni {
        for z in 0..ni {
            for x in 0..ni {
                let idx = lin_idx(x as u32, y as u32, z as u32, n);
                let p = out[idx];
                if ca16::is_air(p) {
                    continue;
                }

                let ty = ca16::ty(p);
                let movable = matches!(
                    ty,
                    ca16::CellType::Dirt | ca16::CellType::Grass | ca16::CellType::Stone
                );
                if !movable {
                    continue;
                }

                // try down
                if y > 0 {
                    let bidx = lin_idx(x as u32, (y - 1) as u32, z as u32, n);
                    if ca16::is_air(out[bidx]) {
                        out[bidx] = p;
                        out[idx] = 0;
                        *moved_solids += 1;
                        continue;
                    }
                } else {
                    continue;
                }

                // try down-diagonals (slide)
                let hash = splitmix32(idx as u32);
                let rot = (hash & 3) as usize;
                let dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)];

                for k in 0..4 {
                    let (dx, dz) = dirs[(k + rot) & 3];
                    let nx = x + dx;
                    let nz = z + dz;
                    if nx < 0 || nx >= ni || nz < 0 || nz >= ni {
                        continue;
                    }

                    let didx = lin_idx(nx as u32, (y - 1) as u32, nz as u32, n);
                    if ca16::is_air(out[didx]) {
                        out[didx] = p;
                        out[idx] = 0;
                        *moved_solids += 1;
                        break;
                    }
                }
            }
        }
    }

    out
}

/* ==================== WATER transport (mass-conserving, 1 cell fall/tick) ==================== */

fn water_transport_step_inplace(n: u32, solids: &[u16], water_q: &mut [u16]) -> u32 {
    let ni = n as i32;
    let mut moved_units: u32 = 0;

    // bottom->top => water moved into a cell can't also move further this tick
    for y in 0..ni {
        for z in 0..ni {
            for x in 0..ni {
                let idx = lin_idx(x as u32, y as u32, z as u32, n);
                let mut q = water_q[idx] as i32;
                if q <= 0 {
                    continue;
                }

                // Water cannot exist inside solids; if it does (due to previous state), purge it.
                if !ca16::is_air(solids[idx]) {
                    water_q[idx] = 0;
                    continue;
                }

                // ---- Fall exactly one block per tick (y-1) ----
                if y > 0 {
                    let bidx = lin_idx(x as u32, (y - 1) as u32, z as u32, n);
                    if ca16::is_air(solids[bidx]) {
                        let bq = water_q[bidx] as i32;
                        let cap = ca16::QTY_MAX as i32 - bq;
                        if cap > 0 {
                            let moved = q.min(cap);
                            if moved > 0 {
                                water_q[idx] = (q - moved) as u16;
                                water_q[bidx] = (bq + moved) as u16;
                                moved_units += moved as u32;
                                q -= moved;
                                // keep local q consistent for sideways phase
                            }
                        }
                    }
                }

                if q <= 0 {
                    continue;
                }

                // ---- Then level sideways aggressively (still 1-cell moves) ----
                let hash = splitmix32(idx as u32);
                let rot = ((hash >> 1) & 3) as usize;
                let dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)];

                // Re-read (may have changed after falling)
                q = water_q[idx] as i32;

                for k in 0..4 {
                    if q <= 0 {
                        break;
                    }
                    let (dx, dz) = dirs[(k + rot) & 3];
                    let nx = x + dx;
                    let nz = z + dz;
                    if nx < 0 || nx >= ni || nz < 0 || nz >= ni {
                        continue;
                    }

                    let nidx = lin_idx(nx as u32, y as u32, nz as u32, n);
                    if !ca16::is_air(solids[nidx]) {
                        continue;
                    }

                    let nq = water_q[nidx] as i32;
                    let cap = ca16::QTY_MAX as i32 - nq;
                    if cap <= 0 {
                        continue;
                    }

                    // Move towards equalization quickly:
                    // move enough so neighbor approaches our level (halfway).
                    if q <= nq + 1 {
                        continue;
                    }

                    let target = (q + nq) / 2;
                    let mut moved = (q - target).max(1);
                    moved = moved.min(cap).min(q);

                    if moved > 0 {
                        water_q[idx] = (q - moved) as u16;
                        water_q[nidx] = (nq + moved) as u16;
                        moved_units += moved as u32;
                        q -= moved;
                    }
                }
            }
        }
    }

    moved_units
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

/// Identity: returns the original block unchanged.
pub struct AirRule;
impl Rule for AirRule {
    #[inline]
    fn next_payload(&self, _pos: IVec3, self_payload: u16, _s: ScoreInput) -> u16 {
        self_payload
    }
}

/// Stone: make changes *bigger* so you can see qty-driven hue changes if enabled.
pub struct StoneRule;
impl Rule for StoneRule {
    fn next_payload(&self, _pos: IVec3, self_payload: u16, s: ScoreInput) -> u16 {
        let mut q = ca16::qty(self_payload) as i32;

        // stronger crumble/compact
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
}

/// Dirt: compacts faster; toggles subtype bit0 as “grass nearby” marker.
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
}

/// Grass: grows faster when supported and near other grass; decays faster when floating.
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
}

/// WaterRule here is LOCAL-only. REAL movement is in transport.
/// Keep identity (or add pressure/subtype logic later).
pub struct WaterRule;
impl Rule for WaterRule {
    #[inline]
    fn next_payload(&self, _pos: IVec3, self_payload: u16, _s: ScoreInput) -> u16 {
        self_payload
    }
}
