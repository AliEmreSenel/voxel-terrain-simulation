use crate::svo::Svo;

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
        Air = 0, // None -> Air
        Stone = 1,
        Dirt = 2,
        Grass = 3,
        Water = 4, // you had 4 grass; assuming you meant water since PerlinWorld uses 4 as water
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

/* ==================== SVO voxel sampling helpers ==================== */

impl Svo {
    /// Returns the leaf payload at (x,y,z) if the voxel is present, else None.
    /// Assumes leaf nodes represent uniform value for their covered region (as built).
    #[inline]
    pub fn sample_leaf_u16(&self, x: u32, y: u32, z: u32) -> Option<u16> {
        let root = self.root?;
        if x >= self.padded_size || y >= self.padded_size || z >= self.padded_size {
            return None;
        }
        self.sample_rec(root, 0, 0, 0, self.padded_size, x, y, z)
    }

    #[inline]
    fn sample_rec(
        &self,
        node_idx: u32,
        x0: u32,
        y0: u32,
        z0: u32,
        size: u32,
        x: u32,
        y: u32,
        z: u32,
    ) -> Option<u16> {
        let n = self.nodes[node_idx as usize];
        match n.tag {
            1 => Some(n.value),
            2 => {
                let h = size / 2;
                // Determine octant for (x,y,z)
                let mut oct = 0u8;
                if x >= x0 + h {
                    oct |= 1;
                }
                if y >= y0 + h {
                    oct |= 2;
                }
                if z >= z0 + h {
                    oct |= 4;
                }

                // If child not present -> empty
                if (n.child_mask & (1 << oct)) == 0 {
                    return None;
                }

                // child pointers are packed densely in octant order;
                // need rank = number of bits set below 'oct'.
                let below_mask = (1u16 << oct) - 1;
                let rank = ((n.child_mask as u16) & below_mask).count_ones() as u32;

                let child_ptr_index = n.first_child + rank;
                let child_node_idx = self.children[child_ptr_index as usize];

                let nx0 = x0 + if (oct & 1) != 0 { h } else { 0 };
                let ny0 = y0 + if (oct & 2) != 0 { h } else { 0 };
                let nz0 = z0 + if (oct & 4) != 0 { h } else { 0 };

                self.sample_rec(child_node_idx, nx0, ny0, nz0, h, x, y, z)
            }
            _ => None,
        }
    }

    /// Set the leaf value at (x,y,z) if that voxel exists as a leaf in the tree.
    /// NOTE: This does NOT split nodes; it only updates an existing leaf node found along the path.
    #[inline]
    pub fn set_leaf_u16_if_leaf(&mut self, x: u32, y: u32, z: u32, new_val: u16) -> bool {
        let Some(root) = self.root else {
            return false;
        };
        if x >= self.padded_size || y >= self.padded_size || z >= self.padded_size {
            return false;
        }
        self.set_leaf_rec_if_leaf(root, 0, 0, 0, self.padded_size, x, y, z, new_val)
    }

    #[inline]
    fn set_leaf_rec_if_leaf(
        &mut self,
        node_idx: u32,
        x0: u32,
        y0: u32,
        z0: u32,
        size: u32,
        x: u32,
        y: u32,
        z: u32,
        new_val: u16,
    ) -> bool {
        let tag = self.nodes[node_idx as usize].tag;
        match tag {
            1 => {
                self.nodes[node_idx as usize].value = new_val;
                true
            }
            2 => {
                let n = self.nodes[node_idx as usize];
                let h = size / 2;

                let mut oct = 0u8;
                if x >= x0 + h {
                    oct |= 1;
                }
                if y >= y0 + h {
                    oct |= 2;
                }
                if z >= z0 + h {
                    oct |= 4;
                }

                if (n.child_mask & (1 << oct)) == 0 {
                    return false;
                }

                let below_mask = (1u16 << oct) - 1;
                let rank = ((n.child_mask as u16) & below_mask).count_ones() as u32;
                let child_ptr_index = n.first_child + rank;
                let child_node_idx = self.children[child_ptr_index as usize];

                let nx0 = x0 + if (oct & 1) != 0 { h } else { 0 };
                let ny0 = y0 + if (oct & 2) != 0 { h } else { 0 };
                let nz0 = z0 + if (oct & 4) != 0 { h } else { 0 };

                self.set_leaf_rec_if_leaf(child_node_idx, nx0, ny0, nz0, h, x, y, z, new_val)
            }
            _ => false,
        }
    }
}

/* ==================== Neighbourhood queries ==================== */

#[derive(Clone, Copy, Debug, Default)]
pub struct Neighbourhood4 {
    pub self_qty: u16,
    pub below_qty: u16,
    pub above_qty: u16,
    pub adjacent_sum: u32, // sum of 4 neighbours quantities
}

impl Svo {
    /// Get qty at a voxel coord; empty/out-of-bounds => 0 qty.
    #[inline]
    pub fn qty_at(&self, x: i32, y: i32, z: i32) -> u16 {
        if x < 0 || y < 0 || z < 0 {
            return 0;
        }
        let (x, y, z) = (x as u32, y as u32, z as u32);
        self.sample_leaf_u16(x, y, z).map(ca16::qty).unwrap_or(0)
    }

    /// 4-neighbourhood in XZ plane plus above/below in Y.
    /// Adjacent: (+x,-x,+z,-z)
    #[inline]
    pub fn neighbourhood_4_adjacent(&self, x: u32, y: u32, z: u32) -> Neighbourhood4 {
        let xi = x as i32;
        let yi = y as i32;
        let zi = z as i32;

        let self_qty = self.qty_at(xi, yi, zi);
        let below_qty = self.qty_at(xi, yi - 1, zi);
        let above_qty = self.qty_at(xi, yi + 1, zi);

        let a0 = self.qty_at(xi + 1, yi, zi) as u32;
        let a1 = self.qty_at(xi - 1, yi, zi) as u32;
        let a2 = self.qty_at(xi, yi, zi + 1) as u32;
        let a3 = self.qty_at(xi, yi, zi - 1) as u32;

        Neighbourhood4 {
            self_qty,
            below_qty,
            above_qty,
            adjacent_sum: a0 + a1 + a2 + a3,
        }
    }

    /// Convenience: compute the 4 counts you described from a cell payload.
    /// (If the cell is empty, self_qty=0 and you can decide how rules treat it.)
    #[inline]
    pub fn compute_neighbourhood_value(&self, x: u32, y: u32, z: u32) -> Neighbourhood4 {
        self.neighbourhood_4_adjacent(x, y, z)
    }
}
