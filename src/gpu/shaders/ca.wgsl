// ==========================================================
// CA decode helpers (u16: [type:3 | subtype:4 | qty:9])
// ==========================================================

const QTY_BITS     : u32 = 4u;
const SUBTYPE_BITS : u32 = 4u;
const TYPE_BITS    : u32 = 8u;

const QTY_MASK     : u32 = (1u << QTY_BITS) - 1u;     // 0x01FF
const SUBTYPE_MASK : u32 = (1u << SUBTYPE_BITS) - 1u; // 0x000F
const TYPE_MASK    : u32 = (1u << TYPE_BITS) - 1u;    // 0x0007

const SUBTYPE_SHIFT : u32 = QTY_BITS;                  // 9
const TYPE_SHIFT    : u32 = QTY_BITS + SUBTYPE_BITS;   // 13


const WATER_CELL_TYPE : u32 = 4u; // Water Type 4, Subtype 0 (Base)

fn ca_type(v: u32) -> u32 {
  return (v >> TYPE_SHIFT) & TYPE_MASK;
}
fn ca_subtype(v: u32) -> u32 {
  return (v >> SUBTYPE_SHIFT) & SUBTYPE_MASK;
}
fn ca_qty(v: u32) -> u32 {
  return v & QTY_MASK;
}

fn pal_index_from_cell(v16: u32) -> u32 {
    return (v16 >> SUBTYPE_SHIFT);
}
