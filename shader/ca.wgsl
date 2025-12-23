// ==========================================================
// CA decode helpers (u16: [type:3 | subtype:4 | qty:9])
// ==========================================================

const QTY_BITS     : u32 = 9u;
const SUBTYPE_BITS : u32 = 4u;
const TYPE_BITS    : u32 = 3u;

const QTY_MASK     : u32 = (1u << QTY_BITS) - 1u;     // 0x01FF
const SUBTYPE_MASK : u32 = (1u << SUBTYPE_BITS) - 1u; // 0x000F
const TYPE_MASK    : u32 = (1u << TYPE_BITS) - 1u;    // 0x0007

const SUBTYPE_SHIFT : u32 = QTY_BITS;                  // 9
const TYPE_SHIFT    : u32 = QTY_BITS + SUBTYPE_BITS;   // 13

fn ca_type(v: u32) -> u32 {
  return (v >> TYPE_SHIFT) & TYPE_MASK;
}
fn ca_subtype(v: u32) -> u32 {
  return (v >> SUBTYPE_SHIFT) & SUBTYPE_MASK;
}
fn ca_qty(v: u32) -> u32 {
  return v & QTY_MASK;
}

// Palette mapping (simple): palette index == type id
// 0 Air, 1 Stone, 2 Dirt, 3 Grass, 4 Water
fn pal_index_from_cell(v16: u32) -> u32 {
  return ca_type(v16);
}