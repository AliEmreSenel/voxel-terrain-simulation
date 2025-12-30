#[inline(always)]
pub fn decode_morton_32(code: u32) -> (u32, u32, u32) {
    (
        compact_bits(code),
        compact_bits(code >> 1),
        compact_bits(code >> 2),
    )
}

#[inline(always)]
pub fn compact_bits(mut x: u32) -> u32 {
    x &= 0x09249249;
    x = (x ^ (x >> 2)) & 0x030c30c3;
    x = (x ^ (x >> 4)) & 0x0300f00f;
    x = (x ^ (x >> 8)) & 0x030000ff;
    x = (x ^ (x >> 16)) & 0x000003ff;
    x
}

#[inline(always)]
pub fn spread_bits(v: u32) -> u32 {
    let mut x = v & 0x000003ff;
    x = (x | (x << 16)) & 0x030000ff;
    x = (x | (x << 8)) & 0x0300f00f;
    x = (x | (x << 4)) & 0x030c30c3;
    x = (x | (x << 2)) & 0x09249249;
    x
}
