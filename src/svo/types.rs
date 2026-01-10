#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct PackedResult(u32);

impl PackedResult {
    pub const EMPTY: Self = Self(0);
    const LEAF_BASE: u32 = 1;
    const NODE_FLAG: u32 = 0x8000_0000;

    #[inline(always)]
    pub fn empty() -> Self {
        Self::EMPTY
    }

    #[inline(always)]
    pub fn leaf(val: u16) -> Self {
        Self(Self::LEAF_BASE + val as u32)
    }

    #[inline(always)]
    pub fn node(idx: u32) -> Self {
        Self(Self::NODE_FLAG | idx)
    }

    #[inline(always)]
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub fn as_leaf(self) -> Option<u16> {
        if self.0 >= Self::LEAF_BASE && self.0 < Self::NODE_FLAG {
            Some((self.0 - Self::LEAF_BASE) as u16)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn as_node(self) -> Option<u32> {
        if (self.0 & Self::NODE_FLAG) != 0 {
            Some(self.0 & !Self::NODE_FLAG)
        } else {
            None
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub first_child: u32,
    pub tag: u8,
    pub child_mask: u8,
    pub value: u16,
}

#[derive(Default, Debug, Clone)]
pub struct Svo {
    pub nodes: Vec<Node>,
    pub children: Vec<u32>,
    pub root: Option<u32>,
    pub padded_size: u32,
    pub requested_size: u32,
}
