use crate::ca::ca16;
use glam::IVec3;

pub const CHUNK_SIZE: u32 = 16;
pub const CHUNK_SIZE_I32: i32 = CHUNK_SIZE as i32;
pub const CHUNK_VOLUME: usize = (CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE) as usize;
pub const CHUNK_STRIDE_Y: usize = CHUNK_SIZE as usize;
pub const CHUNK_STRIDE_Z: usize = (CHUNK_SIZE * CHUNK_SIZE) as usize;
pub const DEFAULT_MAX_CHUNK_SLOTS: usize = 1000;

#[derive(Clone)]
pub struct Chunk {
    pub data: Box<[u16; CHUNK_VOLUME]>,
    pub dirty: bool,
    pub last_access: u64,
    pub coords: IVec3,
    pub has_content: bool,
}

impl Chunk {
    pub fn new(coords: IVec3) -> Self {
        Self {
            data: Box::new([0u16; CHUNK_VOLUME]),
            dirty: false,
            last_access: 0,
            coords,
            has_content: false,
        }
    }

    pub fn new_uniform(coords: IVec3, value: u16) -> Self {
        let has_content = !ca16::is_air(value);
        Self {
            data: Box::new([value; CHUNK_VOLUME]),
            dirty: false,
            last_access: 0,
            coords,
            has_content,
        }
    }

    #[inline(always)]
    pub fn get(&self, x: u32, y: u32, z: u32) -> u16 {
        let idx = (x as usize) + (y as usize * CHUNK_STRIDE_Y) + (z as usize * CHUNK_STRIDE_Z);
        self.data[idx]
    }

    #[inline(always)]
    pub fn set(&mut self, x: u32, y: u32, z: u32, value: u16) {
        let idx = (x as usize) + (y as usize * CHUNK_STRIDE_Y) + (z as usize * CHUNK_STRIDE_Z);
        if self.data[idx] != value {
            self.data[idx] = value;
            self.dirty = true;
            if !ca16::is_air(value) {
                self.has_content = true;
            }
        }
    }

    #[inline(always)]
    pub fn local_to_idx(x: u32, y: u32, z: u32) -> usize {
        (x as usize) + (y as usize * CHUNK_STRIDE_Y) + (z as usize * CHUNK_STRIDE_Z)
    }

    #[inline(always)]
    pub fn idx_to_local(idx: usize) -> (u32, u32, u32) {
        let z = (idx / CHUNK_STRIDE_Z) as u32;
        let rem = idx % CHUNK_STRIDE_Z;
        let y = (rem / CHUNK_STRIDE_Y) as u32;
        let x = (rem % CHUNK_STRIDE_Y) as u32;
        (x, y, z)
    }

    pub fn recompute_has_content(&mut self) {
        self.has_content = self.data.iter().any(|&v| !ca16::is_air(v));
    }
}
