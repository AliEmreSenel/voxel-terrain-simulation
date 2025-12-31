use glam::Vec3;
use svo_gpu::svo::Svo;
use wgpu::util::DeviceExt;

pub const RAY_TEX_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct CameraUbo {
    pub inv_view_proj: [[f32; 4]; 4],
    pub cam_pos: [f32; 3], // xyz + pad
    pub render_mode: u32,
}

unsafe impl bytemuck::Pod for CameraUbo {}
unsafe impl bytemuck::Zeroable for CameraUbo {}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct WorldUbo {
    pub root_size: f32,
    pub root_index: u32,
    pub node_count: u32,
    pub child_count: u32,
}

unsafe impl bytemuck::Pod for WorldUbo {}
unsafe impl bytemuck::Zeroable for WorldUbo {}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct LightingUbo {
    pub sun_dir: [f32; 4],
    pub sun_col_intensity: [f32; 4],
}

impl LightingUbo {
    pub fn new(az: f32, el: f32) -> Self {
        let (sa, ca) = az.sin_cos();
        let (se, ce) = el.sin_cos();
        let dir = Vec3::new(sa * ce, se, ca * ce).normalize();
        Self {
            sun_dir: [dir.x, dir.y, dir.z, 0.0],
            sun_col_intensity: [1.0, 0.97, 0.90, 1.0],
        }
    }
}

unsafe impl bytemuck::Pod for LightingUbo {}
unsafe impl bytemuck::Zeroable for LightingUbo {}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct PostUbo {
    pub fog_color: [f32; 4],
    pub params0: [f32; 4],
    pub params1: [f32; 4],
}

unsafe impl bytemuck::Pod for PostUbo {}
unsafe impl bytemuck::Zeroable for PostUbo {}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct ScreenUbo {
    pub resolution: [u32; 2],
    pub _pad: [u32; 2],
}

unsafe impl bytemuck::Pod for ScreenUbo {}
unsafe impl bytemuck::Zeroable for ScreenUbo {}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Palette {
    pub color: [f32; 4],
}

unsafe impl bytemuck::Pod for Palette {}
unsafe impl bytemuck::Zeroable for Palette {}

/// GPU-friendly node (16 bytes). WGSL layout compatible.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuNode {
    pub first_child: u32,
    pub data: u32, // Packed: Tag(8) | Mask(8) | Value(16)
}
unsafe impl bytemuck::Zeroable for GpuNode {}
unsafe impl bytemuck::Pod for GpuNode {}

#[repr(C)]
pub struct GpuSvo {
    pub nodes: Vec<GpuNode>,
    pub children: Vec<u32>,
    pub root_index: u32,
    pub padded_size: u32,
    pub requested_size: u32,
}

impl From<&Svo> for GpuSvo {
    fn from(s: &Svo) -> Self {
        if s.root.is_none() {
            return Self {
                nodes: vec![GpuNode {
                    data: (1u32 << 24), // Tag=1 (Leaf), Value=0 (Air)
                    first_child: 0,
                }],
                children: Vec::new(),
                root_index: 0,
                padded_size: s.padded_size,
                requested_size: s.requested_size,
            };
        }

        let nodes: Vec<GpuNode> = s
            .nodes
            .iter()
            .map(|n| GpuNode {
                data: (n.tag as u32) << 24 | (n.child_mask as u32) << 16 | (n.value as u32),
                first_child: n.first_child,
            })
            .collect();

        Self {
            nodes,
            children: s.children.clone(),
            root_index: s.root.unwrap(),
            padded_size: s.padded_size,
            requested_size: s.requested_size,
        }
    }
}

pub struct ResizeableBuffer {
    pub buffer: wgpu::Buffer,
    pub capacity_bytes: u64,
    pub label: String,
    pub usage: wgpu::BufferUsages,
}

impl ResizeableBuffer {
    pub fn new(device: &wgpu::Device, label: &str, data: &[u8], usage: wgpu::BufferUsages) -> Self {
        let size = (data.len() as u64).max(16);
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: data,
            usage,
        });
        Self {
            buffer,
            capacity_bytes: size,
            label: label.to_string(),
            usage,
        }
    }

    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &[u8]) -> bool {
        let req_size = data.len() as u64;
        if req_size == 0 {
            return false;
        }

        if req_size <= self.capacity_bytes {
            queue.write_buffer(&self.buffer, 0, data);
            false
        } else {
            let new_capacity = req_size.next_power_of_two().max(self.capacity_bytes * 2);
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&self.label),
                size: new_capacity,
                usage: self.usage,
                mapped_at_creation: false,
            });
            queue.write_buffer(&self.buffer, 0, data);
            self.capacity_bytes = new_capacity;
            true
        }
    }
}
