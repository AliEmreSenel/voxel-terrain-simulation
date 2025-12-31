use clap::Parser;
use glam::{Mat4, Vec3};
use indicatif::{ProgressBar, ProgressStyle};
use pollster::block_on;
use std::{
    collections::{HashSet, VecDeque},
    sync::{mpsc, Arc},
    time::{Duration, Instant},
};
use svo_gpu::{
    ca::StepStats,
    svo::{build_svo_par, BuildProgress, SimulationWorkspace, Svo},
    world_gen::{debug::DebugWorld, perlin::PerlinWorld},
};
use wgpu::{util::DeviceExt, Backends, InstanceDescriptor, InstanceFlags, StoreOp};
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::*,
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, Window, WindowId},
};

// ==================================================================================
//                                 CONSTANTS & TYPES
// ==================================================================================

const RAY_TEX_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct CameraUbo {
    inv_view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 3], // xyz + pad
    render_mode: u32,
}

unsafe impl bytemuck::Pod for CameraUbo {}
unsafe impl bytemuck::Zeroable for CameraUbo {}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct WorldUbo {
    root_size: f32,
    root_index: u32,
    node_count: u32,
    child_count: u32,
}

unsafe impl bytemuck::Pod for WorldUbo {}
unsafe impl bytemuck::Zeroable for WorldUbo {}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct LightingUbo {
    sun_dir: [f32; 4],
    sun_col_intensity: [f32; 4],
}

unsafe impl bytemuck::Pod for LightingUbo {}
unsafe impl bytemuck::Zeroable for LightingUbo {}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct PostUbo {
    fog_color: [f32; 4],
    params0: [f32; 4],
    params1: [f32; 4],
}

unsafe impl bytemuck::Pod for PostUbo {}
unsafe impl bytemuck::Zeroable for PostUbo {}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct ScreenUbo {
    resolution: [u32; 2],
    _pad: [u32; 2],
}

unsafe impl bytemuck::Pod for ScreenUbo {}
unsafe impl bytemuck::Zeroable for ScreenUbo {}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Palette {
    color: [f32; 4],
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

// ==================================================================================
//                                RESOURCE MANAGEMENT
// ==================================================================================

struct ResizeableBuffer {
    buffer: wgpu::Buffer,
    capacity_bytes: u64,
    label: String,
    usage: wgpu::BufferUsages,
}

impl ResizeableBuffer {
    fn new(device: &wgpu::Device, label: &str, data: &[u8], usage: wgpu::BufferUsages) -> Self {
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

    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &[u8]) -> bool {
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

// ==================================================================================
//                                    RENDERER
// ==================================================================================

struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,

    // Pipelines
    pipeline_compute: [wgpu::ComputePipeline; 3],
    pipeline_present: wgpu::RenderPipeline,

    // Bind Group Layouts
    bgl_compute: wgpu::BindGroupLayout,
    bgl_present: wgpu::BindGroupLayout,

    // Active Bind Groups
    bg_compute: wgpu::BindGroup,
    bg_present: wgpu::BindGroup,

    // Resources
    ray_tex_view: wgpu::TextureView,
    sampler: wgpu::Sampler,

    // Buffers
    buf_nodes: ResizeableBuffer,
    buf_children: ResizeableBuffer,
    buf_cam: wgpu::Buffer,
    buf_world: wgpu::Buffer,
    buf_palette: wgpu::Buffer,
    buf_light: wgpu::Buffer,
    buf_post: wgpu::Buffer,
    buf_screen: wgpu::Buffer,

    // State
    pub sun_az: f32,
    pub sun_el: f32,
}

impl Renderer {
    async fn new(window: Arc<Window>, width: u32, height: u32, gpu_svo: &GpuSvo) -> Self {
        let instance = wgpu::Instance::new(&InstanceDescriptor {
            backends: Backends::VULKAN | Backends::DX12 | Backends::METAL,
            flags: InstanceFlags::default(),
            ..Default::default()
        });

        let surface = instance.create_surface(window).unwrap();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .expect("No GPU found");

        let mut limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits());
        limits.max_buffer_size = 2147483648 * 2;
        limits.max_storage_buffer_binding_size = 2147483644;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: None,
                required_features: wgpu::Features::default(),
                required_limits: limits,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await
            .unwrap();

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let (_, ray_tex_view) = create_ray_tex(&device, width, height);

        let buf_nodes = ResizeableBuffer::new(
            &device,
            "nodes",
            bytemuck::cast_slice(&gpu_svo.nodes),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let c_slice = if gpu_svo.children.is_empty() {
            &[0u8; 4]
        } else {
            bytemuck::cast_slice(&gpu_svo.children)
        };
        let buf_children = ResizeableBuffer::new(
            &device,
            "children",
            c_slice,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );

        let buf_cam = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cam"),
            size: std::mem::size_of::<CameraUbo>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let world_uniform = WorldUbo {
            root_size: gpu_svo.padded_size as f32,
            root_index: gpu_svo.root_index,
            node_count: gpu_svo.nodes.len() as u32,
            child_count: gpu_svo.children.len() as u32,
        };
        let buf_world = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("world"),
            contents: bytemuck::cast_slice(&[world_uniform]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let palette = vec![
            Palette {
                color: [0.0, 0.0, 0.0, 0.0],
            },
            Palette {
                color: [0.3, 0.3, 0.3, 1.0],
            },
            Palette {
                color: [0.6, 0.3, 0.0, 1.0],
            },
            Palette {
                color: [0.3, 1.0, 0.3, 1.0],
            },
            Palette {
                color: [0.1, 0.4, 0.6, 0.1],
            },
        ];
        let buf_palette = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("palette"),
            contents: bytemuck::cast_slice(&palette),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let sun_az = 0.85f32;
        let sun_el = 0.35f32;
        let buf_light = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("light"),
            contents: bytemuck::cast_slice(&[get_sun(sun_az, sun_el)]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let buf_post = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("post"),
            contents: bytemuck::cast_slice(&[PostUbo {
                fog_color: [0.8, 0.9, 1.0, 1.0],
                params0: [0.0004, 1000.0, 1.5, 1.0],
                params1: [200000.0, 0.2, 0.002, 1.0],
            }]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let buf_screen = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("screen"),
            contents: bytemuck::cast_slice(&[ScreenUbo {
                resolution: [width, height],
                _pad: [0, 0],
            }]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bgl_compute = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compute_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        view_dimension: wgpu::TextureViewDimension::D2,
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: RAY_TEX_FORMAT,
                    },
                    count: None,
                },
            ],
        });

        let bg_compute = create_compute_bg(
            &device,
            &bgl_compute,
            &buf_cam,
            &buf_world,
            &buf_nodes.buffer,
            &buf_children.buffer,
            &buf_palette,
            &buf_light,
            &buf_post,
            &buf_screen,
            &ray_tex_view,
        );

        let shader_src = format!(
            "{}\n\n{}",
            include_str!("../shader/ca.wgsl"),
            include_str!("../shader/octree.wgsl")
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cs"),
            source: wgpu::ShaderSource::Wgsl(shader_src.into()),
        });

        let pipeline_compute = [
            make_compute_pipeline(&device, &bgl_compute, &shader, "cs_mode0"),
            make_compute_pipeline(&device, &bgl_compute, &shader, "cs_mode1"),
            make_compute_pipeline(&device, &bgl_compute, &shader, "cs_mode2"),
        ];

        let (pipeline_present, bgl_present) = make_present_pipeline(&device, format);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let bg_present = create_present_bg(&device, &bgl_present, &ray_tex_view, &sampler);

        Self {
            surface,
            device,
            queue,
            config,
            pipeline_compute,
            pipeline_present,
            bgl_compute,
            bgl_present,
            bg_compute,
            bg_present,
            ray_tex_view,
            sampler,
            buf_nodes,
            buf_children,
            buf_cam,
            buf_world,
            buf_palette,
            buf_light,
            buf_post,
            buf_screen,
            sun_az,
            sun_el,
        }
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);

            let (_, view) = create_ray_tex(&self.device, width, height);
            self.ray_tex_view = view;

            self.queue.write_buffer(
                &self.buf_screen,
                0,
                bytemuck::cast_slice(&[ScreenUbo {
                    resolution: [width, height],
                    _pad: [0, 0],
                }]),
            );

            self.recreate_bindings();
        }
    }

    fn recreate_bindings(&mut self) {
        self.bg_compute = create_compute_bg(
            &self.device,
            &self.bgl_compute,
            &self.buf_cam,
            &self.buf_world,
            &self.buf_nodes.buffer,
            &self.buf_children.buffer,
            &self.buf_palette,
            &self.buf_light,
            &self.buf_post,
            &self.buf_screen,
            &self.ray_tex_view,
        );
        self.bg_present = create_present_bg(
            &self.device,
            &self.bgl_present,
            &self.ray_tex_view,
            &self.sampler,
        );
    }

    fn update_svo(&mut self, svo: &GpuSvo) {
        let r1 = self
            .buf_nodes
            .upload(&self.device, &self.queue, bytemuck::cast_slice(&svo.nodes));

        let c_slice = if svo.children.is_empty() {
            &[0u8; 4]
        } else {
            bytemuck::cast_slice(&svo.children)
        };
        let r2 = self.buf_children.upload(&self.device, &self.queue, c_slice);

        self.queue.write_buffer(
            &self.buf_world,
            0,
            bytemuck::cast_slice(&[WorldUbo {
                root_size: svo.padded_size as f32,
                root_index: svo.root_index,
                node_count: svo.nodes.len() as u32,
                child_count: svo.children.len() as u32,
            }]),
        );

        if r1 || r2 {
            self.recreate_bindings();
        }
    }

    fn update_camera(&self, pos: Vec3, yaw: f32, pitch: f32, mode: u32) {
        upload_cam(
            &self.queue,
            &self.buf_cam,
            pos,
            yaw,
            pitch,
            self.config.width as f32 / self.config.height as f32,
            mode,
        );
    }

    fn update_sun(&mut self) {
        self.queue.write_buffer(
            &self.buf_light,
            0,
            bytemuck::cast_slice(&[get_sun(self.sun_az, self.sun_el)]),
        );
    }

    fn render(&self, mode: u32) -> Result<(), wgpu::SurfaceError> {
        let frame = self.surface.get_current_texture()?;
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());

        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            cpass.set_pipeline(&self.pipeline_compute[mode as usize]);
            cpass.set_bind_group(0, &self.bg_compute, &[]);
            cpass.dispatch_workgroups((self.config.width + 7) / 8, (self.config.height + 7) / 8, 1);
        }

        {
            let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("present"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                ..Default::default()
            });
            rpass.set_pipeline(&self.pipeline_present);
            rpass.set_bind_group(0, &self.bg_present, &[]);
            rpass.draw(0..3, 0..1);
        }

        self.queue.submit(Some(enc.finish()));
        frame.present();
        Ok(())
    }
}

// ==================================================================================
//                                   HELPERS
// ==================================================================================

fn create_compute_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    cam: &wgpu::Buffer,
    world: &wgpu::Buffer,
    nodes: &wgpu::Buffer,
    children: &wgpu::Buffer,
    pal: &wgpu::Buffer,
    light: &wgpu::Buffer,
    post: &wgpu::Buffer,
    screen: &wgpu::Buffer,
    view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("compute_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: cam.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: world.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: nodes.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: children.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: pal.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: light.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: post.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: screen.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(view),
            },
        ],
    })
}

fn create_present_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("present_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn create_ray_tex(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ray_tex"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: RAY_TEX_FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn make_compute_pipeline(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[bgl],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&layout),
        module,
        entry_point: Some(entry),
        cache: None,
        compilation_options: wgpu::PipelineCompilationOptions::default(),
    })
}

fn make_present_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
) -> (wgpu::RenderPipeline, wgpu::BindGroupLayout) {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("present_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../shader/present.wgsl").into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("present_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    multisampled: false,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[&bgl],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("present_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_fullscreen"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_present"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    (pipeline, bgl)
}

fn upload_cam(
    queue: &wgpu::Queue,
    buf: &wgpu::Buffer,
    pos: Vec3,
    yaw: f32,
    pitch: f32,
    aspect: f32,
    mode: u32,
) {
    let dir = Vec3::new(
        pitch.cos() * yaw.sin(),
        pitch.sin(),
        pitch.cos() * yaw.cos(),
    )
    .normalize();

    let view = Mat4::look_at_rh(Vec3::ZERO, dir, Vec3::Y);
    let proj = Mat4::perspective_rh_gl(60f32.to_radians(), aspect, 1.0, 40000.0);

    queue.write_buffer(
        buf,
        0,
        bytemuck::cast_slice(&[CameraUbo {
            inv_view_proj: (proj * view).inverse().to_cols_array_2d(),
            cam_pos: [pos.x, pos.y, pos.z],
            render_mode: mode,
        }]),
    );
}

fn get_sun(az: f32, el: f32) -> LightingUbo {
    let (sa, ca) = az.sin_cos();
    let (se, ce) = el.sin_cos();
    let dir = Vec3::new(sa * ce, se, ca * ce).normalize();
    LightingUbo {
        sun_dir: [dir.x, dir.y, dir.z, 0.0],
        sun_col_intensity: [1.0, 0.97, 0.90, 1.0],
    }
}

fn set_mouse_capture(window: &Window, capture: bool) -> bool {
    if capture {
        let _ = window
            .set_cursor_grab(CursorGrabMode::Locked)
            .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined));
        window.set_cursor_visible(false);
        true
    } else {
        let _ = window.set_cursor_grab(CursorGrabMode::None);
        window.set_cursor_visible(true);
        false
    }
}

// ==================================================================================
//                                 MAIN COMMANDS
// ==================================================================================

enum SimCommand {
    SetPaused(bool),
    SetTps(f64),
    Stop,
}

#[derive(clap::ValueEnum, Clone, Debug)]
enum WorldKind {
    Perlin,
    Debug,
}

#[derive(Parser, Debug)]
#[command(
    name = "svo_gpu",
    about = "Sparse Voxel Octree builder + GPU raycaster"
)]
struct Cli {
    #[arg(value_name = "SIZE", default_value_t = 10_000)]
    size: u32,
    #[arg(long, value_enum, default_value_t = WorldKind::Perlin)]
    world: WorldKind,
    #[arg(long, default_value_t = 1337)]
    seed: u32,
    #[arg(long, default_value_t = 0.002)]
    terrain_scale: f64,
    #[arg(long, default_value_t = 0.5)]
    height_fraction: f64,
    #[arg(long, default_value_t = false)]
    disable_simulation: bool,
    #[arg(long, default_value_t = 1)]
    debug_stone_thickness: u32,
    #[arg(long, default_value_t = 40)]
    debug_sphere_count: u32,
    #[arg(long, default_value_t = 8)]
    debug_min_radius: u32,
    #[arg(long, default_value_t = 24)]
    debug_max_radius: u32,
    #[arg(long, default_value_t = false)]
    quiet: bool,
    #[arg(long, default_value_t = 1280)]
    width: u32,
    #[arg(long, default_value_t = 720)]
    height: u32,
}

// ==================================================================================
//                                APPLICATION & ENTRY
// ==================================================================================

struct SvoApp {
    // Communication & SVO
    init_svo: Option<GpuSvo>,
    tx_cmd: mpsc::Sender<SimCommand>,
    rx_data: mpsc::Receiver<(GpuSvo, StepStats)>,

    // Config
    width: u32,
    height: u32,

    // Runtime
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,

    // Camera / Input
    pos: Vec3,
    yaw: f32,
    pitch: f32,
    mode: u32,
    keys: HashSet<KeyCode>,
    mouse_captured: bool,

    // Simulation State
    sim_paused: bool,
    target_tps: f64,
    current_stats: StepStats,

    // Timing
    last_frame: Instant,
    frame_times: VecDeque<Instant>,
    start_time: Instant,
    last_stat_update: Instant,
    real_tps: f32,
}

impl ApplicationHandler for SvoApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            let attr = Window::default_attributes()
                .with_title("SVO Raycaster")
                .with_inner_size(LogicalSize::new(self.width, self.height));

            let window = Arc::new(event_loop.create_window(attr).unwrap());

            // Initialize Renderer (blocking async)
            // We use init_svo here, then drop it to avoid holding duplicate memory (Renderer copies to GPU)
            let svo_ref = self.init_svo.as_ref().expect("SVO not initialized");
            // Fixed: removed `mut` here
            let renderer = block_on(Renderer::new(
                window.clone(),
                self.width,
                self.height,
                svo_ref,
            ));

            // Initial Camera Upload
            renderer.update_camera(self.pos, self.yaw, self.pitch, self.mode);

            // Setup Mouse
            set_mouse_capture(&window, self.mouse_captured);

            self.window = Some(window);
            self.renderer = Some(renderer);
            self.last_frame = Instant::now();
            self.start_time = Instant::now();
            self.last_stat_update = Instant::now();

            // Clear init_svo to free host memory if desired (optional)
            self.init_svo = None;
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => {
                let _ = self.tx_cmd.send(SimCommand::Stop);
                event_loop.exit();
            }
            WindowEvent::RedrawRequested => {
                self.update_and_render(event_loop);
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        state: ElementState::Pressed,
                        physical_key: PhysicalKey::Code(k),
                        ..
                    },
                ..
            } => {
                self.keys.insert(k);
                match k {
                    KeyCode::KeyP => {
                        self.sim_paused = !self.sim_paused;
                        let _ = self.tx_cmd.send(SimCommand::SetPaused(self.sim_paused));
                        self.force_update_title();
                    }
                    KeyCode::BracketLeft => {
                        self.target_tps = (self.target_tps - 1.0).max(1.0);
                        let _ = self.tx_cmd.send(SimCommand::SetTps(self.target_tps));
                        println!("Target TPS: {:.1}", self.target_tps);
                    }
                    KeyCode::BracketRight => {
                        self.target_tps = (self.target_tps + 1.0).min(999.0);
                        let _ = self.tx_cmd.send(SimCommand::SetTps(self.target_tps));
                        println!("Target TPS: {:.1}", self.target_tps);
                    }
                    KeyCode::KeyM => self.mode = (self.mode + 1) % 3,
                    KeyCode::KeyQ | KeyCode::Escape => event_loop.exit(),
                    KeyCode::F1 => {
                        if let Some(window) = &self.window {
                            self.mouse_captured = !self.mouse_captured;
                            set_mouse_capture(window, self.mouse_captured);
                        }
                    }
                    _ => {}
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        state: ElementState::Released,
                        physical_key: PhysicalKey::Code(k),
                        ..
                    },
                ..
            } => {
                self.keys.remove(&k);
            }
            WindowEvent::Resized(new_size) => {
                if let Some(renderer) = &mut self.renderer {
                    renderer.resize(new_size.width, new_size.height);
                    self.width = new_size.width;
                    self.height = new_size.height;
                }
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta } = event {
            if self.mouse_captured {
                self.yaw -= delta.0 as f32 * 0.002;
                self.pitch -= delta.1 as f32 * 0.002;
                self.pitch = self.pitch.clamp(-1.5, 1.5);
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

impl SvoApp {
    fn update_and_render(&mut self, event_loop: &ActiveEventLoop) {
        // Quick check to exit if resources aren't ready
        if self.renderer.is_none() || self.window.is_none() {
            return;
        }

        // 1. Process Data & Borrows
        // We do this BEFORE creating the mutable borrow of renderer to calculate stats
        // However, `renderer.update_svo` requires mutable renderer.
        // So we split the borrowing carefully.

        let renderer = self.renderer.as_mut().unwrap();
        // Fixed: Use local window variable and allow disjoint borrow
        let window = self.window.as_ref().unwrap();

        let now = Instant::now();
        let mut latest_svo = None;

        while let Ok((frame, stats)) = self.rx_data.try_recv() {
            latest_svo = Some(frame);
            self.current_stats = stats;
            self.frame_times.push_back(now);
        }

        while self
            .frame_times
            .front()
            .is_some_and(|&t| now.duration_since(t).as_secs_f32() > 10.0)
        {
            self.frame_times.pop_front();
        }

        if let Some(svo) = latest_svo {
            renderer.update_svo(&svo);
        }

        // 2. Update Stats & Title (Inlined to avoid conflicting borrows)
        if self.last_stat_update.elapsed() >= Duration::from_millis(250) {
            let window_secs = self.start_time.elapsed().as_secs_f32().min(10.0);
            if window_secs > 0.001 {
                self.real_tps = self.frame_times.len() as f32 / window_secs;
            } else {
                self.real_tps = 0.0;
            }
            self.last_stat_update = now;

            // INLINED logic using local 'window' and 'self.fields'
            let status_str = if self.sim_paused { "PAUSED" } else { "RUNNING" };
            let fraction = if self.current_stats.total_non_air > 0 {
                (self.current_stats.scheduled_count as f32
                    / self.current_stats.total_non_air as f32)
                    * 100.0
            } else {
                0.0
            };

            window.set_title(&format!(
                "SVO Raycaster | TPS 10s MA: {:.2} | Active: {}/{} ({:.2}%) | Status: {}",
                self.real_tps,
                self.current_stats.scheduled_count,
                self.current_stats.total_non_air,
                fraction,
                status_str
            ));
        }

        // 3. Input & Movement
        let dt = self.last_frame.elapsed().as_secs_f32();
        self.last_frame = Instant::now();

        let (dir_sin_y, dir_cos_y) = self.yaw.sin_cos();
        let (dir_sin_p, dir_cos_p) = self.pitch.sin_cos();
        let dir = Vec3::new(dir_cos_p * dir_sin_y, dir_sin_p, dir_cos_p * dir_cos_y).normalize();
        let right = dir.cross(Vec3::Y).normalize();

        let speed = if self.keys.contains(&KeyCode::ControlLeft) {
            500.0
        } else {
            100.0
        } * dt;

        if self.keys.contains(&KeyCode::KeyW) {
            self.pos += dir * speed;
        }
        if self.keys.contains(&KeyCode::KeyS) {
            self.pos -= dir * speed;
        }
        if self.keys.contains(&KeyCode::KeyA) {
            self.pos -= right * speed;
        }
        if self.keys.contains(&KeyCode::KeyD) {
            self.pos += right * speed;
        }
        if self.keys.contains(&KeyCode::Space) {
            self.pos += Vec3::Y * speed;
        }
        if self.keys.contains(&KeyCode::ShiftLeft) {
            self.pos -= Vec3::Y * speed;
        }

        if self.keys.contains(&KeyCode::KeyZ) {
            renderer.sun_az -= dt;
            renderer.update_sun();
        }
        if self.keys.contains(&KeyCode::KeyX) {
            renderer.sun_az += dt;
            renderer.update_sun();
        }

        if self.keys.contains(&KeyCode::KeyC) {
            if self.keys.contains(&KeyCode::ControlLeft) {
                renderer.sun_el -= dt;
            } else {
                renderer.sun_el += dt;
            }
            renderer.sun_el = renderer.sun_el.clamp(-1.3, 1.3);
            renderer.update_sun();
        }

        renderer.update_camera(self.pos, self.yaw, self.pitch, self.mode);

        match renderer.render(self.mode) {
            Ok(_) => {}
            Err(wgpu::SurfaceError::Lost) => {
                renderer.resize(self.width, self.height);
            }
            Err(wgpu::SurfaceError::OutOfMemory) => event_loop.exit(),
            Err(e) => eprintln!("{:?}", e),
        }
    }

    // Helper for non-render-loop updates (e.g. key press)
    // This one is fine to take &self because it doesn't borrow renderer
    fn force_update_title(&self) {
        if let Some(window) = &self.window {
            let status_str = if self.sim_paused { "PAUSED" } else { "RUNNING" };
            let fraction = if self.current_stats.total_non_air > 0 {
                (self.current_stats.scheduled_count as f32
                    / self.current_stats.total_non_air as f32)
                    * 100.0
            } else {
                0.0
            };

            window.set_title(&format!(
                "SVO Raycaster | TPS 10s MA: {:.2} | Active: {}/{} ({:.2}%) | Status: {}",
                self.real_tps,
                self.current_stats.scheduled_count,
                self.current_stats.total_non_air,
                fraction,
                status_str
            ));
        }
    }
}

fn main() {
    let cli = Cli::parse();

    // 1. Build SVO
    let spinner = if !cli.quiet {
        let b = ProgressBar::new_spinner();
        b.set_style(
            ProgressStyle::with_template("{spinner} {msg}")
                .unwrap()
                .tick_chars("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏ "),
        );
        b.set_message("Building SVO...");
        b.enable_steady_tick(Duration::from_millis(80));
        Some(b)
    } else {
        None
    };

    let mut prog = BuildProgress::new();
    let t0 = Instant::now();
    let svo = match cli.world {
        WorldKind::Perlin => build_svo_par(
            &PerlinWorld::new(cli.size, cli.seed, cli.terrain_scale, cli.height_fraction),
            cli.size,
            &mut prog,
        ),
        WorldKind::Debug => build_svo_par(
            &DebugWorld::new(
                cli.size,
                cli.seed,
                cli.debug_stone_thickness,
                cli.debug_sphere_count,
                cli.debug_min_radius,
                cli.debug_max_radius,
            ),
            cli.size,
            &mut prog,
        ),
    };

    if let Some(b) = spinner {
        b.finish_with_message(format!(
            "SVO Ready in {:.2?} | Nodes: {}",
            t0.elapsed(),
            svo.nodes.len()
        ));
    }

    let gpu_svo: GpuSvo = (&svo).into();
    let (tx_cmd, rx_cmd) = mpsc::channel::<SimCommand>();
    let (tx_data, rx_data) = mpsc::channel::<(GpuSvo, StepStats)>();

    // 2. Start Simulation Thread
    if !cli.disable_simulation {
        let mut svo_sim = svo;
        std::thread::spawn(move || {
            let mut paused = false;
            let mut sim_workspace = SimulationWorkspace::new();
            let mut tick_dt = Duration::from_secs_f64(1.0 / 150.0);
            let mut next_tick = Instant::now();

            loop {
                while let Ok(cmd) = rx_cmd.try_recv() {
                    match cmd {
                        SimCommand::Stop => return,
                        SimCommand::SetPaused(p) => {
                            paused = p;
                            next_tick = Instant::now();
                        }
                        SimCommand::SetTps(t) => {
                            if t > 0.0 {
                                tick_dt = Duration::from_secs_f64(1.0 / t);
                                next_tick = Instant::now();
                            }
                        }
                    }
                }

                if !paused {
                    let now = Instant::now();
                    if now >= next_tick {
                        let (next_svo, stats) = svo_sim.step_terrain_with_stats(&mut sim_workspace);
                        let frame: GpuSvo = (&next_svo).into();
                        svo_sim = next_svo;
                        if tx_data.send((frame, stats)).is_err() {
                            return;
                        }
                        next_tick += tick_dt;
                        if next_tick < now {
                            next_tick = now + tick_dt;
                        }
                    } else {
                        std::thread::sleep((next_tick - now).min(Duration::from_millis(5)));
                    }
                }
            }
        });
    }

    // 3. Prepare Application
    let event_loop = EventLoop::new().unwrap();

    let start_pos = Vec3::new(
        gpu_svo.padded_size as f32 * 0.5,
        gpu_svo.padded_size as f32 * 0.8,
        -(gpu_svo.padded_size as f32) * 0.8,
    );

    let mut app = SvoApp {
        init_svo: Some(gpu_svo),
        tx_cmd,
        rx_data,
        width: cli.width,
        height: cli.height,
        window: None,
        renderer: None,
        pos: start_pos,
        yaw: 0.0,
        pitch: 0.3,
        mode: 0,
        keys: HashSet::new(),
        mouse_captured: true,
        sim_paused: cli.disable_simulation,
        target_tps: 150.0,
        current_stats: StepStats::default(),
        last_frame: Instant::now(),
        frame_times: VecDeque::new(),
        start_time: Instant::now(),
        last_stat_update: Instant::now(),
        real_tps: 0.0,
    };

    // 4. Run Loop
    event_loop.run_app(&mut app).unwrap();
}

