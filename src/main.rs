mod ca;
mod svo;

use crate::svo::{build_svo_par, DebugWorld, SimulationWorkspace};
use clap::Parser;
use glam::{Mat4, Vec3};
use indicatif::{ProgressBar, ProgressStyle};
use pollster::block_on;
use std::{
    collections::HashSet,
    sync::{mpsc, Arc},
    time::{Duration, Instant},
};
use svo::{BuildProgress, GpuSvo, PerlinWorld};
use wgpu::{util::DeviceExt, Backends, InstanceDescriptor, InstanceFlags, StoreOp};
use winit::{
    dpi::LogicalSize,
    event::*,
    event_loop::{ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, WindowBuilder},
};

// ==================================================================================
//                                  HELPER STRUCTS
// ==================================================================================

struct ResizeableBuffer {
    buffer: wgpu::Buffer,
    capacity_bytes: u64,
    label: String,
    usage: wgpu::BufferUsages,
}

impl ResizeableBuffer {
    fn new(device: &wgpu::Device, label: &str, data: &[u8], usage: wgpu::BufferUsages) -> Self {
        // Initial creation is tight-fitted to data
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

    /// Uploads data to the buffer.
    /// Returns `true` if the buffer was reallocated (meaning BindGroups must be rebuilt).
    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &[u8]) -> bool {
        let req_size = data.len() as u64;
        if req_size == 0 {
            return false;
        }

        if req_size <= self.capacity_bytes {
            // Fits in existing buffer -> Fast update
            queue.write_buffer(&self.buffer, 0, data);
            false
        } else {
            // Too big -> Reallocate
            // Grow to next power of 2 to minimize future reallocations
            let new_capacity = req_size.next_power_of_two();

            // FIX: Manually create buffer with 'new_capacity' size, NOT just data size
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&self.label),
                size: new_capacity,
                usage: self.usage,
                mapped_at_creation: false,
            });

            // Write the data into the new, larger buffer
            queue.write_buffer(&self.buffer, 0, data);

            self.capacity_bytes = new_capacity;
            true
        }
    }
}

enum SimCommand {
    SetPaused(bool),
    SetTps(u32),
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
    #[arg(long, default_value_t = 0.0)]
    cave_scale: f64,
    #[arg(long, default_value_t = 0.35)]
    cave_threshold: f64,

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
//                                  GPU UNIFORMS
// ==================================================================================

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

const RAY_TEX_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

// ==================================================================================
//                                  WGPU HELPERS
// ==================================================================================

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
        label: Some("compute_pipeline_layout"),
        bind_group_layouts: &[bgl],
        push_constant_ranges: &[],
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&layout),
        module,
        entry_point: entry,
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
        label: Some("present_layout"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("present_pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: "vs_fullscreen",
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: "fs_present",
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
    });
    (pipeline, bgl)
}

fn upload_cam(
    queue: &wgpu::Queue,
    buf: &wgpu::Buffer,
    pos: Vec3,
    yaw: f32,
    pitch: f32,
    size: f32,
    aspect: f32,
    mode: u32,
) {
    let dir = Vec3::new(
        pitch.cos() * yaw.sin(),
        pitch.sin(),
        pitch.cos() * yaw.cos(),
    )
    .normalize();
    let view = Mat4::look_at_rh(pos, pos + dir, Vec3::Y);
    let proj = Mat4::perspective_rh_gl(60f32.to_radians(), aspect, 1.0, size * 4.0);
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

fn set_mouse_capture(window: &winit::window::Window, capture: bool) -> bool {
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

// Standalone function to create bind groups
fn create_compute_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buf_cam: &wgpu::Buffer,
    buf_world: &wgpu::Buffer,
    buf_nodes: &wgpu::Buffer,
    buf_children: &wgpu::Buffer,
    buf_palette: &wgpu::Buffer,
    buf_light: &wgpu::Buffer,
    buf_post: &wgpu::Buffer,
    buf_screen: &wgpu::Buffer,
    ray_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("compute_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buf_cam.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_world.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buf_nodes.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: buf_children.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: buf_palette.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: buf_light.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: buf_post.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: buf_screen.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(ray_view),
            },
        ],
    })
}

// ==================================================================================
//                                  MAIN ENTRY POINT
// ==================================================================================

fn main() {
    let cli = Cli::parse();
    let sim_enabled = !cli.disable_simulation;

    // --- 1. Build SVO on CPU (Main Thread) ---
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

    let mut svo = match cli.world {
        WorldKind::Perlin => build_svo_par(
            &PerlinWorld::new(
                cli.size,
                cli.seed,
                cli.terrain_scale,
                cli.height_fraction,
                cli.cave_scale,
                cli.cave_threshold,
            ),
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

    // --- 2. Setup Thread Channels ---
    let (tx_cmd, rx_cmd) = mpsc::channel::<SimCommand>();
    let (tx_data, rx_data) = mpsc::channel::<GpuSvo>();

    let mut svo_sim = svo;
    let mut target_tps = 5;

    std::thread::spawn(move || {
        let mut paused = !sim_enabled;
        let mut sim_workspace = SimulationWorkspace::new();
        let mut tick_dt = Duration::from_secs_f64(1.0 / target_tps as f64);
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
                        if t > 0 {
                            tick_dt = Duration::from_secs_f64(1.0 / t as f64);
                            next_tick = Instant::now();
                        }
                    }
                }
            }

            if !paused {
                let now = Instant::now();
                if now >= next_tick {
                    let next_svo = svo_sim.step_terrain(&mut sim_workspace);
                    let frame: GpuSvo = (&next_svo).into();
                    svo_sim = next_svo;
                    if tx_data.send(frame).is_err() {
                        return;
                    }
                    next_tick += tick_dt;
                    if next_tick < now {
                        next_tick = now + tick_dt;
                    }
                } else {
                    let sleep = next_tick - now;
                    std::thread::sleep(sleep.min(Duration::from_millis(5)));
                }
            } else {
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    });

    // --- 3. WGPU Setup ---
    let event_loop = EventLoop::new().unwrap();
    let window = Arc::new(
        WindowBuilder::new()
            .with_title("SVO Raycaster")
            .with_inner_size(LogicalSize::new(cli.width, cli.height))
            .build(&event_loop)
            .unwrap(),
    );

    let instance = wgpu::Instance::new(InstanceDescriptor {
        backends: Backends::VULKAN,
        flags: InstanceFlags::DEBUG,
        ..Default::default()
    });

    // Setup Surface (Clone window for ownership safety)
    let surface = instance.create_surface(window.clone()).unwrap();

    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: Some(&surface),
        force_fallback_adapter: false,
    }))
    .expect("No GPU found");

    let mut limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits());
    limits.max_buffer_size = 2147483648;
    limits.max_storage_buffer_binding_size = 2147483648;

    let (device, queue) = block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: None,
            required_features: wgpu::Features::default(),
            required_limits: limits,
        },
        None,
    ))
    .unwrap();
    let queue = Arc::new(queue);

    let caps = surface.get_capabilities(&adapter);
    let format = caps
        .formats
        .iter()
        .find(|f| f.is_srgb())
        .copied()
        .unwrap_or(caps.formats[0]);
    let mut config = wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        width: cli.width,
        height: cli.height,
        present_mode: wgpu::PresentMode::AutoVsync,
        alpha_mode: caps.alpha_modes[0],
        view_formats: vec![],
        desired_maximum_frame_latency: 2,
    };
    surface.configure(&device, &config);

    // --- 4. Buffers & Resources ---
    let (mut _ray_tex, mut ray_view) = create_ray_tex(&device, config.width, config.height);

    let mut buf_nodes = ResizeableBuffer::new(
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
    let mut buf_children = ResizeableBuffer::new(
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
    let buf_world = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("world"),
        size: std::mem::size_of::<WorldUbo>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    queue.write_buffer(
        &buf_world,
        0,
        bytemuck::cast_slice(&[WorldUbo {
            root_size: gpu_svo.padded_size as f32,
            root_index: gpu_svo.root_index,
            node_count: gpu_svo.nodes.len() as u32,
            child_count: gpu_svo.children.len() as u32,
        }]),
    );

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
            color: [0.0, 0.3, 1.0, 0.3],
        },
    ];
    let buf_palette = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("palette"),
        contents: bytemuck::cast_slice(&palette),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });

    let mut sun_az = 0.85f32;
    let mut sun_el = 0.35f32;
    let get_sun = |az: f32, el: f32| -> LightingUbo {
        let (sa, ca) = az.sin_cos();
        let (se, ce) = el.sin_cos();
        let dir = Vec3::new(sa * ce, se, ca * ce).normalize();
        LightingUbo {
            sun_dir: [dir.x, dir.y, dir.z, 0.0],
            sun_col_intensity: [1.0, 0.97, 0.90, 1.0],
        }
    };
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
            resolution: [config.width, config.height],
            _pad: [0, 0],
        }]),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });

    // --- 5. Pipelines ---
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

    let mut bind_compute = create_compute_bind_group(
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
        &ray_view,
    );

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cs"),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                "{}\n\n{}",
                include_str!("../shader/ca.wgsl"),
                include_str!("../shader/octree.wgsl")
            )
            .into(),
        ),
    });
    let pipe_modes = [
        make_compute_pipeline(&device, &bgl_compute, &shader, "cs_mode0"),
        make_compute_pipeline(&device, &bgl_compute, &shader, "cs_mode1"),
        make_compute_pipeline(&device, &bgl_compute, &shader, "cs_mode2"),
    ];

    let (pipe_present, bgl_present) = make_present_pipeline(&device, format);
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let mut bind_present = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("present_bg"),
        layout: &bgl_present,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&ray_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });

    // --- 6. Event Loop ---
    let mut pos = Vec3::new(
        gpu_svo.padded_size as f32 * 0.5,
        gpu_svo.padded_size as f32 * 0.8,
        -(gpu_svo.padded_size as f32) * 0.8,
    );
    let mut yaw = 0.0f32;
    let mut pitch = 0.3f32;
    let mut mode = 0;
    upload_cam(
        &queue,
        &buf_cam,
        pos,
        yaw,
        pitch,
        gpu_svo.padded_size as f32,
        config.width as f32 / config.height as f32,
        mode,
    );

    let mut keys = HashSet::new();
    let mut mouse_captured = true;
    let _ = set_mouse_capture(window.as_ref(), true);

    let mut last_frame = Instant::now();
    let mut sim_paused_ui = !sim_enabled;
    let mut current_tps = 5;

    event_loop
        .run(move |event, elwt| {
            match event {
                Event::WindowEvent { event, .. } => match event {
                    WindowEvent::CloseRequested => {
                        let _ = tx_cmd.send(SimCommand::Stop);
                        elwt.exit();
                    }
                    WindowEvent::Resized(size) => {
                        if size.width > 0 && size.height > 0 {
                            config.width = size.width;
                            config.height = size.height;
                            surface.configure(&device, &config);
                            let (_, v) = create_ray_tex(&device, size.width, size.height);
                            ray_view = v;
                            queue.write_buffer(
                                &buf_screen,
                                0,
                                bytemuck::cast_slice(&[ScreenUbo {
                                    resolution: [size.width, size.height],
                                    _pad: [0, 0],
                                }]),
                            );

                            // Recreate Bindings
                            bind_compute = create_compute_bind_group(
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
                                &ray_view,
                            );

                            bind_present = device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("p"),
                                layout: &bgl_present,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: wgpu::BindingResource::TextureView(&ray_view),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: wgpu::BindingResource::Sampler(&sampler),
                                    },
                                ],
                            });
                        }
                    }
                    WindowEvent::RedrawRequested => {
                        // 1. Check for new SVO Frame
                        let mut latest = None;
                        while let Ok(frame) = rx_data.try_recv() {
                            latest = Some(frame);
                        }

                        if let Some(data) = latest {
                            let r1 = buf_nodes.upload(
                                &device,
                                &queue,
                                bytemuck::cast_slice(&data.nodes),
                            );
                            let c_slice = if data.children.is_empty() {
                                &[0u8; 4]
                            } else {
                                bytemuck::cast_slice(&data.children)
                            };
                            let r2 = buf_children.upload(&device, &queue, c_slice);

                            if r1 || r2 {
                                bind_compute = create_compute_bind_group(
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
                                    &ray_view,
                                );
                            }

                            queue.write_buffer(
                                &buf_world,
                                0,
                                bytemuck::cast_slice(&[WorldUbo {
                                    root_size: data.padded_size as f32,
                                    root_index: data.root_index,
                                    node_count: data.nodes.len() as u32,
                                    child_count: data.children.len() as u32,
                                }]),
                            );
                        }

                        // 2. Movement
                        let dt = last_frame.elapsed().as_secs_f32();
                        last_frame = Instant::now();

                        let dir = Vec3::new(
                            pitch.cos() * yaw.sin(),
                            pitch.sin(),
                            pitch.cos() * yaw.cos(),
                        )
                        .normalize();
                        let right = dir.cross(Vec3::Y).normalize();
                        let speed = if keys.contains(&KeyCode::ControlLeft) {
                            500.0
                        } else {
                            100.0
                        } * dt;

                        if keys.contains(&KeyCode::KeyW) {
                            pos += dir * speed;
                        }
                        if keys.contains(&KeyCode::KeyS) {
                            pos -= dir * speed;
                        }
                        if keys.contains(&KeyCode::KeyA) {
                            pos -= right * speed;
                        }
                        if keys.contains(&KeyCode::KeyD) {
                            pos += right * speed;
                        }
                        if keys.contains(&KeyCode::Space) {
                            pos += Vec3::Y * speed;
                        }
                        if keys.contains(&KeyCode::ShiftLeft) {
                            pos -= Vec3::Y * speed;
                        }

                        let mut sun_dirty = false;
                        if keys.contains(&KeyCode::KeyZ) {
                            sun_az -= dt;
                            sun_dirty = true;
                        }
                        if keys.contains(&KeyCode::KeyX) {
                            sun_az += dt;
                            sun_dirty = true;
                        }
                        if sun_dirty {
                            queue.write_buffer(
                                &buf_light,
                                0,
                                bytemuck::cast_slice(&[get_sun(sun_az, sun_el)]),
                            );
                        }

                        upload_cam(
                            &queue,
                            &buf_cam,
                            pos,
                            yaw,
                            pitch,
                            gpu_svo.padded_size as f32,
                            config.width as f32 / config.height as f32,
                            mode,
                        );

                        // 3. Render
                        if let Ok(frame) = surface.get_current_texture() {
                            let view = frame
                                .texture
                                .create_view(&wgpu::TextureViewDescriptor::default());
                            let mut enc = device
                                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());

                            {
                                let mut pass =
                                    enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                                pass.set_pipeline(&pipe_modes[mode as usize]);
                                pass.set_bind_group(0, &bind_compute, &[]);
                                pass.dispatch_workgroups(
                                    (config.width + 7) / 8,
                                    (config.height + 7) / 8,
                                    1,
                                );
                            }

                            {
                                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some("present"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        view: &view,
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                            store: StoreOp::Store,
                                        },
                                    })],
                                    depth_stencil_attachment: None,
                                    occlusion_query_set: None,
                                    timestamp_writes: None,
                                });
                                pass.set_pipeline(&pipe_present);
                                pass.set_bind_group(0, &bind_present, &[]);
                                pass.draw(0..3, 0..1);
                            }
                            queue.submit(Some(enc.finish()));
                            frame.present();
                        }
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
                        keys.insert(k);
                        match k {
                            KeyCode::KeyP => {
                                sim_paused_ui = !sim_paused_ui;
                                let _ = tx_cmd.send(SimCommand::SetPaused(sim_paused_ui));
                                println!("Simulation Paused: {}", sim_paused_ui);
                            }
                            KeyCode::BracketLeft => {
                                current_tps = (current_tps - 1).max(1);
                                let _ = tx_cmd.send(SimCommand::SetTps(current_tps));
                                println!("TPS: {}", current_tps);
                            }
                            KeyCode::BracketRight => {
                                current_tps = (current_tps + 1).min(240);
                                let _ = tx_cmd.send(SimCommand::SetTps(current_tps));
                                println!("TPS: {}", current_tps);
                            }
                            KeyCode::KeyM => {
                                mode = (mode + 1) % 3;
                            }
                            KeyCode::KeyQ | KeyCode::Escape => elwt.exit(),
                            KeyCode::F1 => {
                                mouse_captured = !mouse_captured;
                                let _ = set_mouse_capture(window.as_ref(), mouse_captured);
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
                        keys.remove(&k);
                    }
                    _ => {}
                },
                Event::DeviceEvent {
                    event: DeviceEvent::MouseMotion { delta },
                    ..
                } => {
                    if mouse_captured {
                        yaw -= delta.0 as f32 * 0.002;
                        pitch -= delta.1 as f32 * 0.002;
                        pitch = pitch.clamp(-1.5, 1.5);
                    }
                }
                Event::AboutToWait => window.request_redraw(),
                _ => {}
            }
        })
        .unwrap();
}
