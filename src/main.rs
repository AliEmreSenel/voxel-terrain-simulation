mod ca;
mod svo;

use clap::Parser;
use glam::{Mat4, Vec3, Vec4};
use indicatif::{ProgressBar, ProgressStyle};
use pollster::block_on;
use std::{
    collections::HashSet,
    sync::Arc,
    time::{Duration, Instant},
};
use wgpu::{util::DeviceExt, StoreOp};
use winit::{
    dpi::LogicalSize,
    event::*,
    event_loop::{ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, WindowBuilder},
};

use crate::svo::build_svo_par;
use svo::{BuildProgress, GpuSvo, PerlinWorld};

#[derive(Parser, Debug)]
#[command(
    name = "svo_gpu",
    about = "Sparse Voxel Octree builder + GPU raycaster (wgpu, compute)"
)]
struct Cli {
    /// Logical world size N (padded to next pow2 internally)
    #[arg(value_name = "SIZE", default_value_t = 10_000)]
    size: u32,

    /// Perlin params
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

    /// Progress output while building
    #[arg(long, default_value_t = false)]
    quiet: bool,
    #[arg(long, default_value_t = 100)]
    progress_ms: u64,

    /// Window size
    #[arg(long, default_value_t = 1280)]
    width: u32,
    #[arg(long, default_value_t = 720)]
    height: u32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct CameraUbo {
    inv_view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 3], // xyz + pad
    render_mode: u32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct WorldUbo {
    root_size: f32,
    root_index: u32,
    node_count: u32,
    child_count: u32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct LightingUbo {
    sun_dir: [f32; 4],           // xyz = direction (normalized)
    sun_col_intensity: [f32; 4], // rgb = color, a = intensity
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct PostUbo {
    // fog_color = rgb, a unused
    fog_color: [f32; 4],
    // x=fog_density, y=fog_start, z=exposure, w=gamma (set 1.0 if target is sRGB)
    params0: [f32; 4],
    // x=fog_max_distance, y=vignette_strength [0..1], z/w reserved
    params1: [f32; 4],
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct ScreenUbo {
    resolution: [u32; 2],
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Palette {
    color: [f32; 4],
}

unsafe impl bytemuck::Zeroable for CameraUbo {}
unsafe impl bytemuck::Pod for CameraUbo {}
unsafe impl bytemuck::Zeroable for WorldUbo {}
unsafe impl bytemuck::Pod for WorldUbo {}
unsafe impl bytemuck::Zeroable for LightingUbo {}
unsafe impl bytemuck::Pod for LightingUbo {}
unsafe impl bytemuck::Zeroable for PostUbo {}
unsafe impl bytemuck::Pod for PostUbo {}
unsafe impl bytemuck::Zeroable for ScreenUbo {}
unsafe impl bytemuck::Pod for ScreenUbo {}
unsafe impl bytemuck::Zeroable for Palette {}
unsafe impl bytemuck::Pod for Palette {}

// Storage texture format for ray result
const RAY_TEX_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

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

fn make_present_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
) -> (
    wgpu::ShaderModule,
    wgpu::RenderPipeline,
    wgpu::BindGroupLayout,
) {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("present_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../shader/present.wgsl").into()),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("present_bgl"),
        entries: &[
            // ray texture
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
            // sampler
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("present_pipeline_layout"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("present_pipeline"),
        layout: Some(&pipeline_layout),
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

    (shader, pipeline, bgl)
}

fn make_compute_pipeline(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("compute_pipeline_layout"),
        bind_group_layouts: &[bgl],
        push_constant_ranges: &[],
    });

    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: Some(&layout),
        module,
        entry_point,
    })
}

fn upload_cam(
    queue: &wgpu::Queue,
    cam_buf: &wgpu::Buffer,
    cam_pos: Vec3,
    yaw: f32,
    pitch: f32,
    root_size: f32,
    aspect: f32,
    render_mode: u32,
) {
    let dir = Vec3::new(
        pitch.cos() * yaw.sin(),
        pitch.sin(),
        pitch.cos() * yaw.cos(),
    )
    .normalize();
    let up = Vec3::Y;
    let view = Mat4::look_at_rh(cam_pos, cam_pos + dir, up);
    let proj = Mat4::perspective_rh_gl(60f32.to_radians(), aspect, 1.0, root_size * 4.0);
    let inv_vp = (proj * view).inverse();
    let ubo = CameraUbo {
        inv_view_proj: inv_vp.to_cols_array_2d(),
        cam_pos: [cam_pos.x, cam_pos.y, cam_pos.z],
        render_mode,
    };
    queue.write_buffer(cam_buf, 0, bytemuck::cast_slice(&[ubo]));
}

fn sun_dir_from_angles(azimuth: f32, elevation: f32) -> Vec3 {
    // Coordinate convention matching your camera dir:
    // azimuth=0   -> +Z
    // azimuth=+90 -> +X
    // elevation=0 -> horizon, elevation=+90 -> +Y
    let (sa, ca) = azimuth.sin_cos();
    let (se, ce) = elevation.sin_cos();
    Vec3::new(sa * ce, se, ca * ce).normalize()
}
fn upload_lighting(
    queue: &wgpu::Queue,
    light_buf: &wgpu::Buffer,
    sun_dir: Vec3,
    sun_color: [f32; 4],
) {
    let dir = sun_dir.normalize();
    let ubo = LightingUbo {
        sun_dir: [dir.x, dir.y, dir.z, 0.0],
        sun_col_intensity: sun_color,
    };
    queue.write_buffer(light_buf, 0, bytemuck::cast_slice(&[ubo]));
}

fn set_mouse_capture(window: &winit::window::Window, capture: bool) -> bool {
    if capture {
        let ok = window
            .set_cursor_grab(CursorGrabMode::Locked)
            .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined))
            .is_ok();
        window.set_cursor_visible(false);
        ok
    } else {
        let _ = window.set_cursor_grab(CursorGrabMode::None);
        window.set_cursor_visible(true);
        true
    }
}

fn main() {
    let cli = Cli::parse();

    // ---------- build SVO (CPU) ----------
    let spinner = if cli.quiet {
        None
    } else {
        let b = ProgressBar::new_spinner();
        b.set_style(
            ProgressStyle::with_template("{spinner} {msg}")
                .unwrap()
                .tick_chars("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏ "),
        );
        b.set_message("Building SVO …");
        b.enable_steady_tick(Duration::from_millis(80));
        Some(b)
    };

    let mut prog = BuildProgress::new(!cli.quiet, cli.progress_ms);
    let world = PerlinWorld::new(
        cli.size,
        cli.seed,
        cli.terrain_scale,
        cli.height_fraction,
        cli.cave_scale,
        cli.cave_threshold,
    );
    let t0 = Instant::now();
    let svo = build_svo_par(&world, cli.size, &mut prog);
    let leafs = svo.nodes.iter().filter(|n| n.tag == 1).count();
    let internals = svo.nodes.iter().filter(|n| n.tag == 2).count();
    eprintln!(
        "SVO sanity: leaves={}, internals={}, nodes={}, children={}",
        leafs,
        internals,
        svo.nodes.len(),
        svo.children.len()
    );

    if let Some(root) = svo.root {
        let r = &svo.nodes[root as usize];
        eprintln!(
            "Root: tag={} mask=0b{:08b} first_child={} (children total={})",
            r.tag,
            r.child_mask,
            r.first_child,
            svo.children.len()
        );
    }

    if let Some(b) = &spinner {
        b.finish_with_message(format!(
            "SVO ready in {:.2?} | nodes={} child_ptrs={}",
            t0.elapsed(),
            svo.nodes.len(),
            svo.children.len()
        ));
    }

    if svo.root.is_none() {
        eprintln!("World is completely empty. Nothing to render.");
    }

    let gpu_svo: GpuSvo = (&svo).into();

    // ---------- GPU init ----------
    let event_loop = EventLoop::new().unwrap();
    let window_obj = WindowBuilder::new()
        .with_title("SVO GPU Raycaster (wgpu, compute)")
        .with_inner_size(LogicalSize::new(cli.width, cli.height))
        .build(&event_loop)
        .unwrap();
    let window = Arc::new(window_obj);

    let instance = wgpu::Instance::default();
    let surface = instance.create_surface(window.as_ref()).unwrap();

    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: Some(&surface),
    }))
    .expect("No suitable GPU adapters found");

    let adapter_limits = adapter.limits();
    let mut required_limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits);
    required_limits.max_buffer_size = 1024 * 1024 * 1024 * 2 - 1;
    required_limits.max_storage_buffer_binding_size = 1024 * 1024 * 1024 * 2;
    eprintln!(
        "GPU limits: max_buffer_size={} MB, max_storage_buffer_binding_size={} MB",
        required_limits.max_buffer_size / (1024 * 1024) as u64,
        (required_limits.max_storage_buffer_binding_size as u64) / (1024 * 1024)
    );

    let (device, queue_raw) = block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("device"),
            required_features: wgpu::Features::default(),
            required_limits: required_limits.clone(),
        },
        None,
    ))
    .expect("request_device failed");
    let queue = Arc::new(queue_raw);

    let nodes_bytes = (gpu_svo.nodes.len() * std::mem::size_of::<svo::GpuNode>()) as u64;
    let children_bytes = (gpu_svo.children.len() * std::mem::size_of::<u32>()) as u64;

    let eff_limit = required_limits
        .max_buffer_size
        .min(required_limits.max_storage_buffer_binding_size as u64);

    if nodes_bytes > eff_limit || children_bytes > eff_limit {
        eprintln!(
            "SVO too large for a single storage buffer on this GPU.\n  nodes:    {:.2} MiB ({} items)\n  children: {:.2} MiB ({} items)\n  per-buffer limit here: {:.2} MiB",
            nodes_bytes as f64 / (1024.0*1024.0),
            gpu_svo.nodes.len(),
            children_bytes as f64 / (1024.0*1024.0),
            gpu_svo.children.len(),
            eff_limit as f64 / (1024.0*1024.0)
        );
        eprintln!("Try a smaller world or implement buffer paging.");
        std::process::exit(1);
    }

    let surface_caps = surface.get_capabilities(&adapter);
    let format = surface_caps
        .formats
        .iter()
        .find(|f| f.is_srgb())
        .copied()
        .unwrap_or(surface_caps.formats[0]);

    let mut config = wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        width: cli.width,
        height: cli.height,
        present_mode: wgpu::PresentMode::AutoVsync,
        alpha_mode: surface_caps.alpha_modes[0],
        view_formats: vec![],
        desired_maximum_frame_latency: 1,
    };
    surface.configure(&device, &config);

    // Storage texture for ray result
    let (mut ray_tex, mut ray_view) = create_ray_tex(&device, config.width, config.height);

    // UBOs and SSBOs
    let cam_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cam_ubo"),
        size: std::mem::size_of::<CameraUbo>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let world_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("world_ubo"),
        contents: bytemuck::cast_slice(&[WorldUbo {
            root_size: gpu_svo.padded_size as f32,
            root_index: gpu_svo.root_index,
            node_count: gpu_svo.nodes.len() as u32,
            child_count: gpu_svo.children.len() as u32,
        }]),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });

    let mut sun_azimuth: f32 = 0.85; // radians
    let mut sun_elevation: f32 = 0.35; // radians
    let default_sun_azimuth = sun_azimuth;
    let default_sun_elevation = sun_elevation;

    let sun_color = [1.0, 0.97, 0.90, 1.0]; // rgb + intensity in .w (pick what looks good)
    let sun_dir = sun_dir_from_angles(sun_azimuth, sun_elevation);

    let lighting_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("lighting_ubo"),
        contents: bytemuck::cast_slice(&[LightingUbo {
            sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, 0.0],
            sun_col_intensity: sun_color,
        }]),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });

    let nodes_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("nodes"),
        contents: bytemuck::cast_slice(&gpu_svo.nodes),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });

    let children_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("children"),
        contents: bytemuck::cast_slice(&gpu_svo.children),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });

    let palette: Vec<Palette> = vec![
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
            color: [0.0, 0.3, 1.0, 0.5],
        },
    ];

    let palette_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("palette"),
        contents: bytemuck::cast_slice(&palette),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });

    let post_defaults = PostUbo {
        fog_color: [0.80, 0.90, 1.00, 1.0],
        params0: [0.0004, 1000.0, 1.5, 1.0],
        params1: [200_000.0, 0.20, 0.002, 1.0],
    };

    let post_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("post_ubo"),
        contents: bytemuck::cast_slice(&[post_defaults]),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });

    let screen_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("screen_ubo"),
        size: std::mem::size_of::<ScreenUbo>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    queue.write_buffer(
        &screen_buf,
        0,
        bytemuck::cast_slice(&[ScreenUbo {
            resolution: [config.width, config.height],
            _pad: [0, 0],
        }]),
    );

    // Compute bind group layout (camera/world/nodes/children/palette/light/post/screen/output)
    let compute_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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

    let mut compute_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("compute_bind"),
        layout: &compute_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: cam_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: world_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: nodes_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: children_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: palette_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: lighting_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: post_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: screen_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(&ray_view),
            },
        ],
    });

    // Compute pipelines: one per render mode
    let wgsl_src = format!(
        "{}\n\n{}\n",
        include_str!("../shader/ca.wgsl"),
        include_str!("../shader/octree.wgsl"),
    );

    let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("octree_compute_shader"),
        source: wgpu::ShaderSource::Wgsl(wgsl_src.into()),
    });
    let compute_pipeline_mode0 =
        make_compute_pipeline(&device, &compute_bgl, &compute_shader, "cs_mode0");
    let compute_pipeline_mode1 =
        make_compute_pipeline(&device, &compute_bgl, &compute_shader, "cs_mode1");
    let compute_pipeline_mode2 =
        make_compute_pipeline(&device, &compute_bgl, &compute_shader, "cs_mode2");

    // Present pipeline
    let (_present_shader, present_pipeline, present_bgl) = make_present_pipeline(&device, format);

    let ray_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("ray_sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    });

    let mut present_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("present_bind"),
        layout: &present_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&ray_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&ray_sampler),
            },
        ],
    });

    // Camera
    let mut cam_pos = Vec3::new(
        gpu_svo.padded_size as f32 * 0.5,
        gpu_svo.padded_size as f32 * 0.7,
        -(gpu_svo.padded_size as f32) * 0.8,
    );
    let mut yaw: f32 = 0.0;
    let mut pitch: f32 = 0.3;
    let mut render_mode: u32 = 0;

    upload_cam(
        queue.as_ref(),
        &cam_buf,
        cam_pos,
        yaw,
        pitch,
        gpu_svo.padded_size as f32,
        config.width as f32 / config.height as f32,
        render_mode,
    );

    // Input
    let mut keys: HashSet<KeyCode> = HashSet::new();
    let mut key_just_pressed: HashSet<KeyCode> = HashSet::new();

    // timing
    let mut last_frame = Instant::now();

    let window_c = window.clone();
    let queue_c = queue.clone();

    // Mouse capture state
    let mut mouse_captured = true;
    let _ = set_mouse_capture(window_c.as_ref(), true);
    let mouse_sensitivity: f32 = 0.0025;

    event_loop
        .run(move |event, elwt| {
            match event {
                Event::DeviceEvent {
                    event: DeviceEvent::MouseMotion { delta },
                    ..
                } => {
                    if mouse_captured {
                        yaw -= (delta.0 as f32) * mouse_sensitivity;
                        pitch -= (delta.1 as f32) * mouse_sensitivity;
                        pitch = pitch.clamp(-1.5, 1.5);
                        upload_cam(
                            queue_c.as_ref(),
                            &cam_buf,
                            cam_pos,
                            yaw,
                            pitch,
                            gpu_svo.padded_size as f32,
                            config.width as f32 / config.height as f32,
                            render_mode,
                        );
                        window_c.request_redraw();
                    }
                }
                Event::WindowEvent { event, .. } => match event {
                    WindowEvent::CloseRequested => elwt.exit(),
                    WindowEvent::Resized(size) => {
                        if size.width > 0 && size.height > 0 {
                            config.width = size.width;
                            config.height = size.height;
                            surface.configure(&device, &config);

                            // recreate ray texture and dependent bind groups
                            let (new_tex, new_view) =
                                create_ray_tex(&device, config.width, config.height);
                            ray_tex = new_tex;
                            ray_view = new_view;

                            compute_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("compute_bind"),
                                layout: &compute_bgl,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: cam_buf.as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: world_buf.as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 2,
                                        resource: nodes_buf.as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 3,
                                        resource: children_buf.as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 4,
                                        resource: palette_buf.as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 5,
                                        resource: lighting_buf.as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 6,
                                        resource: post_buf.as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 7,
                                        resource: screen_buf.as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 8,
                                        resource: wgpu::BindingResource::TextureView(&ray_view),
                                    },
                                ],
                            });

                            present_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("present_bind"),
                                layout: &present_bgl,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: wgpu::BindingResource::TextureView(&ray_view),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: wgpu::BindingResource::Sampler(&ray_sampler),
                                    },
                                ],
                            });

                            queue_c.write_buffer(
                                &screen_buf,
                                0,
                                bytemuck::cast_slice(&[ScreenUbo {
                                    resolution: [config.width, config.height],
                                    _pad: [0, 0],
                                }]),
                            );

                            upload_cam(
                                queue_c.as_ref(),
                                &cam_buf,
                                cam_pos,
                                yaw,
                                pitch,
                                gpu_svo.padded_size as f32,
                                config.width as f32 / config.height as f32,
                                render_mode,
                            );
                            window_c.request_redraw();
                        }
                    }
                    WindowEvent::Focused(f) => {
                        if f && mouse_captured {
                            let _ = set_mouse_capture(window_c.as_ref(), true);
                        }
                    }
                    WindowEvent::KeyboardInput {
                        event:
                            KeyEvent {
                                state,
                                physical_key,
                                ..
                            },
                        ..
                    } => {
                        let pressed = state == ElementState::Pressed;
                        if let PhysicalKey::Code(code) = physical_key {
                            if pressed {
                                match code {
                                    KeyCode::F1 | KeyCode::KeyP => {
                                        mouse_captured = !mouse_captured;
                                        let _ =
                                            set_mouse_capture(window_c.as_ref(), mouse_captured);
                                    }
                                    KeyCode::KeyQ => {
                                        elwt.exit();
                                    }
                                    _ => {
                                        keys.insert(code);
                                        key_just_pressed.insert(code);
                                    }
                                }
                            } else {
                                keys.remove(&code);
                            }

                            if let KeyCode::Escape = code {
                                elwt.exit();
                            }
                        }
                    }
                    WindowEvent::RedrawRequested => {
                        let now = Instant::now();
                        let dt = (now - last_frame).as_secs_f32().max(0.0001);
                        last_frame = now;

                        let dir = Vec3::new(
                            pitch.cos() * yaw.sin(),
                            pitch.sin(),
                            pitch.cos() * yaw.cos(),
                        )
                        .normalize();
                        let right = dir.cross(Vec3::Y).normalize();
                        let up = Vec3::Y;
                        let mut speed = 100.0 * dt;

                        use winit::keyboard::KeyCode::*;
                        if keys.contains(&ControlLeft) {
                            speed *= 5.0;
                        }
                        if keys.contains(&KeyW) {
                            cam_pos += dir * speed;
                        }
                        if keys.contains(&KeyS) {
                            cam_pos -= dir * speed;
                        }
                        if keys.contains(&KeyA) {
                            cam_pos -= right * speed;
                        }
                        if keys.contains(&KeyD) {
                            cam_pos += right * speed;
                        }
                        if keys.contains(&ShiftLeft) {
                            cam_pos -= up * speed;
                        }
                        if keys.contains(&Space) {
                            cam_pos += up * speed;
                        }

                        let mut sun_dirty = false;
                        let sun_speed = 0.8 * dt; // radians/sec-ish feel

                        // Z/X: rotate around Y (azimuth)
                        if keys.contains(&KeyZ) {
                            sun_azimuth -= sun_speed;
                            sun_dirty = true;
                        }
                        if keys.contains(&KeyX) {
                            sun_azimuth += sun_speed;
                            sun_dirty = true;
                        }

                        // C: tilt elevation up; hold Ctrl for down (choose any modifier you like)
                        if keys.contains(&KeyC) {
                            if keys.contains(&ControlLeft) {
                                sun_elevation -= sun_speed;
                            } else {
                                sun_elevation += sun_speed;
                            }
                            // clamp to avoid flipping through zenith; allow negative if you want “night”
                            sun_elevation = sun_elevation.clamp(-1.3, 1.3);
                            sun_dirty = true;
                        }

                        // Optional: reset with R
                        if key_just_pressed.contains(&KeyR) {
                            sun_azimuth = default_sun_azimuth;
                            sun_elevation = default_sun_elevation;
                            sun_dirty = true;
                        }

                        if sun_dirty {
                            let d = sun_dir_from_angles(sun_azimuth, sun_elevation);
                            upload_lighting(queue_c.as_ref(), &lighting_buf, d, sun_color);
                        }

                        if key_just_pressed.contains(&KeyM) {
                            render_mode = (render_mode + 1) % 3;
                        }

                        upload_cam(
                            queue_c.as_ref(),
                            &cam_buf,
                            cam_pos,
                            yaw,
                            pitch,
                            gpu_svo.padded_size as f32,
                            config.width as f32 / config.height as f32,
                            render_mode,
                        );

                        let frame = match surface.get_current_texture() {
                            Ok(f) => f,
                            Err(_) => {
                                surface.configure(&device, &config);
                                surface
                                    .get_current_texture()
                                    .expect("Failed to acquire next swap chain texture")
                            }
                        };
                        let view = frame
                            .texture
                            .create_view(&wgpu::TextureViewDescriptor::default());
                        let mut encoder =
                            device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("encoder"),
                            });

                        // 1) Compute ray image
                        {
                            let mut cpass =
                                encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("ray_compute"),
                                    timestamp_writes: None,
                                });

                            let pipeline = match render_mode {
                                0 => &compute_pipeline_mode0,
                                1 => &compute_pipeline_mode1,
                                _ => &compute_pipeline_mode2,
                            };

                            cpass.set_pipeline(pipeline);
                            cpass.set_bind_group(0, &compute_bind, &[]);

                            let w = (config.width + 7) / 8;
                            let h = (config.height + 7) / 8;
                            cpass.dispatch_workgroups(w, h, 1);
                        }

                        // 2) Present to swapchain
                        {
                            let mut rpass =
                                encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some("present"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        view: &view,
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                                r: 0.02,
                                                g: 0.02,
                                                b: 0.03,
                                                a: 1.0,
                                            }),
                                            store: StoreOp::Store,
                                        },
                                    })],
                                    depth_stencil_attachment: None,
                                    occlusion_query_set: None,
                                    timestamp_writes: None,
                                });

                            rpass.set_pipeline(&present_pipeline);
                            rpass.set_bind_group(0, &present_bind, &[]);
                            rpass.draw(0..3, 0..1);
                        }

                        queue_c.submit(Some(encoder.finish()));
                        frame.present();
                        key_just_pressed.clear();
                    }
                    _ => {}
                },
                Event::AboutToWait => {
                    window_c.request_redraw();
                }
                _ => {}
            }

            elwt.set_control_flow(ControlFlow::Wait);
        })
        .unwrap();
}
