mod svo;

use clap::Parser;
use glam::{Mat4, Vec3};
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

use svo::{BuildProgress, GpuSvo, PerlinWorld};

use crate::svo::build_svo_par;

#[derive(Parser, Debug)]
#[command(
    name = "svo_gpu",
    about = "Sparse Voxel Octree builder + GPU raycaster (wgpu)"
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
unsafe impl bytemuck::Zeroable for PostUbo {}
unsafe impl bytemuck::Pod for PostUbo {}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Palette {
    color: [f32; 4], // xyz = direction (normalized)
}
fn make_fullscreen_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
) -> (
    wgpu::ShaderModule,
    wgpu::RenderPipeline,
    wgpu::BindGroupLayout,
) {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("octree_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../shader/octree.wgsl").into()),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bgl"),
        entries: &[
            // camera
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // world
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // nodes storage
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // children storage
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // Material Palette
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // NEW: lighting
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pipeline_layout"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("fullscreen_pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: "vs_fullscreen",
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: "fs_ray_octree",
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
        render_mode: render_mode,
    };
    queue.write_buffer(cam_buf, 0, bytemuck::cast_slice(&[ubo]));
}

fn set_mouse_capture(window: &winit::window::Window, capture: bool) -> bool {
    if capture {
        // Try Locked; if not supported (e.g., on some Wayland setups), fall back to Confined.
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

    /* ---------- build SVO (CPU) ---------- */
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

    // GPU pack
    let gpu_svo: GpuSvo = (&svo).into();

    /* ---------- GPU init ---------- */
    let event_loop = EventLoop::new().unwrap();
    let window_obj = WindowBuilder::new()
        .with_title("SVO GPU Raycaster (wgpu)")
        .with_inner_size(LogicalSize::new(cli.width, cli.height))
        .build(&event_loop)
        .unwrap();
    let window = Arc::new(window_obj);

    let instance = wgpu::Instance::default();
    // Keep Arc<Window> alive as long as the surface
    let surface = instance.create_surface(window.as_ref()).unwrap();

    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: Some(&surface),
    }))
    .expect("No suitable GPU adapters found");

    // >>>>>>> IMPORTANT: request the adapter's full limits (not the 256 MiB defaults)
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

    // Check our buffer sizes vs effective limits before creating them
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
        eprintln!("Try a smaller world (e.g. lower --size / more uniformity) or implement buffer paging (split nodes/children into multiple buffers and select pages in WGSL).");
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

    let (_shader, pipeline, bgl) = make_fullscreen_pipeline(&device, format);

    // GPU buffers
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
    let sun_dir = Vec3::new(0.8, 0.4, 0.8).normalize(); // tweak to taste
    let sun_color = [1.0, 0.97, 0.90, 1.0]; // warm + intensity in .w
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
        fog_color: [0.80, 0.90, 1.00, 1.0],    // slightly bluish haze
        params0: [0.0004, 1000.0, 1.5, 1.0],   // density, start, exposure, gamma
        params1: [200000.0, 0.20, 0.002, 1.0], // max dist, vignette, -, -
    };
    let post_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("post_ubo"),
        contents: bytemuck::cast_slice(&[post_defaults]),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });

    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bind"),
        layout: &bgl,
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

    // initial upload
    upload_cam(
        queue.as_ref(),
        &cam_buf,
        cam_pos,
        yaw,
        pitch,
        gpu_svo.padded_size as f32,
        config.width as f32 / config.height as f32,
        0,
    );

    // Input
    let mut keys: HashSet<KeyCode> = HashSet::new();
    let mut key_just_pressed: HashSet<KeyCode> = HashSet::new();

    // timing
    let mut last_frame = Instant::now();

    // clones to move into the event loop
    let window_c = window.clone();
    let queue_c = queue.clone();

    // Mouse capture state
    let mut mouse_captured = true;
    let _ = set_mouse_capture(window_c.as_ref(), true);
    // Optional: small dead zone/sensitivity
    let mouse_sensitivity: f32 = 0.0025;
    let mut render_mode = 0;

    event_loop
        .run(move |event, elwt| {
            match event {
                // Raw mouse delta when captured
                Event::DeviceEvent {
                    event: DeviceEvent::MouseMotion { delta },
                    ..
                } => {
                    if mouse_captured {
                        // delta: (dx, dy) in logical pixels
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
                        // Reapply capture on refocus if it was on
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
                                    // Toggle mouse capture with F1 or P
                                    KeyCode::F1 | KeyCode::KeyP => {
                                        mouse_captured = !mouse_captured;
                                        let _ =
                                            set_mouse_capture(window_c.as_ref(), mouse_captured);
                                    }
                                    // q closes the window
                                    KeyCode::KeyQ => {
                                        elwt.exit();
                                    }
                                    _ => {
                                        // normal key handling
                                        keys.insert(code);
                                        key_just_pressed.insert(code);
                                    }
                                }
                            } else {
                                // key released
                                keys.remove(&code);
                            }

                            // Escape still closes as well
                            if let KeyCode::Escape = code {
                                elwt.exit();
                            }
                        }
                    }
                    // draw on RedrawRequested
                    WindowEvent::RedrawRequested => {
                        // update timing
                        let now = Instant::now();
                        let dt = (now - last_frame).as_secs_f32().max(0.0001);
                        last_frame = now;

                        // move camera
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

                        // Render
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
                        {
                            let mut rpass =
                                encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some("render"),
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
                            rpass.set_pipeline(&pipeline);
                            rpass.set_bind_group(0, &bind, &[]);
                            rpass.draw(0..3, 0..1); // fullscreen triangle
                        }
                        queue_c.submit(Some(encoder.finish()));
                        frame.present();
                        key_just_pressed.clear();
                    }
                    _ => {}
                },
                // pump a new frame
                Event::AboutToWait => {
                    window_c.request_redraw();
                }
                _ => {}
            }
            // Wait is fine; we explicitly request redraws
            elwt.set_control_flow(ControlFlow::Wait);
        })
        .unwrap();
}

// bytemuck for UBO/SSBO casting
unsafe impl bytemuck::Zeroable for CameraUbo {}
unsafe impl bytemuck::Pod for CameraUbo {}
unsafe impl bytemuck::Zeroable for WorldUbo {}
unsafe impl bytemuck::Pod for WorldUbo {}
unsafe impl bytemuck::Zeroable for Palette {}
unsafe impl bytemuck::Pod for Palette {}
unsafe impl bytemuck::Zeroable for LightingUbo {}
unsafe impl bytemuck::Pod for LightingUbo {}
