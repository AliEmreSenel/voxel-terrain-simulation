// ==================================================================================
//                                    RENDERER
// ==================================================================================

use std::sync::Arc;

use glam::Vec3;
use svo_gpu::ca::ca16;
use wgpu::{util::DeviceExt, Backends, InstanceDescriptor, InstanceFlags, StoreOp};
use winit::window::Window;

use crate::gpu::{
    buffers::{
        CameraUbo, GpuSvo, LightingUbo, PostUbo, ResizeableBuffer, ScreenUbo, WorldUbo,
        RAY_TEX_FORMAT,
    },
    utils::{
        create_compute_bg, create_present_bg, create_ray_tex, make_compute_pipeline,
        make_present_pipeline, upload_cam,
    },
};

pub struct Renderer {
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
    pub async fn new(window: Arc<Window>, width: u32, height: u32, gpu_svo: &GpuSvo) -> Self {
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

        let buf_palette = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("palette"),
            contents: bytemuck::cast_slice(&ca16::PALETTE),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let sun_az = 0.85f32;
        let sun_el = 0.35f32;
        let buf_light = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("light"),
            contents: bytemuck::cast_slice(&[LightingUbo::new(sun_az, sun_el)]),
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
            include_str!("shaders/ca.wgsl"),
            include_str!("shaders/octree.wgsl")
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

    pub fn resize(&mut self, width: u32, height: u32) {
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

    pub fn update_svo(&mut self, svo: &GpuSvo) {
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

    pub fn update_camera(&self, pos: Vec3, yaw: f32, pitch: f32, mode: u32) {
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

    pub fn update_sun(&mut self) {
        self.queue.write_buffer(
            &self.buf_light,
            0,
            bytemuck::cast_slice(&[LightingUbo::new(self.sun_az, self.sun_el)]),
        );
    }

    pub fn render(
        &mut self,
        mode: u32,
        draw_ui: impl FnOnce(&wgpu::Device, &wgpu::Queue, wgpu::RenderPass),
    ) -> Result<(), wgpu::SurfaceError> {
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
            // 2. Draw the UI on top (Execute the callback)
            draw_ui(&self.device, &self.queue, rpass);
        }

        self.queue.submit(Some(enc.finish()));
        frame.present();
        Ok(())
    }
}

// Add getters so App can access Device/Queue for Egui setup
impl Renderer {
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
    pub fn config(&self) -> &wgpu::SurfaceConfiguration {
        &self.config
    }
}
