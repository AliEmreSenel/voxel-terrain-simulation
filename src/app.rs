use std::{
    collections::{HashSet, VecDeque},
    sync::{mpsc, Arc},
    time::{Duration, Instant},
};

use egui_wgpu::{Renderer as EguiRenderer, RendererOptions, ScreenDescriptor};
use egui_winit::State as EguiWinitState;
use glam::Vec3;
use pollster::block_on;
use svo_gpu::ca::StepStats;
use wgpu::CommandEncoderDescriptor;
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::{DeviceEvent, ElementState, KeyEvent, WindowEvent},
    event_loop::ActiveEventLoop,
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, Window, WindowId},
};

use crate::{
    gpu::{buffers::GpuSvo, renderer::Renderer},
    SimCommand,
};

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

pub struct SvoApp {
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
    sun_auto: bool,
    gui: Option<Gui>,
}

struct Gui {
    context: egui::Context,
    state: EguiWinitState,
    renderer: EguiRenderer,
}
fn safe_scale_factor(window: &Window) -> f32 {
    let s = window.scale_factor() as f32;
    if s.is_finite() && s > 0.001 {
        s
    } else {
        1.0 // Default fallback
    }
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
            let context = egui::Context::default();

            // SANITIZATION 1: Use safe scale factor
            let pixels_per_point = safe_scale_factor(&window);

            let state = EguiWinitState::new(
                context.clone(),
                egui::ViewportId::ROOT,
                &window,
                Some(pixels_per_point),
                None,
                None,
            );
            let egui_renderer = EguiRenderer::new(
                renderer.device(),
                renderer.config().format,
                RendererOptions::default(),
            );

            self.gui = Some(Gui {
                context,
                state,
                renderer: egui_renderer,
            });
            // ------------------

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
        if let Some(gui) = &mut self.gui {
            if let Some(window) = &self.window {
                let _ = gui.state.on_window_event(window, &event);
            }
        }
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
                    KeyCode::KeyK => {
                        self.sun_auto = !self.sun_auto;
                    }
                    // Reset Simulation with 'R'
                    KeyCode::KeyR => {
                        let _ = self.tx_cmd.send(SimCommand::Reset);
                    }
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
                    _ => {
                        self.keys.insert(k);
                    }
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
    pub fn new(
        init_svo: Option<GpuSvo>,
        tx_cmd: mpsc::Sender<SimCommand>,
        rx_data: mpsc::Receiver<(GpuSvo, StepStats)>,
        width: u32,
        height: u32,
        start_pos: Vec3,
        sim_paused: bool,
    ) -> Self {
        let now = Instant::now();

        Self {
            // Communication
            init_svo,
            tx_cmd,
            rx_data,

            // Config
            width,
            height,

            // Runtime (Initialized as None, to be set later)
            window: None,
            renderer: None,

            // Camera / Input Defaults
            pos: start_pos, // Start slightly back on Z
            yaw: 0.0,       // Face "forward" (depending on your coordinate system)
            pitch: 0.3,
            mode: 0,
            keys: HashSet::new(),
            mouse_captured: true,

            // Simulation Defaults
            sim_paused,
            target_tps: 150.0,
            current_stats: StepStats::default(),

            // Timing Defaults
            last_frame: now,
            frame_times: VecDeque::new(), // Pre-allocate buffer for FPS calc
            start_time: now,
            last_stat_update: now,
            real_tps: 0.0,

            sun_auto: false,
            gui: None,
        }
    }

    fn update_and_render(&mut self, event_loop: &ActiveEventLoop) {
        // 0. Safety Check
        if self.renderer.is_none() || self.window.is_none() || self.gui.is_none() {
            return;
        }

        // Unpack Options carefully to avoid borrowing conflicts
        let window = self.window.as_ref().unwrap();
        let gui = self.gui.as_mut().unwrap();
        let renderer = self.renderer.as_mut().unwrap();

        // -----------------------------------------------------------------------
        // 1. Logic & Simulation Data
        // -----------------------------------------------------------------------
        let now = Instant::now();
        let dt = self.last_frame.elapsed().as_secs_f32();
        self.last_frame = now;

        // Continuous Sun Movement
        if self.sun_auto {
            renderer.sun_az += dt * 0.2; // Speed: 0.2 rads/sec
            renderer.update_sun();
        }

        // Process incoming simulation frames
        let mut latest_svo = None;
        while let Ok((frame, stats)) = self.rx_data.try_recv() {
            latest_svo = Some(frame);
            self.current_stats = stats;
            self.frame_times.push_back(now);
        }

        // Cleanup old FPS timestamps (keep last 10 seconds)
        while self
            .frame_times
            .front()
            .is_some_and(|&t| now.duration_since(t).as_secs_f32() > 10.0)
        {
            self.frame_times.pop_front();
        }

        // Upload new SVO if available
        if let Some(svo) = latest_svo {
            renderer.update_svo(&svo);
        }

        // -----------------------------------------------------------------------
        // 2. Input & Camera Movement
        // -----------------------------------------------------------------------
        // Only move camera if mouse is captured (game mode)
        if self.mouse_captured {
            let (dir_sin_y, dir_cos_y) = self.yaw.sin_cos();
            let (dir_sin_p, dir_cos_p) = self.pitch.sin_cos();
            let dir =
                Vec3::new(dir_cos_p * dir_sin_y, dir_sin_p, dir_cos_p * dir_cos_y).normalize();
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
        }

        // Manual Sun Controls (Z/X/C)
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

        // Update Camera Uniforms
        renderer.update_camera(self.pos, self.yaw, self.pitch, self.mode);

        // -----------------------------------------------------------------------
        // 3. Prepare UI (Egui)
        // -----------------------------------------------------------------------
        let raw_input = gui.state.take_egui_input(window);
        gui.context.begin_frame(raw_input);

        egui::Window::new("Settings")
            .default_open(true)
            .default_width(200.0)
            .show(&gui.context, |ui| {
                ui.heading("Performance");
                ui.label(format!("FPS (Real): {:.0}", self.real_tps));
                ui.label(format!("Target TPS: {:.0}", self.target_tps));
                ui.colored_label(
                    if self.sim_paused {
                        egui::Color32::RED
                    } else {
                        egui::Color32::GREEN
                    },
                    if self.sim_paused { "PAUSED" } else { "RUNNING" },
                );

                ui.separator();

                ui.heading("Simulation");
                if ui.button("Reset World (R)").clicked() {
                    let _ = self.tx_cmd.send(SimCommand::Reset);
                }
                if ui
                    .checkbox(&mut self.sim_paused, "Pause Simulation (P)")
                    .changed()
                {
                    let _ = self.tx_cmd.send(SimCommand::SetPaused(self.sim_paused));
                }

                ui.add(egui::Slider::new(&mut self.target_tps, 1.0..=300.0).text("Sim Speed"));
                if ui.is_rect_visible(ui.min_rect()) {
                    // Send TPS update if changed (basic check)
                    let _ = self.tx_cmd.send(SimCommand::SetTps(self.target_tps));
                }

                ui.separator();

                ui.heading("Visuals");
                ui.checkbox(&mut self.sun_auto, "Auto Sun Cycle");
                ui.label(format!("Sun Azimuth: {:.2}", renderer.sun_az));
                ui.label(format!("Sun Elevation: {:.2}", renderer.sun_el));

                ui.separator();
                ui.label("Controls:");
                ui.small("F1: Release Mouse cursor");
                ui.small("WASD: Move Camera");
            });

        let full_output = gui.context.end_frame();

        // Handle Window Platform Inputs (Cursor, Copy/Paste, etc.)
        gui.state
            .handle_platform_output(window, full_output.platform_output);

        let paint_jobs = gui
            .context
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        let textures_delta = full_output.textures_delta;

        // -----------------------------------------------------------------------
        // 4. Render
        // -----------------------------------------------------------------------

        // 4a. Upload UI Resources
        let screen_desc = ScreenDescriptor {
            size_in_pixels: [self.width, self.height],
            pixels_per_point: window.scale_factor() as f32,
        };

        // We create a dedicated encoder for UI uploads to keep things clean
        let mut ui_encoder = renderer
            .device()
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("ui_buffer_upload"),
            });

        for (id, image) in &textures_delta.set {
            gui.renderer
                .update_texture(renderer.device(), renderer.queue(), *id, image);
        }

        gui.renderer.update_buffers(
            renderer.device(),
            renderer.queue(),
            &mut ui_encoder,
            &paint_jobs,
            &screen_desc,
        );

        // Submit UI uploads immediately
        renderer.queue().submit(Some(ui_encoder.finish()));

        // 4b. Draw Scene + UI
        let render_result = renderer.render(self.mode, |device, queue, rpass| {
            gui.renderer
                .render(&mut rpass.forget_lifetime(), &paint_jobs, &screen_desc);
        });

        // 4c. Cleanup
        for id in &textures_delta.free {
            gui.renderer.free_texture(id);
        }

        // 4d. Handle Errors / Resizing
        match render_result {
            Ok(_) => {}
            Err(wgpu::SurfaceError::Lost) => {
                renderer.resize(self.width, self.height);
            }
            Err(wgpu::SurfaceError::OutOfMemory) => event_loop.exit(),
            Err(e) => eprintln!("{:?}", e),
        }

        // 5. Update Stat Calculation (moved from window title to here for variable tracking)
        if self.last_stat_update.elapsed() >= Duration::from_millis(500) {
            let window_secs = self.start_time.elapsed().as_secs_f32().min(10.0);
            if window_secs > 0.001 {
                self.real_tps = self.frame_times.len() as f32 / window_secs;
            }
            self.last_stat_update = now;

            // Optional: Update title just for status
            window.set_title(&format!("SVO Raycaster | FPS: {:.0}", self.real_tps));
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
