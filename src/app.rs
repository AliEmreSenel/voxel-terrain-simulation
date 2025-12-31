use std::{
    collections::{HashSet, VecDeque},
    sync::{mpsc, Arc},
    time::{Duration, Instant},
};

use glam::Vec3;
use pollster::block_on;
use svo_gpu::ca::StepStats;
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
        }
    }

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
