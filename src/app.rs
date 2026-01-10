use crate::{
    gpu::{buffers::GpuSvo, renderer::Renderer},
    SimCommand,
};
use clap::ValueEnum;
use egui::{
    epaint::Shadow, Align2, Color32, CornerRadius, FontDefinitions, Frame, Margin, RichText,
    Stroke, Visuals,
};
use egui_wgpu::{Renderer as EguiRenderer, RendererOptions, ScreenDescriptor};
use egui_winit::State as EguiWinitState;
use glam::Vec3;
use pollster::block_on;
use std::{
    collections::{HashSet, VecDeque},
    sync::{mpsc, Arc},
    thread,
    time::Instant,
};
use svo_gpu::show_world_gen_ui;
use svo_gpu::{
    ca::StepStats,
    svo::{BuildProgress, Svo},
    worlds::{WorldKind, WorldParams},
    GlobalConfig,
};
use wgpu::CommandEncoderDescriptor;
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::{DeviceEvent, ElementState, KeyEvent, MouseButton, WindowEvent},
    event_loop::ActiveEventLoop,
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, Fullscreen, Window, WindowId},
};

#[derive(PartialEq)]
enum AppPhase {
    WorldGen,
    Simulation,
}

struct WorldGenState {
    kind: WorldKind,
    params: WorldParams,
    seed_input: String,
    size_index: usize,
    is_building: bool,
    progress: Arc<std::sync::Mutex<f32>>,
    status: Arc<std::sync::Mutex<String>>,
    rx_build: Option<mpsc::Receiver<(Svo, bool)>>,
}

impl WorldGenState {
    fn new() -> Self {
        // Init params and apply defaults extracted from build.rs
        let mut params = WorldParams::default();
        params.apply_defaults();

        Self {
            kind: WorldKind::Perlin,
            params,
            seed_input: "1337".to_string(),
            size_index: 4, // Default to 1024
            is_building: false,
            progress: Arc::new(std::sync::Mutex::new(0.0)),
            status: Arc::new(std::sync::Mutex::new("Ready".to_string())),
            rx_build: None,
        }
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

fn safe_scale_factor(window: &Window) -> f32 {
    let s = window.scale_factor() as f32;
    if s.is_finite() && s > 0.001 {
        s
    } else {
        1.0
    }
}

pub struct SvoApp {
    // Communication & SVO
    #[allow(dead_code)]
    _svo: Svo,
    initial_svo: Svo,
    init_svo: Option<GpuSvo>,
    tx_cmd: mpsc::Sender<SimCommand>,
    rx_data: mpsc::Receiver<(GpuSvo, StepStats)>,

    // Config
    width: u32,
    height: u32,
    global_config: GlobalConfig,

    // Runtime
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,

    // App State
    phase: AppPhase,
    gen_state: WorldGenState,

    // Camera / Input
    pos: Vec3,
    yaw: f32,
    pitch: f32,
    mode: u32,
    keys: HashSet<KeyCode>,
    mouse_captured: bool,

    // Simulation State
    sim_paused: bool,
    last_sim_paused: bool,
    sim_disabled: bool,
    current_stats: StepStats,

    // Timing
    last_frame: Instant,
    frame_times: VecDeque<Instant>,
    start_time: Instant,
    real_tps: f32,
    fps: f32,

    // Environment
    sun_auto: bool,

    // GUI
    gui: Option<Gui>,
    show_settings: bool,
}

struct Gui {
    context: egui::Context,
    state: EguiWinitState,
    renderer: EguiRenderer,
}

impl SvoApp {
    pub fn new(
        svo: Svo,
        init_svo: Option<GpuSvo>,
        tx_cmd: mpsc::Sender<SimCommand>,
        rx_data: mpsc::Receiver<(GpuSvo, StepStats)>,
        width: u32,
        height: u32,
        start_pos: Vec3,
        sim_paused: bool,
        global_config: GlobalConfig,
    ) -> Self {
        let now = Instant::now();

        let size_idx = match global_config.size {
            64 => 0,
            128 => 1,
            256 => 2,
            512 => 3,
            1024 => 4,
            2048 => 5,
            4096 => 6,
            8192 => 7,
            _ => 4,
        };

        let mut gen_state = WorldGenState::new();
        gen_state.size_index = size_idx;

        Self {
            initial_svo: svo.clone(),
            _svo: svo,
            init_svo,
            tx_cmd,
            rx_data,
            width,
            height,
            global_config,
            window: None,
            renderer: None,
            phase: AppPhase::Simulation,
            gen_state,
            pos: start_pos,
            yaw: 0.0,
            pitch: -0.3,
            mode: 0,
            keys: HashSet::new(),
            mouse_captured: false,
            sim_paused,
            last_sim_paused: sim_paused,
            sim_disabled: false,
            current_stats: StepStats::default(),
            last_frame: now,
            frame_times: VecDeque::new(),
            start_time: now,
            real_tps: 0.0,
            fps: 0.0,
            sun_auto: false,
            gui: None,
            show_settings: true,
        }
    }

    fn shutdown(&mut self) {
        let _ = self.tx_cmd.send(SimCommand::Stop);
        self.gui.take();
        self.renderer.take();
        self.window.take();
    }

    fn configure_egui_style(ctx: &egui::Context) {
        let mut visuals = Visuals::dark();
        visuals.window_corner_radius = CornerRadius::same(10);
        visuals.window_shadow = Shadow::default();
        visuals.window_fill = Color32::from_black_alpha(220);
        visuals.panel_fill = Color32::from_black_alpha(200);

        visuals.widgets.noninteractive.bg_fill = Color32::from_white_alpha(5);
        visuals.widgets.inactive.weak_bg_fill = Color32::from_white_alpha(10);
        visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, Color32::from_white_alpha(150));
        visuals.selection.bg_fill = Color32::from_rgb(0, 120, 215);

        ctx.set_visuals(visuals);
        let fonts = FontDefinitions::default();
        ctx.set_fonts(fonts);

        let mut style = (*ctx.style()).clone();
        style.spacing.item_spacing = egui::vec2(8.0, 8.0);
        style.spacing.window_margin = Margin::same(12);
        ctx.set_style(style);
    }

    fn update_and_render(&mut self, event_loop: &ActiveEventLoop) {
        if self.renderer.is_none() || self.window.is_none() || self.gui.is_none() {
            return;
        }

        let window = self.window.as_ref().unwrap().clone();
        let now = Instant::now();
        let dt = self.last_frame.elapsed().as_secs_f32();
        self.last_frame = now;

        if dt > 0.0 {
            let current_fps = 1.0 / dt;
            self.fps = self.fps * 0.9 + current_fps * 0.1;
        }

        if self.phase == AppPhase::WorldGen && self.gen_state.is_building {
            let mut new_svo_ready = None;
            if let Some(rx) = &self.gen_state.rx_build {
                if let Ok(new_svo) = rx.try_recv() {
                    new_svo_ready = Some(new_svo);
                }
            }

            if let Some((new_svo, newgen)) = new_svo_ready {
                let gpu_svo: GpuSvo = (&new_svo).into();
                self.renderer.as_mut().unwrap().update_svo(&gpu_svo);
                let _ = self.tx_cmd.send(SimCommand::Reset(new_svo.clone()));

                // Update initial_svo when a new world is generated (not on reset)
                if newgen {
                    self.initial_svo = new_svo;
                }

                self.sim_paused = false;
                if !self.sim_disabled {
                    let _ = self.tx_cmd.send(SimCommand::SetPaused(false));
                }

                if newgen {
                    self.pos = Vec3::new(
                        gpu_svo.padded_size as f32 * 0.5,
                        gpu_svo.padded_size as f32 * 0.8,
                        -(gpu_svo.padded_size as f32) * 0.8,
                    );
                    self.yaw = 0.0;
                    self.pitch = -0.3;
                }

                self.gen_state.is_building = false;
                self.phase = AppPhase::Simulation;

                // Keep settings visible and mouse free after generation/reset
                // so user can see the result
                self.mouse_captured = false;
                set_mouse_capture(&window, false);
                self.show_settings = true;
            }
        }

        {
            let renderer = self.renderer.as_mut().unwrap();
            if self.phase == AppPhase::Simulation {
                if self.sun_auto {
                    renderer.sun_el += dt * 0.2;
                    renderer.update_sun();
                }

                let mut latest_svo = None;
                while let Ok((frame, stats)) = self.rx_data.try_recv() {
                    latest_svo = Some(frame);
                    self.current_stats = stats;
                    self.frame_times.push_back(now);
                }

                while self
                    .frame_times
                    .front()
                    .is_some_and(|&t| now.duration_since(t).as_secs_f32() > 1.0)
                {
                    self.frame_times.pop_front();
                }
                
                // Calculate TPS: if we have at least 2 frames, use time between oldest and newest
                // This allows showing fractional TPS when < 1 TPS
                if self.frame_times.len() >= 2 {
                    let oldest = *self.frame_times.front().unwrap();
                    let newest = *self.frame_times.back().unwrap();
                    let elapsed = newest.duration_since(oldest).as_secs_f32();
                    if elapsed > 0.0 {
                        self.real_tps = (self.frame_times.len() - 1) as f32 / elapsed;
                    } else {
                        self.real_tps = self.frame_times.len() as f32;
                    }
                } else {
                    self.real_tps = self.frame_times.len() as f32;
                }

                if let Some(svo) = latest_svo {
                    renderer.update_svo(&svo);
                }

                if self.mouse_captured {
                    let (dir_sin_y, dir_cos_y) = self.yaw.sin_cos();
                    let (dir_sin_p, dir_cos_p) = self.pitch.sin_cos();
                    let dir = Vec3::new(dir_cos_p * dir_sin_y, dir_sin_p, dir_cos_p * dir_cos_y)
                        .normalize();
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
                    renderer.update_sun();
                }

                renderer.update_camera(self.pos, self.yaw, self.pitch, self.mode);
            }
        }

        // --- GUI Generation ---
        let ctx = self.gui.as_ref().unwrap().context.clone();
        let raw_input = self.gui.as_mut().unwrap().state.take_egui_input(&window);

        ctx.begin_pass(raw_input);

        match self.phase {
            AppPhase::Simulation => self.render_sim_ui(&ctx),
            AppPhase::WorldGen => self.render_world_gen_ui(&ctx, &window),
        }

        let full_output = ctx.end_pass();

        // --- Render GUI ---
        let renderer = self.renderer.as_mut().unwrap();
        let gui = self.gui.as_mut().unwrap();

        gui.state
            .handle_platform_output(&window, full_output.platform_output);
        let paint_jobs = ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
        let textures_delta = full_output.textures_delta;
        let screen_desc = ScreenDescriptor {
            size_in_pixels: [self.width, self.height],
            pixels_per_point: window.scale_factor() as f32,
        };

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

        renderer.queue().submit(Some(ui_encoder.finish()));

        let render_result = renderer.render(self.mode, |_device, _queue, rpass| {
            gui.renderer
                .render(&mut rpass.forget_lifetime(), &paint_jobs, &screen_desc);
        });

        for id in &textures_delta.free {
            gui.renderer.free_texture(id);
        }

        match render_result {
            Ok(_) => {}
            Err(wgpu::SurfaceError::Lost) => {
                renderer.resize(self.width, self.height);
            }
            Err(wgpu::SurfaceError::OutOfMemory) => {
                self.shutdown();
                event_loop.exit();
            }
            Err(e) => eprintln!("{:?}", e),
        }
    }

    fn render_sim_ui(&mut self, ctx: &egui::Context) {
        egui::Area::new(egui::Id::new("hud_stats"))
            .fixed_pos(egui::pos2(10.0, 10.0))
            .show(ctx, |ui| {
                ui.visuals_mut().widgets.noninteractive.bg_fill = Color32::from_black_alpha(150);
                Frame::default()
                    .fill(Color32::from_black_alpha(200))
                    .inner_margin(10.0)
                    .corner_radius(5.0)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("FPS:").size(14.0).strong().color(Color32::LIGHT_GRAY))
                                .on_hover_text("Frames per second - rendering performance");
                            let fps_str = if self.fps < 10.0 {
                                format!("{:.1}", self.fps)
                            } else {
                                format!("{:.0}", self.fps)
                            };
                            ui.label(
                                RichText::new(fps_str)
                                    .size(14.0)
                                    .strong()
                                    .color(Color32::WHITE),
                            );
                        });
                        ui.add_space(2.0);
                        
                        ui.horizontal(|ui| {
                            if self.sim_paused {
                                ui.label(RichText::new("SIM:").size(14.0).strong().color(Color32::LIGHT_GRAY))
                                    .on_hover_text("Simulation ticks per second");
                                ui.label(RichText::new("PAUSED").size(14.0).color(Color32::RED));
                            } else {
                                ui.label(RichText::new("SIM:").size(14.0).strong().color(Color32::LIGHT_GRAY))
                                    .on_hover_text("Simulation ticks per second");
                                let tps_str = format!("{:.1}", self.real_tps);
                                ui.label(
                                    RichText::new(tps_str)
                                        .size(14.0)
                                        .color(Color32::GREEN),
                                );
                            }
                        });
                        
                        if !self.sim_paused {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("  ").size(12.0));
                                ui.label(
                                    RichText::new(format!("S:{}", self.current_stats.scheduled_count))
                                        .size(12.0)
                                        .color(Color32::LIGHT_BLUE),
                                ).on_hover_text("Scheduled cells - cells waiting to be processed");
                                ui.label(
                                    RichText::new(format!("Δ:{}", self.current_stats.changed_cells))
                                        .size(12.0)
                                        .color(Color32::YELLOW),
                                ).on_hover_text("Changed cells - cells modified this tick");
                            });
                            
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("  ").size(12.0));
                                ui.label(
                                    RichText::new(format!(
                                        "C:{}/{}",
                                        self.current_stats.active_chunks,
                                        self.current_stats.total_chunks
                                    ))
                                    .size(12.0)
                                    .color(Color32::LIGHT_GREEN),
                                ).on_hover_text("Active/Total chunks - chunk memory usage");
                            });
                        }
                        
                        ui.add_space(4.0);
                        
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("MODE:").size(12.0).color(Color32::GRAY))
                                .on_hover_text("Render mode (press M to cycle)");
                            let mode_name = match self.mode {
                                0 => "Full",
                                1 => "Raw",
                                2 => "Heat",
                                _ => "?",
                            };
                            ui.label(
                                RichText::new(mode_name)
                                    .size(12.0)
                                    .color(Color32::LIGHT_GRAY),
                            );
                        });
                        
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("POS:").size(12.0).color(Color32::GRAY))
                                .on_hover_text("Camera position in world coordinates");
                            ui.vertical(|ui| {
                                ui.label(
                                    RichText::new(format!("X: {:.1}", self.pos.x))
                                        .size(12.0)
                                        .color(Color32::GRAY),
                                );
                                ui.label(
                                    RichText::new(format!("Y: {:.1}", self.pos.y))
                                        .size(12.0)
                                        .color(Color32::GRAY),
                                );
                                ui.label(
                                    RichText::new(format!("Z: {:.1}", self.pos.z))
                                        .size(12.0)
                                        .color(Color32::GRAY),
                                );
                            });
                        });
                    });
            });

        if self.mouse_captured {
            egui::Area::new(egui::Id::new("crosshair"))
                .anchor(Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
                .interactable(false)
                .show(ctx, |ui| {
                    ui.label(
                        RichText::new("+")
                            .size(20.0)
                            .color(Color32::WHITE.linear_multiply(0.5)),
                    );
                });
        }

        if self.show_settings {
            egui::Window::new(RichText::new("Engine Control").strong())
                .default_width(230.0)
                .anchor(Align2::RIGHT_TOP, egui::vec2(-10.0, 10.0))
                .resizable(false)
                .collapsible(true)
                .show(ctx, |ui| {
                    egui::CollapsingHeader::new("Simulation")
                        .default_open(false)
                        .show(ui, |ui| {
                            if ui
                                .button(if self.sim_paused {
                                    "▶ Resume (P)"
                                } else {
                                    "⏸ Pause (P)"
                                })
                                .on_hover_text(if self.sim_paused {
                                    "Resume the cellular automaton simulation"
                                } else {
                                    "Pause the cellular automaton simulation"
                                })
                                .clicked()
                            {
                                self.sim_paused = !self.sim_paused;
                                let _ = self.tx_cmd.send(SimCommand::SetPaused(self.sim_paused));
                            }
                            if ui.button("⟳ Reset (R)")
                                .on_hover_text("Reset to initial world state")
                                .clicked() {
                                self.sim_paused = true;
                                let _ = self.tx_cmd.send(SimCommand::SetPaused(true));
                                self.phase = AppPhase::WorldGen;
                                self.restart_sim();
                            }

                            if ui.button("🌍 New World... (N)")
                                .on_hover_text("Open world generator to create a new world")
                                .clicked() {
                                self.sim_paused = true;
                                let _ = self.tx_cmd.send(SimCommand::SetPaused(true));
                                if let Some(w) = &self.window {
                                    self.mouse_captured = false;
                                    set_mouse_capture(w, false);
                                }
                                self.phase = AppPhase::WorldGen;
                            }
                        });

                    ui.separator();

                    egui::CollapsingHeader::new("Input Guide")
                        .default_open(true)
                        .show(ui, |ui| {
                            egui::Grid::new("keys").striped(true).show(ui, |ui| {
                                ui.label("Q").on_hover_text("Exit the application");
                                ui.label("Quit");
                                ui.end_row();

                                ui.label("ESC / Click").on_hover_text("Toggle between free mouse and camera control mode");
                                ui.label("Toggle Free Mouse");
                                ui.end_row();

                                ui.label("WASD").on_hover_text("Move forward/backward/left/right (hold Ctrl for 5x speed)");
                                ui.label("Move");
                                ui.end_row();

                                ui.label("Space / Shift").on_hover_text("Move up (Space) or down (Shift)");
                                ui.label("Fly Up/Down");
                                ui.end_row();

                                ui.label("P").on_hover_text("Pause or resume the cellular automaton simulation");
                                ui.label("Pause / Resume");
                                ui.end_row();

                                ui.label("F11").on_hover_text("Toggle fullscreen mode");
                                ui.label("Fullscreen");
                                ui.end_row();

                                ui.label("R").on_hover_text("Reset world to initial state");
                                ui.label("Restart World");
                                ui.end_row();

                                ui.label("N").on_hover_text("Open world generator to create a new world");
                                ui.label("New World");
                                ui.end_row();

                                ui.label("M").on_hover_text("Cycle through render modes: Full → Raw → Heat");
                                ui.label("Render Mode");
                                ui.end_row();

                                ui.label("Z / X").on_hover_text("Rotate sun azimuth left/right");
                                ui.label("Sun Azimuth");
                                ui.end_row();

                                ui.label("C").on_hover_text("Raise sun elevation (hold Ctrl to lower)");
                                ui.label("Sun Elevation");
                                ui.end_row();

                                ui.label("K").on_hover_text("Toggle automatic sun movement");
                                ui.label("Auto Sun");
                                ui.end_row();

                                ui.label("F1").on_hover_text("Toggle this settings panel visibility");
                                ui.label("Toggle Panel");
                                ui.end_row();

                                ui.label("F2").on_hover_text("Toggle this settings panel without affecting mouse capture");
                                ui.label("Toggle Panel Only");
                                ui.end_row();
                            });
                        });
                });
        }
    }

    fn render_world_gen_ui(&mut self, ctx: &egui::Context, window: &Window) {
        egui::Area::new(egui::Id::new("bg_dim"))
            .fixed_pos(egui::pos2(0.0, 0.0))
            .show(ctx, |ui| {
                ui.painter()
                    .rect_filled(ctx.content_rect(), 0.0, Color32::from_black_alpha(200));
            });

        // Fixed height to prevent vertical jumping when changing world type
        let menu_height = 400.0;
        egui::Window::new("World Generator")
            .anchor(Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .resizable(false)
            .collapsible(false)
            .default_width(450.0)
            .min_height(menu_height)
            .show(ctx, |ui| {
                ui.heading("Generate New World");
                ui.separator();

                if self.gen_state.is_building {
                    ui.add_space(20.0);
                    ui.label(RichText::new("Generating Voxel Data...").size(16.0));
                    let progress = *self.gen_state.progress.lock().unwrap();
                    let status = self.gen_state.status.lock().unwrap().clone();
                    ui.add(egui::ProgressBar::new(progress).animate(true));
                    ui.label(RichText::new(status).italics().color(Color32::GRAY));
                    ui.add_space(20.0);
                } else {
                    show_world_gen_ui!(self, ui);

                    ui.add_space(20.0);
                    ui.horizontal(|ui| {
                        if ui.button("Cancel").clicked() {
                            self.phase = AppPhase::Simulation;
                            self.sim_paused = self.last_sim_paused;
                            let _ = self
                                .tx_cmd
                                .send(SimCommand::SetPaused(self.last_sim_paused));
                            self.mouse_captured = true;
                            set_mouse_capture(window, true);
                        }
                        let valid_seed = self.gen_state.seed_input.parse::<u32>().is_ok();
                        if ui
                            .add_enabled(valid_seed, egui::Button::new("Generate & Play"))
                            .clicked()
                        {
                            self.start_generation();
                        }
                    });
                }
            });
    }

    fn restart_sim(&mut self) {
        let (tx, rx) = mpsc::channel();
        self.gen_state.rx_build = Some(rx);
        self.gen_state.is_building = true;
        let progress_arc = self.gen_state.progress.clone();
        let status_arc = self.gen_state.status.clone();
        *progress_arc.lock().unwrap() = 0.5;
        let global = self.global_config.clone();
        *status_arc.lock().unwrap() = format!(
            "Resetting to initial {}x{}x{} World...",
            global.size, global.size, global.size
        );
        let new_svo = self.initial_svo.clone();
        *progress_arc.lock().unwrap() = 1.0;
        *status_arc.lock().unwrap() = "Done!".to_string();
        let _ = tx.send((new_svo, false));
    }

    fn start_generation(&mut self) {
        if let Ok(seed) = self.gen_state.seed_input.parse::<u32>() {
            self.global_config.seed = seed;

            // Set Size
            let sizes = [64, 128, 256, 512, 1024, 2048, 4096, 8192];
            self.global_config.size = sizes[self.gen_state.size_index];

            self.gen_state.is_building = true;

            let kind = self.gen_state.kind.clone();
            let params = self.gen_state.params.clone();
            let global = self.global_config.clone();

            let progress_arc = self.gen_state.progress.clone();
            let status_arc = self.gen_state.status.clone();

            let (tx, rx) = mpsc::channel();
            self.gen_state.rx_build = Some(rx);

            thread::spawn(move || {
                let mut prog = BuildProgress::new();
                *progress_arc.lock().unwrap() = 0.5;
                *status_arc.lock().unwrap() = format!(
                    "Generating {}x{}x{} World...",
                    global.size, global.size, global.size
                );

                let svo = kind.build(&global, &params, &mut prog);

                *progress_arc.lock().unwrap() = 1.0;
                *status_arc.lock().unwrap() = "Done!".to_string();
                let _ = tx.send((svo, true));
            });
        }
    }
}

impl ApplicationHandler for SvoApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            let attr = Window::default_attributes()
                .with_title("SVO Raycaster")
                .with_inner_size(LogicalSize::new(self.width, self.height));
            let window = Arc::new(event_loop.create_window(attr).unwrap());

            let svo_ref = self.init_svo.as_ref().expect("SVO not initialized");
            let renderer = block_on(Renderer::new(
                window.clone(),
                self.width,
                self.height,
                svo_ref,
            ));

            renderer.update_camera(self.pos, self.yaw, self.pitch, self.mode);
            set_mouse_capture(&window, self.mouse_captured);

            let context = egui::Context::default();
            SvoApp::configure_egui_style(&context);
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
            self.window = Some(window.clone());
            self.renderer = Some(renderer);
            self.last_frame = Instant::now();
            self.start_time = Instant::now();
            self.init_svo = None;
            
            // Capture mouse now that window is ready
            self.mouse_captured = true;
            set_mouse_capture(&window, true);
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if let Some(gui) = &mut self.gui {
            if let Some(window) = &self.window {
                let _ = gui.state.on_window_event(window, &event);
            }
        }
        let ui_wants_input = if let Some(gui) = &self.gui {
            gui.context.wants_pointer_input() || gui.context.wants_keyboard_input()
        } else {
            false
        };

        match event {
            WindowEvent::CloseRequested => {
                self.shutdown();
                let _ = self.tx_cmd.send(SimCommand::Stop);
                event_loop.exit();
            }
            WindowEvent::RedrawRequested => {
                self.update_and_render(event_loop);
            }
            // Handle Click to Capture
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                // Toggle mouse capture when in simulation phase and not hovering over UI
                if self.phase == AppPhase::Simulation && !ui_wants_input {
                    self.mouse_captured = !self.mouse_captured;
                    if let Some(window) = &self.window {
                        set_mouse_capture(window, self.mouse_captured);
                        if !self.mouse_captured {
                            self.show_settings = true;
                        }
                    }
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
                // Handle Escape in WorldGen phase to cancel
                if self.phase == AppPhase::WorldGen {
                    if k == KeyCode::Escape && !self.gen_state.is_building {
                        self.phase = AppPhase::Simulation;
                        self.sim_paused = self.last_sim_paused;
                        let _ = self.tx_cmd.send(SimCommand::SetPaused(self.last_sim_paused));
                        if let Some(window) = &self.window {
                            self.mouse_captured = true;
                            set_mouse_capture(window, true);
                        }
                    }
                    return;
                }

                // When mouse is captured, game always gets input regardless of UI hover state
                let game_input_active = self.mouse_captured;

                if game_input_active
                    || !ui_wants_input
                    || k == KeyCode::F1
                    || k == KeyCode::Escape
                    || k == KeyCode::F11
                {
                    self.keys.insert(k);
                }
                match k {
                    // --- Sun Control ---
                    KeyCode::KeyK => self.sun_auto = !self.sun_auto,

                    // --- Sim Control ---
                    KeyCode::KeyP => {
                        self.sim_paused = !self.sim_paused;
                        let _ = self.tx_cmd.send(SimCommand::SetPaused(self.sim_paused));
                    }
                    KeyCode::KeyR => {
                        self.sim_paused = true;
                        let _ = self.tx_cmd.send(SimCommand::SetPaused(true));
                        self.phase = AppPhase::WorldGen;
                        self.restart_sim();
                    }
                    KeyCode::KeyN => {
                        self.last_sim_paused = self.sim_paused;
                        self.sim_paused = true;
                        let _ = self.tx_cmd.send(SimCommand::SetPaused(true));
                        if let Some(window) = &self.window {
                            self.mouse_captured = false;
                            set_mouse_capture(window, false);
                        }
                        self.phase = AppPhase::WorldGen;
                    }

                    // --- Visuals ---
                    KeyCode::KeyM => self.mode = (self.mode + 1) % 3,
                    KeyCode::F11 => {
                        if let Some(window) = &self.window {
                            let is_fullscreen = window.fullscreen().is_some();
                            if is_fullscreen {
                                window.set_fullscreen(None);
                            } else {
                                window.set_fullscreen(Some(Fullscreen::Borderless(None)));
                            }
                        }
                    }

                    // --- App Control ---
                    KeyCode::KeyQ => {
                        self.shutdown();
                        event_loop.exit();
                    }
                    KeyCode::F1 | KeyCode::Escape => {
                        // Toggle logic for Menu + Mouse Capture
                        if let Some(window) = &self.window {
                            self.mouse_captured = !self.mouse_captured;
                            set_mouse_capture(window, self.mouse_captured);

                            // If we just released the mouse, show settings
                            if !self.mouse_captured {
                                self.show_settings = true;
                            }
                        }
                    }
                    KeyCode::F2 => {
                        self.show_settings = !self.show_settings;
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
        _el: &ActiveEventLoop,
        _id: winit::event::DeviceId,
        event: DeviceEvent,
    ) {
        if self.phase != AppPhase::Simulation {
            return;
        }
        if let DeviceEvent::MouseMotion { delta } = event {
            if self.mouse_captured {
                self.yaw -= delta.0 as f32 * 0.002;
                self.pitch -= delta.1 as f32 * 0.002;
                self.pitch = self.pitch.clamp(-1.5, 1.5);
            }
        }
    }

    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

