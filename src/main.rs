mod app;
mod gpu;
use clap::Parser;
use glam::Vec3;
use indicatif::{ProgressBar, ProgressStyle};
use std::{
    sync::mpsc,
    time::{Duration, Instant},
};
use svo_gpu::{
    ca::{SimulationWorkspace, StepStats},
    svo::{BuildProgress, Svo},
    worlds::{WorldKind, WorldParams},
    GlobalConfig,
};
use winit::event_loop::EventLoop;

use crate::{app::SvoApp, gpu::buffers::GpuSvo};

enum SimCommand {
    SetPaused(bool),
    SetTps(f64),
    Stop,
    Reset(Svo),
}

#[derive(Parser, Debug)]
#[command(name = "svo_gpu")]
struct Cli {
    #[command(flatten)]
    pub global: GlobalConfig,
    #[arg(long, default_value_t = false)]
    disable_simulation: bool,
    #[arg(long, default_value_t = false)]
    quiet: bool,
    #[arg(long, default_value_t = 1280)]
    width: u32,
    #[arg(long, default_value_t = 720)]
    height: u32,
    #[arg(long, value_enum, default_value_t = WorldKind::Perlin)]
    pub world: WorldKind,
    #[command(flatten)]
    pub world_params: WorldParams,
}

fn main() {
    let cli = Cli::parse();

    // 1. Initial Build
    let spinner = if !cli.quiet {
        let b = ProgressBar::new_spinner();
        b.set_style(
            ProgressStyle::with_template("{spinner} {msg}")
                .unwrap()
                .tick_chars("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏ "),
        );
        b.set_message("Building Initial SVO...");
        b.enable_steady_tick(Duration::from_millis(80));
        Some(b)
    } else {
        None
    };

    let mut prog = BuildProgress::new();
    let svo = cli.world.build(&cli.global, &cli.world_params, &mut prog);

    if let Some(b) = spinner {
        b.finish_with_message("Done");
    }

    let gpu_svo: GpuSvo = (&svo).into();
    let (tx_cmd, rx_cmd) = mpsc::channel::<SimCommand>();
    let (tx_data, rx_data) = mpsc::channel::<(GpuSvo, StepStats)>();

    // 2. Simulation Thread
    if !cli.disable_simulation {
        let mut svo_sim = svo.clone();
        // Removed: initial_svo_state (since we can now generate new ones)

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
                        SimCommand::Reset(new_svo) => {
                            // Totally replace the current SVO
                            svo_sim = new_svo;
                            sim_workspace = SimulationWorkspace::new();
                            // Reset Stats
                            // We don't need to send the frame back immediately here because the Main thread already has the GpuSvo of this new world.
                            // But we should ensure the sim thread is ready.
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
                } else {
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
        });
    }

    let event_loop = EventLoop::new().unwrap();
    let start_pos = Vec3::new(
        gpu_svo.padded_size as f32 * 0.5,
        gpu_svo.padded_size as f32 * 0.8,
        -(gpu_svo.padded_size as f32) * 0.8,
    );

    let mut app = SvoApp::new(
        Some(gpu_svo),
        tx_cmd,
        rx_data,
        cli.width,
        cli.height,
        start_pos,
        cli.disable_simulation,
        cli.global,
    );

    event_loop.run_app(&mut app).unwrap();
}
