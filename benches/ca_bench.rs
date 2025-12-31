use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::hint::black_box;
use svo_gpu::ca::ca16::{self, CellType};
use svo_gpu::svo::{EventScheduler, IVec3, SimulationWorkspace, Svo};

// =========================================================================
// CONFIGURATION
// =========================================================================

const SIZES: [u32; 2] = [64, 128];
const SEEDS: [u64; 3] = [12345, 67890, 42];
const STEPS_PER_ITER: usize = 10; // Measure a burst of 5 frames

// =========================================================================
// SETUP HELPER: Generate Unstable SVO State
// =========================================================================

fn setup_unstable_svo(size: u32, seed: u64) -> (Svo, SimulationWorkspace) {
    let mut workspace = SimulationWorkspace::new();
    workspace.ensure_size(size as usize);

    // Simple deterministic RNG
    let mut state = seed;
    let mut next_f32 = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 32) as f32) / (u32::MAX as f32)
    };

    let len = workspace.current.len();
    for i in 0..len {
        let r = next_f32();

        // Generate high-entropy "Salt & Pepper" noise
        if r > 0.5 {
            let (ty, qty) = if r < 0.65 {
                (CellType::Water, 511)
            } else if r < 0.8 {
                (CellType::Dirt, 511)
            } else {
                (CellType::Stone, 511)
            };

            // Subtype 2 for Dirt = Falling Sand
            let subtype = if ty == CellType::Dirt { 2 } else { 0 };
            workspace.current[i] = ca16::pack(ty, subtype, qty);
        } else {
            workspace.current[i] = 0;
        }
    }

    let dummy_svo = Svo {
        nodes: Vec::new(),
        children: Vec::new(),
        root: None,
        padded_size: size,
        requested_size: size,
    };

    let svo = dummy_svo.update_from_dense_grid(
        size,
        &workspace.current,
        IVec3::ZERO,
        IVec3::splat(size as i32 - 1),
    );

    // Reset scheduler to ensure clean state
    workspace.scheduler = EventScheduler::new();

    (svo, workspace)
}

// =========================================================================
// BENCHMARK FUNCTION
// =========================================================================

fn bench_svo_physics_burst(c: &mut Criterion) {
    let mut group = c.benchmark_group("ca_bench");

    for &size in &SIZES {
        // Adjust sampling for large grids
        if size >= 128 {
            group.sample_size(10);
        }

        for &seed in &SEEDS {
            let bench_id = BenchmarkId::new(format!("grid_{}", size), format!("seed_{}", seed));

            // 1. SETUP & DRY RUN
            // We calculate the TOTAL updates over the 5 steps to report accurate throughput.
            let (start_svo, start_ws) = setup_unstable_svo(size, seed);

            let mut temp_svo = start_svo.clone();
            let mut temp_ws = start_ws.clone(); // Clone buffers for dry run
            let mut total_updates = 0u64;

            // Perform Dry Run of 5 steps
            for _ in 0..STEPS_PER_ITER {
                let (next, stats) = temp_svo.step_terrain_with_stats(&mut temp_ws);
                temp_svo = next;
                total_updates += (stats.changed_cells + stats.moved_water_units) as u64;
            }

            if total_updates == 0 {
                panic!("Invalid Benchmark: Seed {} resulted in 0 updates.", seed);
            }

            // Configure Throughput:
            // "Elements" = Total distinct voxel updates performed in the 5-step sequence
            group.throughput(Throughput::Elements(total_updates));

            eprintln!(
                "   [Setup] Grid: {} | Seed: {} | Total Updates (5 ticks): {}",
                size, seed, total_updates
            );

            // 2. MEASURE
            group.bench_with_input(bench_id, &(size, seed), |b, _| {
                // Create a mutable workspace for the benchmark loop.
                // We don't need to re-allocate buffers inside the loop, just reuse this one.
                // The SVO step logic overwrites the buffers anyway.
                let mut ws = SimulationWorkspace::new();
                ws.ensure_size(size as usize);

                b.iter(|| {
                    // A. RESET STATE
                    // We must start from the exact same initial SVO every iteration.
                    let mut current_svo = start_svo.clone();

                    // Reset scheduler to Time=0.
                    // This ensures the first step scans the grid correctly,
                    // and subsequent steps (1..5) use the schedule built up during this burst.
                    ws.scheduler = EventScheduler::new();

                    // B. RUN BURST
                    for _ in 0..STEPS_PER_ITER {
                        let (next_svo, _) = current_svo.step_terrain_with_stats(black_box(&mut ws));
                        current_svo = next_svo;
                    }

                    // Prevent optimization
                    black_box(current_svo);
                })
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_svo_physics_burst);
criterion_main!(benches);

