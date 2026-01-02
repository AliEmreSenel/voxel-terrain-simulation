use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use glam::IVec3;
use svo_gpu::ca::ca16::{self, CellType};
use svo_gpu::svo::{CircularScheduler, SimulationWorkspace, Svo};

// =========================================================================
// BENCHMARK 1: SCHEDULER STRESS TEST
// =========================================================================

fn bench_scheduler(c: &mut Criterion) {
    let mut group = c.benchmark_group("scheduler_stress");

    // Test with 10k, 100k, and 1M pending events
    for &count in &[10_000, 100_000, 1_000_000] {
        group.throughput(Throughput::Elements(count as u64));

        group.bench_with_input(BenchmarkId::from_parameter(count), &count, |b, &n| {
            b.iter(|| {
                let mut scheduler = CircularScheduler::new();

                // 1. Fill the scheduler (simulating a busy tick)
                // We scatter delays to test the HashMap bucket distribution
                for i in 0..n {
                    // Random-ish delay between 0 and 100
                    let delay = (i % 100) as u32;
                    scheduler.schedule(black_box(i), delay);
                }

                // 2. Pop the immediate batch (T=0)
                // This measures how fast we can retrieve ready events
                black_box(scheduler.collect_batch(&mut Vec::new()));
            })
        });
    }
    group.finish();
}

// =========================================================================
// BENCHMARK 2: PARTIAL VS FULL UPDATES
// =========================================================================

// Helper to build a stable world with a single active region
fn setup_local_activity(size: u32) -> (Svo, SimulationWorkspace) {
    let mut ws = SimulationWorkspace::new();
    ws.ensure_size(size as usize);

    // 1. Fill background with static AIR/STONE (Stable)
    // No updates will happen here naturally.
    let len = ws.current.len();
    ws.current.fill(0); // All Air

    // 2. Create a small "Active Region" in the center (e.g., 16x16x16 block of falling sand)
    // This forces the physics engine to work, but only locally.
    let center = size / 2;
    let radius = 8;

    for z in (center - radius)..(center + radius) {
        for y in (center - radius)..(center + radius) {
            for x in (center - radius)..(center + radius) {
                let idx = (x + y * size + z * size * size) as usize;
                // Falling Sand (active)
                ws.current[idx] = ca16::pack(CellType::Dirt, 2, 511);
                ws.scheduler.schedule(idx, 0); // Wake it up
            }
        }
    }

    let dummy = Svo {
        nodes: vec![],
        children: vec![],
        root: None,
        padded_size: size,
        requested_size: size,
    };

    // Initial Build
    let svo = dummy.update_from_dense_grid(
        size,
        &ws.current,
        IVec3::ZERO,
        IVec3::splat(size as i32 - 1),
    );

    (svo, ws)
}

fn bench_partial_updates(c: &mut Criterion) {
    let mut group = c.benchmark_group("optimization_partial_updates");

    // Use a large grid to make the cost of a "Full Rebuild" obvious
    let size = 256;
    let active_voxels = (16 * 16 * 16) as u64;

    group.throughput(Throughput::Elements(active_voxels));

    // A. The "Smart" Update (Normal behavior)
    // It should detect that only the center chunk changed and rebuild only that.
    group.bench_function("local_update_smart", |b| {
        let (svo, ws) = setup_local_activity(size);
        let bench_ws = ws;

        b.iter(|| {
            // We clone input to ensure the same state every time
            let mut run_ws = SimulationWorkspace::new();
            run_ws.ensure_size(size as usize);
            run_ws.current.copy_from_slice(&bench_ws.current);
            run_ws.scheduler = CircularScheduler::new();

            // Re-queue the active region events manually for the bench
            // (Simulating the state of the scheduler at the start of the tick)
            let center = size / 2;
            let radius = 8;
            for z in (center - radius)..(center + radius) {
                for y in (center - radius)..(center + radius) {
                    for x in (center - radius)..(center + radius) {
                        let idx = (x + y * size + z * size * size) as usize;
                        run_ws.scheduler.schedule(idx, 0);
                    }
                }
            }

            // Run step (uses dirty_min/max internally)
            black_box(svo.step_terrain_with_stats(black_box(&mut run_ws)))
        })
    });

    // B. The "Dumb" Update (Worst Case Baseline)
    // We simulate what happens if we didn't have dirty tracking by forcing
    // the builder to scan the whole array.
    group.bench_function("global_update_forced", |b| {
        let (svo, ws) = setup_local_activity(size);
        let bench_ws = ws;

        b.iter(|| {
            // ... (Same Setup as above) ...
            let mut run_ws = SimulationWorkspace::new();
            run_ws.ensure_size(size as usize);
            run_ws.current.copy_from_slice(&bench_ws.current);
            run_ws.scheduler = CircularScheduler::new(); // Reset

            // Re-queue events
            let center = size / 2;
            let radius = 8;
            for z in (center - radius)..(center + radius) {
                for y in (center - radius)..(center + radius) {
                    for x in (center - radius)..(center + radius) {
                        let idx = (x + y * size + z * size * size) as usize;
                        run_ws.scheduler.schedule(idx, 0);
                    }
                }
            }

            // --- THE DIFFERENCE ---
            // We manually run the physics logic to get the 'next' buffer,
            // but then we force a full SVO rebuild using 0..MAX bounds
            // instead of letting step_terrain use its optimized bounds.

            // 1. Run Physics (Only updates 'next', doesn't rebuild SVO)
            // Note: We can't easily decouple physics from svo rebuild in your current API
            // without modifying `step_terrain`.
            // So for this benchmark, we will define the "Worst Case" as simply
            // calling `update_from_dense_grid` on the whole array manually.

            black_box(svo.update_from_dense_grid(
                size,
                &run_ws.current, // Just use current for the structure bench
                IVec3::ZERO,     // Min
                IVec3::splat(size as i32 - 1), // Max (Full World)
            ));
        })
    });

    group.finish();
}

criterion_group!(benches, bench_scheduler, bench_partial_updates);
criterion_main!(benches);
