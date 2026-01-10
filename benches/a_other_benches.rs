use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use glam::IVec3;
use svo_gpu::ca::ca16::{self, CellType};
use svo_gpu::chunk::{CellLoc, SparseScheduler, SparseWorkspace};
use svo_gpu::svo::Svo;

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
                let mut scheduler = SparseScheduler::new();
                scheduler.init(256); // Initialize for 256^3 world

                // 1. Fill the scheduler (simulating a busy tick)
                // We scatter delays to test bucket distribution
                for i in 0..n {
                    // Random-ish delay between 0 and 100
                    let delay = (i % 100) as u32;
                    // Convert index to world coordinates
                    let x = (i % 256) as i32;
                    let y = ((i / 256) % 256) as i32;
                    let z = (i / 65536) as i32;
                    scheduler.schedule_world(black_box(x), black_box(y), black_box(z), delay);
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
// BENCHMARK 2: PARTIAL VS FULL UPDATES (SPARSE VERSION)
// =========================================================================

// Helper to build a sparse world with a single active region
fn setup_local_activity(size: u32) -> (Svo, SparseWorkspace) {
    // Create a simple SVO with some active material in the center
    let center = size / 2;
    let radius = 8;

    // Build initial SVO
    let dummy = Svo {
        nodes: vec![],
        children: vec![],
        root: None,
        padded_size: size,
        requested_size: size,
    };

    // Create a dense buffer to initialize the SVO
    let mut grid = vec![0u16; (size * size * size) as usize];
    
    for z in (center - radius)..(center + radius) {
        for y in (center - radius)..(center + radius) {
            for x in (center - radius)..(center + radius) {
                let idx = (x + y * size + z * size * size) as usize;
                // Falling Sand (active)
                grid[idx] = ca16::pack(CellType::Dirt, 2, 511);
            }
        }
    }

    // Build initial SVO
    let svo = dummy.update_from_dense_grid(
        size,
        &grid,
        IVec3::ZERO,
        IVec3::splat(size as i32 - 1),
    );

    // Initialize sparse workspace
    let mut ws = SparseWorkspace::default();
    ws.init(&svo);

    (svo, ws)
}

fn bench_partial_updates(c: &mut Criterion) {
    let mut group = c.benchmark_group("optimization_partial_updates");

    // Use a large grid to make the cost of a "Full Rebuild" obvious
    let size = 256;
    let active_voxels = (16 * 16 * 16) as u64;

    group.throughput(Throughput::Elements(active_voxels));

    // A. The "Smart" Sparse Update
    // It should detect that only the center chunk changed and rebuild only that.
    group.bench_function("local_update_smart", |b| {
        let (svo, _ws) = setup_local_activity(size);

        b.iter(|| {
            // Create a fresh workspace for each iteration
            let mut run_ws = SparseWorkspace::default();
            run_ws.init(&svo);

            // Run step (uses sparse chunks with dirty tracking)
            black_box(svo.step_terrain_with_stats(black_box(&mut run_ws)))
        })
    });

    // B. The "Dumb" Update (Worst Case Baseline)
    // We simulate what happens if we rebuild the whole SVO
    group.bench_function("global_update_forced", |b| {
        let (svo, _ws) = setup_local_activity(size);
        
        // Create a dense grid for full rebuild
        let mut grid = vec![0u16; (size * size * size) as usize];
        let center = size / 2;
        let radius = 8;
        
        for z in (center - radius)..(center + radius) {
            for y in (center - radius)..(center + radius) {
                for x in (center - radius)..(center + radius) {
                    let idx = (x + y * size + z * size * size) as usize;
                    grid[idx] = ca16::pack(CellType::Dirt, 2, 511);
                }
            }
        }

        b.iter(|| {
            // Force a full SVO rebuild using 0..MAX bounds
            black_box(svo.update_from_dense_grid(
                size,
                &grid,
                IVec3::ZERO,     // Min
                IVec3::splat(size as i32 - 1), // Max (Full World)
            ));
        })
    });

    group.finish();
}

criterion_group!(benches, bench_scheduler, bench_partial_updates);
criterion_main!(benches);
