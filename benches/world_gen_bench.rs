use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::hint::black_box;
use svo_gpu::svo::{build_svo_par, BuildProgress};
use svo_gpu::world_gen::debug::DebugWorld;
use svo_gpu::world_gen::perlin::PerlinWorld;
// =========================================================================
// CONSTANTS
// =========================================================================

const SIZES: [u32; 4] = [128, 256, 512, 1024];
const SEEDS: [u32; 3] = [12345, 67890, 42];

// =========================================================================
// PERLIN WORLD BENCHMARK
// =========================================================================

fn bench_perlin_generation(c: &mut Criterion) {
    let mut group = c.benchmark_group("world_gen_perlin");

    for &size in &SIZES {
        let voxel_count = (size as u64).pow(3);
        group.throughput(Throughput::Elements(voxel_count));

        // Lower sample count for massive worlds to keep benchmark runtimes reasonable
        if size >= 512 {
            group.sample_size(10);
        }

        for &seed in &SEEDS {
            // Create a unique name for this specific size+seed combo
            let bench_id = BenchmarkId::new(format!("size_{}", size), format!("seed_{}", seed));

            group.bench_with_input(bench_id, &(size, seed), |b, &(s, seed)| {
                // Pre-calculate world config so we only measure SVO build time
                let world = PerlinWorld::new(
                    s, seed, 0.002, // Terrain scale
                    0.5,   // Height fraction
                    0.0,   // Cave scale (0.0 = solid terrain, consistent load)
                    0.35,
                );

                b.iter(|| {
                    // Mock progress bar
                    let mut prog = BuildProgress::new();

                    // Run Builder
                    black_box(build_svo_par(
                        black_box(&world),
                        black_box(s),
                        black_box(&mut prog),
                    ));
                })
            });
        }
    }
    group.finish();
}

// =========================================================================
// DEBUG WORLD BENCHMARK
// =========================================================================

fn bench_debug_generation(c: &mut Criterion) {
    let mut group = c.benchmark_group("world_gen_debug");

    for &size in &SIZES {
        let voxel_count = (size as u64).pow(3);
        group.throughput(Throughput::Elements(voxel_count));

        if size >= 512 {
            group.sample_size(10);
        }

        for &seed in &SEEDS {
            let bench_id = BenchmarkId::new(format!("size_{}", size), format!("seed_{}", seed));

            group.bench_with_input(bench_id, &(size, seed), |b, &(s, seed)| {
                let world = DebugWorld::new(
                    s, seed, 1,  // stone thickness
                    40, // sphere count
                    8,  // min radius
                    24, // max radius
                );

                b.iter(|| {
                    let mut prog = BuildProgress::new();
                    black_box(build_svo_par(
                        black_box(&world),
                        black_box(s),
                        black_box(&mut prog),
                    ));
                })
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_perlin_generation, bench_debug_generation);
criterion_main!(benches);
