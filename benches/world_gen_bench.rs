use clap::{Parser, ValueEnum}; // Import Parser
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::hint::black_box;

use svo_gpu::svo::BuildProgress;
use svo_gpu::worlds::{WorldKind, WorldParams};
use svo_gpu::GlobalConfig;

// =========================================================================
// CONSTANTS
// =========================================================================

const SIZES: [u32; 4] = [128, 256, 512, 1024];
const SEED: u32 = 1337;

// Helper to generate defaults using Clap's logic
#[derive(Parser)]
struct BenchStub {
    #[command(flatten)]
    params: WorldParams,
}

fn get_default_params() -> WorldParams {
    // We parse an "empty" command line (just the binary name)
    // Clap will fill in all the default_value_t fields for us
    let stub = BenchStub::parse_from(&["benchmark_runner"]);
    stub.params
}

// =========================================================================
// DYNAMIC WORLD BENCHMARK
// =========================================================================

fn bench_all_worlds(c: &mut Criterion) {
    let mut group = c.benchmark_group("world_gen");

    // 1. Generate the params once (using the correct CLI defaults)
    let default_params = get_default_params();

    for kind in WorldKind::value_variants() {
        let world_name = kind.to_possible_value().unwrap().get_name().to_string();

        for &size in &SIZES {
            let voxel_count = (size as u64).pow(3);
            group.throughput(Throughput::Elements(voxel_count));

            if size >= 512 {
                group.sample_size(10);
            }

            let bench_id = BenchmarkId::new(&world_name, size);

            group.bench_with_input(bench_id, &size, |b, &s| {
                let global = GlobalConfig {
                    size: s,
                    seed: SEED,
                };

                // Use the params we generated via Clap
                let params = default_params.clone();

                b.iter(|| {
                    let mut prog = BuildProgress::new();

                    black_box(kind.build(
                        black_box(&global),
                        black_box(&params),
                        black_box(&mut prog),
                    ));
                })
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_all_worlds);
criterion_main!(benches);
