use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use std::hint::black_box;
use svo_gpu::ca::ca16::{self, CellType};
use svo_gpu::svo::SimulationWorkspace;

// =========================================================================
// HELPER: Dense Physics Logic (Copy of the logic provided previously)
// =========================================================================
fn perform_dense_tick(workspace: &mut SimulationWorkspace, n: usize) {
    workspace.next.copy_from_slice(&workspace.current);
    let stride_y = n;
    let stride_z = n * n;
    let len = stride_z * n;

    // 1. CA Rules
    for i in 0..len {
        let p = workspace.current[i];
        if ca16::is_air(p) {
            continue;
        }

        // Dummy heavy rule check
        let mut neighbors = 0;
        if i >= stride_z && !ca16::is_air(workspace.current[i - stride_z]) {
            neighbors += 1;
        }
        if i + stride_z < len && !ca16::is_air(workspace.current[i + stride_z]) {
            neighbors += 1;
        }

        if ca16::ty_raw(p) == 2 && neighbors > 1 {
            workspace.next[i] = ca16::pack(CellType::Stone, 0, 511);
        }
    }

    // 2. Transport
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let idx = x + y * stride_y + z * stride_z;
                let p = workspace.next[idx];
                if ca16::is_air(p) {
                    continue;
                }

                // Gravity
                if y > 0 {
                    let below = idx - stride_y;
                    if ca16::is_air(workspace.next[below]) {
                        workspace.next[below] = p;
                        workspace.next[idx] = 0;
                    }
                }
            }
        }
    }

    workspace.current.copy_from_slice(&workspace.next);
}

fn initialize_grid(workspace: &mut SimulationWorkspace, n: usize) {
    workspace.ensure_size(n);
    workspace.current.fill(0);
    workspace.next.fill(0);
    // Fill 50% randomly
    for i in 0..workspace.current.len() {
        if i % 2 == 0 {
            workspace.current[i] = ca16::pack(CellType::Dirt, 0, 511);
        }
    }
}

// =========================================================================
// BENCHMARKS
// =========================================================================

fn bench_physics(c: &mut Criterion) {
    // We create a benchmark group
    let mut group = c.benchmark_group("physics_engine");

    // We test different grid sizes to see scaling
    for size in [32, 64, 128].iter() {
        let n = *size as usize;
        let count = (n * n * n) as u64;

        // Configure throughput reporting (Cells per second)
        group.throughput(Throughput::Elements(count));

        group.bench_with_input(
            criterion::BenchmarkId::new("dense_tick", size),
            &n,
            |b, &n| {
                // Setup (outside the measurement loop)
                let mut ws = SimulationWorkspace::new();
                initialize_grid(&mut ws, n);

                // Measurement Loop
                b.iter(|| {
                    perform_dense_tick(black_box(&mut ws), black_box(n));
                })
            },
        );
    }
    group.finish();
}

criterion_group!(benches, bench_physics);
criterion_main!(benches);
