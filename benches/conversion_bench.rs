use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use glam::IVec3;
use svo_gpu::ca::ca16::{self, CellType};
use svo_gpu::svo::Svo;

// =========================================================================
// CONFIGURATION
// =========================================================================

const SIZES: [u32; 5] = [16, 32, 64, 128, 256];
// We test two data patterns:
// 1. CHAOS: Worst-case scenario (random noise, no compression possible).
// 2. STRUCTURED: Realistic scenario (large solid chunks, high compression).
enum DataPattern {
    Chaos,
    Structured,
}

// =========================================================================
// SETUP HELPERS
// =========================================================================

fn generate_dense_buffer(size: u32, pattern: DataPattern) -> Vec<u16> {
    let len = (size * size * size) as usize;
    let mut buffer = vec![0u16; len];

    match pattern {
        DataPattern::Chaos => {
            // Salt & Pepper noise (High Entropy)
            // LCG RNG
            let mut state = 12345u64;
            for i in 0..len {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let r = ((state >> 32) as f32) / (u32::MAX as f32);

                if r > 0.5 {
                    // Random material
                    buffer[i] = ca16::pack(CellType::Stone, 0, 511);
                }
            }
        }
        DataPattern::Structured => {
            // Large sphere in the middle (High Compression potential)
            let center = size as f32 / 2.0;
            let radius_sq = (size as f32 * 0.4).powi(2);

            for z in 0..size {
                for y in 0..size {
                    for x in 0..size {
                        let idx = (x + y * size + z * size * size) as usize;
                        let dx = x as f32 - center;
                        let dy = y as f32 - center;
                        let dz = z as f32 - center;
                        if dx * dx + dy * dy + dz * dz < radius_sq {
                            buffer[idx] = ca16::pack(CellType::Stone, 0, 511);
                        }
                    }
                }
            }
        }
    }
    buffer
}

// =========================================================================
// BENCHMARK 1: CA -> SVO (Encoding)
// =========================================================================

fn bench_encoding(c: &mut Criterion) {
    let mut group = c.benchmark_group("conversion_ca_to_svo");

    for &size in &SIZES {
        let voxel_count = (size as u64).pow(3);
        group.throughput(Throughput::Elements(voxel_count));

        // Test both patterns to see the impact of compression
        for pattern in [DataPattern::Structured, DataPattern::Chaos] {
            let label = match pattern {
                DataPattern::Structured => "structured",
                DataPattern::Chaos => "chaos",
            };

            let bench_id = BenchmarkId::new(format!("size_{}", size), label);

            // 1. Setup: Create the dense grid
            let grid = generate_dense_buffer(size, pattern);

            // Dummy empty SVO to call the update method
            let dummy_svo = Svo {
                nodes: Vec::new(),
                children: Vec::new(),
                root: None,
                padded_size: size,
                requested_size: size,
            };

            let full_min = IVec3::ZERO;
            let full_max = IVec3::splat(size as i32 - 1);

            group.bench_with_input(bench_id, &grid, |b, grid| {
                b.iter(|| {
                    // MEASURE: Rebuilding the SVO from the dense grid
                    // We treat the *entire* grid as dirty to force a full encode.
                    black_box(dummy_svo.update_from_dense_grid(
                        black_box(size),
                        black_box(grid),
                        black_box(full_min),
                        black_box(full_max),
                    ));
                })
            });
        }
    }
    group.finish();
}

// =========================================================================
// BENCHMARK 2: SVO -> CA (Decoding)
// =========================================================================

fn bench_decoding(c: &mut Criterion) {
    let mut group = c.benchmark_group("conversion_svo_to_ca");

    for &size in &SIZES {
        let voxel_count = (size as u64).pow(3);
        group.throughput(Throughput::Elements(voxel_count));

        for pattern in [DataPattern::Structured, DataPattern::Chaos] {
            let label = match pattern {
                DataPattern::Structured => "structured",
                DataPattern::Chaos => "chaos",
            };

            let bench_id = BenchmarkId::new(format!("size_{}", size), label);

            // 1. Setup: Create SVO first
            let grid = generate_dense_buffer(size, pattern);
            let dummy_svo = Svo {
                nodes: vec![],
                children: vec![],
                root: None,
                padded_size: size,
                requested_size: size,
            };
            let src_svo = dummy_svo.update_from_dense_grid(
                size,
                &grid,
                IVec3::ZERO,
                IVec3::splat(size as i32 - 1),
            );

            // Target buffer to write into
            let mut dest_buffer = vec![0u16; grid.len()];

            group.bench_with_input(bench_id, &src_svo, |b, svo| {
                b.iter(|| {
                    // MEASURE: Reconstructing the dense grid from SVO
                    // This mimics the first phase of 'step_terrain'

                    // 1. Clear (Necessary for sparse filling logic)
                    dest_buffer.fill(0);

                    let stride_y = size as usize;
                    let stride_z = (size * size) as usize;
                    let cur = &mut dest_buffer;

                    if let Some(root) = svo.root {
                        // 2. Traverse and Fill
                        svo.walk_leaves(root, 0, 0, 0, size, &mut |x0, y0, z0, sz, v| {
                            if ca16::is_air(v) {
                                return;
                            }

                            // Optimized Fill Logic (Inline from your implementation)
                            let base_idx =
                                x0 as usize + y0 as usize * stride_y + z0 as usize * stride_z;
                            for dz in 0..sz as usize {
                                let z_offset = base_idx + dz * stride_z;
                                for dy in 0..sz as usize {
                                    let row_start = z_offset + dy * stride_y;
                                    cur[row_start..row_start + sz as usize].fill(v);
                                }
                            }
                        });
                    }
                    black_box(&cur);
                })
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_encoding, bench_decoding);
criterion_main!(benches);
