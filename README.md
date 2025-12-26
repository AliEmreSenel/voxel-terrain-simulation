## Perlin world (default)

```sh
cargo run --release -- 256 --seed 42 --terrain-scale 1.0 --height-fraction 0.25
```

## Debug world (spheres)

```sh
cargo run --release -- --world debug --debug-sphere-count 80 --debug-max-radius 40 256 --seed 42 --terrain-scale 1.0 --height-fraction 0.25
```

## Only CA local rules (no solid gravity, no water transport)

```sh
cargo run --release -- 256 --seed 42 --terrain-scale 1.0 --height-fraction 0.25 \
  --step-solid-gravity=false --step-water-transport=false
```

```sh
cargo run --release -- --world debug --debug-sphere-count 80 --debug-max-radius 40 256 --seed 42 --terrain-scale 1.0 --height-fraction 0.25 \
  --step-solid-gravity=false --step-water-transport=false
```

## Only water flow (no local rules, no solid gravity)

```sh
cargo run --release -- 256 --seed 42 --terrain-scale 1.0 --height-fraction 0.25 \
  --step-local-rules=false --step-solid-gravity=false
```

```sh
cargo run --release -- --world debug --debug-sphere-count 80 --debug-max-radius 40 256 --seed 42 --terrain-scale 1.0 --height-fraction 0.25 \
  --step-local-rules=false --step-solid-gravity=false
```