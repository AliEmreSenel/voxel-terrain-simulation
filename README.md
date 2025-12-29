## Perlin world (default)

```sh
cargo run --release -- 256 --seed 42 --terrain-scale 1.0 --height-fraction 0.25
```

## Debug world (spheres)

```sh
cargo run --release -- --world debug --debug-sphere-count 80 --debug-max-radius 40 256 --seed 42 --terrain-scale 1.0 --height-fraction 0.25
```