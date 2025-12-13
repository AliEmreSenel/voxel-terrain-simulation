Sketch of Next Steps

- Tebe Adds Physics Features (Cellular Automata Structure, Coloring, Etc..), Ali optimises.


# List of features
Every step can be described in a somewhat minimal manner.

*Rendering* (Ray Tracing) -> Ali Probably
- Materials
- Translucency
- Refraction
- Shadows / Sun
- Water shader?

*Generation* -> Ali Probably
- Perlin start: Stone + Dirt + Water (same height)
- Biomes: multiple heatmaps
- Vegetation: shurbs, trees, grass
- Biome block variety like snow from water

*Physics* -> Tebe Probably
- Update Structure
- Gravity
- Water Mechanics: (Wind / Precipitation) Erosion, CA rules. 

*Utilities*
- Debug mode

# Programm call


```shell
cargo run --release -- \
  256 \
  --seed 42 \
  --terrain-scale 0.85 \
  --height-fraction 0.7 \
  --cave-scale 0.003 \
  --cave-threshold 0.4 \
  --quiet \
  --progress-ms 250 \
  --width 800 \
  --height 500
```