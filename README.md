# Project Scope

The program acts as a simulation and rendering tool which generates and evolves terrain based on naturalistic cellular automata rules. The project is coded in Rust, with WGSL shaders to leverage GPU support. Moreover, it relies on a high-level declarative language, which is defined internally as a series of replacement rules which determine the state updates based on the neighborhood. Terrain generation and update is decoupled from rendering, allowing the two algorithms to run independently. Three world types are provided for initialization, which can be further customized with world-specific features. Finally, as a program, the codebase can be used as a basis for the simulation of complex and naturally evolving environments, with arbitrary refinement due to efficient data structures, as well as a simulation sandbox for any arbitrary 3D cellular automata rules. 

![](img/presentation_video.webm)

> Consult the [report](Voxel_Report.pdf) for an overview

# Installation and Quickstart

_prerequisites_
To build the program, you must have Rust installed on your computer. Installation instructions can be found [on the official Rust page](https://rust-lang.org/tools/install/). Moreover, running the code on a device with a secondary GPU is advised for a smooth experience. 

_build_
After installing Rust, you can download the repository and compile the code using ```cargo build --release```. 

## Quickstart Parameters

The program can be started from a shell, picking world size and rule set, which determines how rules behave. Consult **#CLI_Documentation** for the full list of commands:

- Perlin (Mountains): 
`cargo run --release -- --size 256 --terrain-scale 1.5 --height-scale 0.5 --world perlin`

- Perlin (Plains):
`cargo run --release -- --size 512 --terrain-scale 0.5 --height-scale 0.5 -- world perlin`

- Debug: flat "blobs" are placed in the air to fall, producing irregular shapes that resemble islands.
 `cargo run --release -- --world debug --sphere-count 300 --max-radius 30 --size 512 --seed 42 --terrain-scale 1.0 `
- Random: the full volume is filled with random blocks, with density depending on a sparseness parameter, which can be set from from 1 to 0.


Note that the simulation runs with two speeds: the graphical side runs as needed on the GPU, while the physics update side runs as fast as possible, given the number of voxels. The number of updates is shown on the name of the window as 'Moving Average TPS', which corresponds to the total of full world updates in the last 10 seconds. Having more blocks will naturally result in lower TPS. 

To make the simulation run faster, you can reduce the `--size` parameter to a small number such as 128. For reference, a world with `--size 1024` runs on an AMD Ryzen 7 cpu with 16 GB ram, taking 10 additional GB for swap at 0.40 TPS. Each reduction in size by half, approximately results in an 8x speedup. At the same time, excessive size results in dramatic slowdowns due to the reliance on swap memory instead of ram.

## Full list of CLI parameters:

**Perlin World** (`--world perlin`)
Natural terrain, generated as layers of stone and dirt using Perlin noise.
- `--terrain-scale <f64>` (default: `1.0`) :: Horizontal noise scale. Higher values generally make features change more slowly across the map (broader hills/biomes), lower values make the terrain vary more rapidly (more “busy” detail).
- `--height-scale <f64>` (default: `0.25`) :: Vertical amplitude applied to the noise. Increase for taller mountains / deeper valleys; decrease for flatter terrain.
- `--height-bias <f64>` (default: `0.1`) :: Constant offset applied to the height before material layers are chosen. Use this to shift the average terrain up/down (e.g., raise/lower the “sea level” or the general ground plane).

![](img/perlin_world.png)

**Debug World** (`--world debug`)

Places in the air multiple flat sphere of each material, sampling their shape and type from Perlin noise.
- `--stone-thickness <u32>` (default: `1`) :: Thickness of the bottom stone layer (in blocks).
- `--sphere-count <u32>` (default: `40`) :: Number of spheres to place in the world.
- `--min-radius <u32>` (default: `8`) :: Minimum sphere radius.
- `--max-radius <u32>` (default: `24`) :: Maximum sphere radius.

![](img/debug_world.png)

After settling:

![](img/debug_world_after.png)

**Random World** (`--world random`)
Places blocks independently at random using a single density parameter.
- `--density <f32>` (default: `0.1`) :: Probability in `[0.0, 1.0]` that a block appears at any given coordinate.
  `0.0` produces an empty world; `1.0` produces a completely filled world.

![](img/random_world.png)

# Extent of the Current rules

In the project, cellular automata rules are implemented through a hardcoded, yet abstract formulation. By directly modifying the code using our Rust macro language, this allows for the rapid test and simulation of any cellular automata in 3D, leveraging the engine for rendering and update.

In our implementation, for each block, we divide its enclosing 3x3x3=27 "shell" neighborhood, into areas (same_height, block_above, block_below). Then, depending on the count in each area, we update the block following replacement rules. If a condition is met for the block and its neighbors, we change its state and proceed to update its neighbors. Moreover, it is possible to schedule a block update a number of ticks in the future.

In the project, we implemented rules to model some natural phenomena of land erosion and vegetation growth. We provide rules in our project that display some behaviors that can be easily simulated:

**Gravity**: blocks fall down unless supported from below, and roll to the side without enough same-height neighbors. Moreover, dirt and water have a chance of being carried away, which produces more natural-looking terrain. 

**Water Physics**: large masses of water flow spread evenly, resulting in puddles, lakes or oceans. Leftover patches of water are made to evaporate, though for all other water behaviors, mass is conserved. Flow is coded as a function for performance reasons. In addition, water update appears slow compared to the other blocks, though

![](img/water_flow.webm)

**Dirt, Mud, Sand and Gravel Cycle**: it is possible for dirt to transform, depending on the amount of water in the proximity. This creates more realistic biomes near water.

![](img/muddy_river_bank.png)

**Grass, Dirt and Seaweed**: Dirt turns into Grass or. The process reverse if the vegetation is covered by other blocks or water, and vegetation may also spread.

**Shrubs and Tree growth**: dense areas of grass may turn into shrubs and eventually trees, which develop foliage in irregular patterns. Since local CA rules cannot react to distant, 
![](img/procedural_trees.png)

[Tree growth](img/tree_growth.webm) can be observed in real time.

# Extend the rules

The automata rules are loosely hardcoded: it is possible to quickly define new behaviors by replacing the rules and the terrain generation function. For a quick reference on how the macro language is used, we provide the implementation of Conway's Game of Life, embedded in 3d. Naturally, changing the code from natural to 

```rust
define_voxel_registry! {
    materials {
        Dead  = 0 => { color: [0.0, 0.0, 0.0, 0.0] },
        Alive = 1 => { color: [1.0, 1.0, 1.0, 1.0] }
    }
}

define_automata! {
    registry: gol,
    neighborhood: Neighborhood as n,
    rules {
        Alive { 
            _ => Alive after 1 // Survival: 2 or 3 alive neighbors => stays alive
                if n.count_same_level(mat::Alive::ID) == 2
                || n.count_same_level(mat::Alive::ID) == 3;
            _ => Dead after 1; // Otherwise: dies
        }

        Dead {
            _ => Alive after 1 // Birth: exactly 3 alive neighbors => becomes alive
                if n.count_same_level(mat::Alive::ID) == 3;
            _ => Dead after 1; // Otherwise: stays dead
        }
    }
}
```

Additional utilities are also present, such as water flow and solid transport, as well checks for the block above or below. We also include support for 'directional' rules (eg. change A->B if the block **to its right** of A has type B). 