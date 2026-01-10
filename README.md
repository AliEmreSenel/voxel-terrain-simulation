# Project Scope

The program acts as a simulation and rendering tool which generates and evolves terrain based on naturalistic cellular automata rules. The project is coded in Rust, with WGSL shaders to leverage GPU support. Moreover, it relies on a high-level declarative language, which is defined internally as a series of replacement rules for the different blocks. At each update, information on the surrounding is gathered, to decide how to update a block from its current state. Terrain generation and update is fully independent of rendering, which allows the two algorithms to run independently and at different speeds. We provide a variety of world types, for initialization, which can be further customized with world-specific features. Finally, as a program, the codebase can be used as a basis for the simulation of complex and naturally evolving environments, with support for arbitrary refinement of world size, due to its reliance on octrees and adaptive mesh refinement, as well as a simulation sandbox for any arbitrary 3D cellular automata rules. 

![](img/perlin_world.png)

> Consult the [report](Voxel_Report.pdf) for a more technical overview

# Installation and Quickstart

_prerequisites_
To build the program, you must have Rust installed on your computer. Installation instructions can be found [on the official Rust page](https://rust-lang.org/tools/install/). Moreover, running the code on a device with a secondary GPU is advised for a smooth experience. 

_build_
After installing Rust, you can download the repository and compile the code using ```cargo build --release```. 

## Quickstart Parameters

The program can be started from a shell, with the following command:

```shell
cargo run --release
```

From the program, commands and further options are visible through a simple menu which allows the user to modify terrain parameters, regenerate the world, and vary the time of day. It is also possible to move navigate inside of it with the mouse and WASD keys.

The simulation runs with two speeds: the graphical side, which runs smoothly on the GPU, and the physics update side, which relies on the CPU. Depending on world size, the update schedule runs as fast as possible, depending on the number of voxels which require updating during a "simulation tick". 

In the interface, the number of updates is shown as "SIM" (simulation speed), while "FPS" refers to the number of rendered frames per second. Simulation time grows linearly in surface, as it populates the terrain Octree to a greater extent, while rendering time scales primarily with screen resolution, though water effects and a high number of blocks plays an additional role on performance. 

To make the simulation run faster, you can reduce the `size` parameter to a small number such as 128. For reference, a world with `size 1024` runs on an AMD Ryzen 7 cpu with 16 GB ram, taking 10 additional GB for swap at 0.40 TPS. At the same time, each reduction in size by half, results in approximately a 8x speedup. At the same time, excessive size results in dramatic slowdowns due to the reliance on swap memory instead of ram.

![](img/perlin_world_menu.png)

## Full list of World parameters:

We implemented the generation of multiple world kinds in order to view more easily the range of patterns that were implemented through the Cellular Automata rules. Moreover, 

**Perlin World**
Natural terrain, generated as layers of stone and dirt using Perlin noise.
- `terrain-scale <f64>` (default: `1.0`) :: Horizontal noise scale. Higher values generally make features change more slowly across the map (broader hills/biomes), lower values make the terrain vary more rapidly (more “busy” detail).
- `height-scale <f64>` (default: `0.25`) :: Vertical amplitude applied to the noise. Increase for taller mountains / deeper valleys; decrease for flatter terrain.
- `height-bias <f64>` (default: `0.1`) :: Constant offset applied to the height before material layers are chosen. Use this to shift the average terrain up/down (e.g., raise/lower the “sea level” or the general ground plane).

![](img/mountain_riverside.png)

**Water World**
Flat terrain at the bottom, with a water blob placed in the air at the center of the simulation. This world type was implemented in order to quickly test water physics and to verify quick and uniform spread

* `water-radius <f64>` (default: `64.0`) :: Radius of the suspended water sphere. Larger values create more water volume (and more aggressive spreading); smaller values are quicker for iteration.
* `water-floor <f64>` (default: `10.0`) :: Height of the flat floor. Set to `0` to remove the floor entirely (water will free-fall with no ground interaction). Higher values reduce fall distance before impact/splash.
* `water-noise-strength <f64>` (default: `15.0`) :: Distortion amount applied to the initial water sphere via noise. `0` gives a perfectly smooth sphere; higher values create a rougher surface that tends to break symmetry and can trigger more varied flow patterns.

**Debug World**

Places in the air multiple flat sphere of each material, sampling their shape and type from Perlin noise.
- `stone-thickness <u32>` (default: `1`) :: Thickness of the bottom stone layer (in blocks).
- `sphere-count <u32>` (default: `40`) :: Number of spheres to place in the world.
- `min-radius <u32>` (default: `8`) :: Minimum sphere radius.
- `max-radius <u32>` (default: `24`) :: Maximum sphere radius.

![](img/debug_world.png)

After settling:

![](img/debug_world_after.png)

**Random World**
Places blocks independently at random using a single density parameter.
- `density <f32>` (default: `0.1`) :: Probability in `[0.0, 1.0]` that a block appears at any given coordinate.
  `0.0` produces an empty world; `1.0` produces a completely filled world.

![](img/random_world.png)

# Extent of the Current rules

In the project, cellular automata rules are implemented through a hardcoded, yet abstract formulation. By directly modifying the code using our Rust macro language, this allows for the rapid test and simulation of any cellular automata in 3D, leveraging the engine for rendering and update.

In our implementation, for each block, we divide its enclosing 3x3x3=27 "shell" neighborhood, into areas (same_height, block_above, block_below). Then, depending on the count in each area, we update the block following replacement rules. If a condition is met for the block and its neighbors, we change its state and proceed to update its neighbors. Moreover, it is possible to schedule a block update a number of ticks in the future.

In the project, we implemented rules to model some natural phenomena of land erosion and vegetation growth. We provide rules in our project that display some behaviors that can be easily simulated:

**Gravity**: blocks fall down unless supported from below, and roll to the side without enough same-height neighbors. Moreover, dirt and water have a chance of being carried away, which produces more natural-looking terrain. 

**Water Physics**: large masses of water flow spread evenly, resulting in puddles, lakes or oceans. Leftover patches of water are made to evaporate, though for all other water behaviors, mass is conserved. Flow is coded as a function for performance reasons. In addition, water update appears slow compared to the other blocks, though

**Dirt, Mud, Sand and Gravel Cycle**: it is possible for dirt to transform, depending on the amount of water in the proximity. This creates more realistic biomes near water.

![](img/muddy_river_bank.png)

**Grass, Dirt and Seaweed**: Dirt turns into Grass or. The process reverse if the vegetation is covered by other blocks or water, and vegetation may also spread.

**Shrubs and Tree growth**: dense areas of grass may turn into shrubs and eventually trees, which develop foliage in irregular patterns. Since local CA rules cannot react to distant, 
![](img/procedural_trees.png)

# Extending the rules

The automata rules are loosely hardcoded: it is possible to quickly define new behaviors and blocks by simply creating a new world type as a `.rs` file in the `src/world_gen/` folder. This involves defining the world generation function and defining new blocks and block colors. Using an extended macro system, new code is dynamically produced to define the user menu and handle all customizations, such as passing block colors to the GPU. 

For a quick reference on how the macro language is used, we provide the implementation of Conway's Game of Life, embedded in 3d. Colors 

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

Additional utilities are also present for the Perlin world. For example, we opted to define water physics and solid transport relating to gravity separately for performance reasons: these functions can be readily accessed as a reference. It should be noted that the current rule set supports directional rules, which are much more complex and flexible than what is needed to encode Conway's Game of Life: the macro language within the code supports, such as block updates which react to modifications from one side, but not from the other (eg. change A->B if the block **to its right** of A has type B). 