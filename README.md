# Project Scope

// Put the abstract from the report here

// video with simulation

> Consult the [report](Voxel_Report.pdf) for an overview

# Installation and Quickstart

_prerequisites_
To build the program, you must have Rust installed on your computer. Installation instructions can be found [on the official Rust page](https://rust-lang.org/tools/install/). Moreover, running the code on a device with a secondary GPU is advised for a smooth experience. 

_build_
After installing Rust, you can download the repository and compile the code using ```cargo build --release```. 

_run_
The program can be started from a shell, picking world size and rule set, which determines how rules behave. Consult **#CLI_Documentation** for the full list of commands.

# Creating new rules
The project supports the implementation of custom update rules, by directly modifying the code using our Rust macro language. This allows us to rapidly simulate cellular automata in 3D, leveraging the engine for rendering and update.

In our implementation, for each block, we divide its enclosing 3x3x3=27 "shell" neighborhood, into areas (same_height, block_above, block_below). Then, depending on the count in each area, we update the block following replacement rules. If a condition is met for the block and its neighbors, we change its state and proceed to update its neighbors. Moreover, it is possible to schedule a block update a number of ticks in the future.

For a quick reference on how the macro language is used, we provide the implementation of Conway's Game of Life, embedded in 3d. 

```rust


```

Additional utilities may also be used, such as water flow and solid transport, as well checks for the block above or below. We also include support for 'directional' rules (eg. change A->B if the block **to its right** of A has type B). 

The full available rules are the following:
- // 

# CLI Documentation