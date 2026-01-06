#set page(header: [
  #h(1fr)
  _20875 - Software Engineering_
])

#set page(
  columns: 2,
  margin: (
  top: 4em,
  bottom: 2em,
  x: 3em,
)
)
#show title: set text(size: 11pt)
#show title: set align(center)

#title[
  Octree Engine for Cellular Automata \
  Natural World Simulation
]

#grid(
  columns: (1fr, 1fr),
  align(center)[
    Ali Emre Senel, \
    Bocconi University
  ],
  align(center)[
    Tebe Nigrelli \
    Bocconi University
  ]
)

#par(justify: false)[
  *Project Scope* \ 
  The program acts as a simulation and rendering tool which generates and evolves terrain based on naturalistic cellular automata rules. The project is coded in Rust, with WGSL shaders to leverage GPU support. Moreover, it relies on a high-level declarative language, which we defined internally to express the replacement rules which govern the blocks. Notably, terrain generation and update is decoupled from rendering, allowing the two algorithms to run independently. As a program, the codebase can be used as a basis for the simulation of complex and natural evolving environments, with arbitrary refinement due to efficient data structures, as well as a gene simulation tool for arbitrary 3D cellular automata rules. 
]

= Program Flow
Runtime is divided into initial generation phase, and the trigger of the update loop, with rendering running in parallel on the GPU, which is updated asynchronously. Depending on terrain mode, we use 2D or 3D Perlin noise to produce uneven terrain, from a height map, or an irregular "stacked-blobs" initialization. An SVDAG compression algorithm is used to reduce the memory footprint of the terrain. At the end of the generation step, all blocks are scheduled for update, which starts the update loop. As of that point, four high-level steps are repeated: gravity is applied to solid and to fluids, with the update order being starting from the bottom up. Up next, blocks which are scheduled for update are fetched, and depending on the state of their neighborhoods, the appropriate replacement rule is used to set the state of the block to change after a determined number of ticks, which is generally immediate. Finally, the loop schedules all the neighbors of a "changed" block for update in the next tick. After this sweep, the tree is recreated, and the updates are sent to the GPU. While generation and update run both on the CPU, rendering is completely carried out in the GPU using compute shaders. Ray marching at each pixel, to determine the color to display, accounting for block type, time of day, and, for water transparency and refraction, in addition to varying water level. Since the update and rendering steps are decoupled, it is possible to pause the Cellular Automata update rules to explore the world in a fixed state, free of the current resource strain from the update step. 

= Challenges

The combination of many interactive elements was challenging in the code, as user input, render and update all have to combine seamlessly. In addition, enforcing determinism is a constant consideration in block updates, resulting in non-parallelism. "Good" natural rules must cause a balance of _fixed point dynamics_ and _attractors_ to avoid the simulation going stale quickly. The other unexpected balancing issue comes from the update timings: different objects move at different rates, which must be accounted for in timing and physics. Another consideration was synchronization of time scales (ie. compare speed between water and grass), so we opted for a more stylized system that felt more alive (gravity and water are slow, and the world mostly converges). Finally, the constraint of only using locality-based rules makes it impossible to hardcode effects that depend on the state of the world beyond the neighborhood: there is no "transitive physics" such as overhangs holding up to N blocks before collapse, hence a block must first lose its support before falling. To simulate distant interaction, we introduced chance, such as for falling blocks (which can fall in any near position with equal probability) and growth of leaves (which have a low chance of continuing), with the benefit of irregular shapes.

= Solutions

We used ray tracing to guarantee that render time depends on screen size only and not complexity of the model; we picked octrees as they can efficiently store sparse representations of the world, storing uniform areas as one big leaf. In generation, we used an SVDAG data structure to represent the world more compactly: instead of storing the same subtrees in the octrees multiple times, at the first step we track repetitions to reduce memory footprint: we found a 99% reduction in the natural world generation, for a 64K node tree. We used bit packing extensively in the code, to represent the internal states of blocks more efficiently: 2 bytes were the natural choice, as the GPU would not allow for smaller block representation. We used one for child indices, one for type, then another for subtype and the last for quantity. Interpretation depends on the block type: the water quantity means water level, while the vegetation subtype distinguishes shrubs, wood, grass or seaweed. For the scheduler, we opted for a circular queue structure, as it is memory efficient and much faster than Rust's cryptographically secure default hash.

#pagebreak()
