#set page(header: [
  #h(1fr)
  _20875 - Software Engineering_
])

#set page(
  columns: 2,
  margin: (
  top: 4em,
  bottom: 3em,
  x: 3em,
)
)
#show title: set text(size: 14pt)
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

#par(justify: true)[
  #set text(style: "italic")
  The program acts as a simulation and rendering tool which generates and evolves terrain based on naturalistic cellular automata rules. The project is coded in Rust, with WGSL shaders to leverage GPU support. Moreover, it relies on a high-level declarative language, which is defined internally as a series of replacement rules for the different voxels. At each update, information on the surrounding voxels is gathered and compared with fixed rules. After matching state and surroundings, the voxel is updated from its current state. Terrain generation and update is fully independent of rendering, which allows the two algorithms to run independently and at different speeds, depending on computational load. We provide a variety of world types, for initialization, which can be further customized with world-specific features. Finally, as a program, the codebase can be used as a basis for the simulation of complex and naturally evolving environments, with support for arbitrary refinement of world size, due to its reliance on Octrees and adaptive mesh refinement, as well as a simulation sandbox for any arbitrary 3D cellular automata rules.
]

#align(center)[
  #figure(
    image("img/report_presentation.png", width: 100%),
    numbering: none,
    caption: [
      #set text(style: "italic")
      Seaside View
    ],
  )
]

= Program Flow
Runtime is divided into initial generation phase, and update loop, with the rendering code running in parallel on the GPU. After each update, the updated Sparse voxel Octree is sent to the GPU for rendering. Depending on terrain mode, generation relies on 2D or 3D Perlin noise to produce uneven terrain. The Perlin World type produces a height map from flat noise, while the Debug world uses an irregular "stacked-blobs" initialization, and the Random world fills the space with a random assortment of voxels. Finally, we also provide a water world, which can be used to experiment with water physics. During generation, an SVDAG compression algorithm is used to reduce the memory footprint of the initial terrain: common subtrees are deduplicated in the Octree, which massively reduces memory usage. At the end of the generation step, all voxels are scheduled for update, which starts the update loop. As of that point, four high-level steps are repeated: gravity is applied to solid and to fluids, with the update order running from the bottom up. Up next, voxels which are scheduled for update are fetched, and depending on the state of their neighborhoods, the appropriate replacement rule is used to update their state after a determined number of time ticks, which is generally immediate.

#align(center)[
  #figure(
    image("img/presentation_interface.png", width: 100%),
    numbering: none,
    caption: [
      #set text(style: "italic")
      Mountain riverside
    ],
  )
]

Finally, the loop schedules all the neighbors of a "changed" voxel for update in the next tick. After this sweep, the tree is recreated, relying on an intermediate grid representation which is narrowed to the updating subtrees only. This allows for lower computational load, especially for larger resolutions sizes. While generation and update run both on the CPU, rendering is completely carried out in the GPU using compute shaders. Ray marching at each pixel, to determine the color to display, accounting for voxel type, time of day, and, for water transparency and refraction, in addition to varying water level. Since the update and rendering steps are decoupled, it is possible to pause the Cellular Automata update rules and explore the world in a fixed state, free of the resource strain from the update step.

= Challenges

The combination of many interactive elements was challenging in the code, as user input, render and update all have to combine seamlessly. In addition, enforcing determinism is necessary for self-consistency, such as conservation of mass, but reduces heavily the ability to parallelize the simulation. "Good" natural rules must also be developed, guaranteeing a balance between _fixed point dynamics_ and _attractors_, to avoid the simulation going stale too quickly. The other unexpected balancing issue comes from the update timings: different objects move at different rates, which must be accounted for in timing and physics. In fact, we allowed ourselves some concessions in synchronizing of time scales (ie. water speed is slower by orders of magnitude compared to gravity or vegetation dynamics), opting for a more stylized system so it felt more alive (gravity and water are slow, and the world mostly converges). Finally, the constraint of only using locality-based rules made it impossible to hardcode effects that depend on the state of the world beyond the neighborhood: there is no "transitive physics", such as overhangs holding some voxels before collapsing: instead, all unsupported voxels fall, which produces a "delayed fall" effect due to updates having to chain together. We also introduced chances to cover the lack of distant interaction: falling voxels may fall to any near position with equal probability, while always have a chance of spreading, assuming a sufficient number of neighbors, resulting in irregular shapes and "expansion" beyond the originating tree trunk.

#align(center)[
  #figure(
    numbering: none,
    caption: [
      #set text(style: "italic")
      Water: local rules produce realistic flow, \ constrained to conservation of mass
    ],
    grid(
      columns: (1fr, 1fr),
      gutter: 0pt,
      align(center)[#image("img/water_flow_1.png", width: 100%)],
      align(center)[#image("img/water_flow_2.png", width: 100%)],
    ),
  )
]


= Solutions

We used ray tracing to guarantee that render time depends primarily on screen size, as opposed to alternatives such as greedy meshing, which is affected more heavily by the amount the voxels; we picked Octrees as they can efficiently store sparse representations of the world, storing uniform areas as one big leaf. In generation, we used an SVDAG data structure to represent the world more compactly: instead of storing the same subtrees in the Octrees multiple times, at the first step we track repetitions to reduce memory footprint: in some test Perlin world, we found a 99% reduction in memory footprint for a 8192 node tree. We used bit packing extensively in the code to represent the internal states of the nodes more efficiently: 4 bytes was the natural choice, as the GPU would not allow for smaller voxel representation. We used one for child indices, one for type, then another for subtype and the last for voxel quantity. Interpretation depends on the voxel type: water's quantity means water level, while the vegetation subtype distinguishes shrubs, wood, grass or seaweed. For the scheduler, we opted for a per-chunk sparse structure based on hashmaps using fast hashing methods, as it is memory efficient and much faster than Rust's cryptographically secure default hash.

= Features, Future Improvements

The project hosts a large variety of technical optimizations in the generation, fetching and update of the voxels: bit packing is heavily used, as well as deduplication and low-level improvements in key areas, as guided by the perf profiler and the cargo-flamegraph script. There is also a high degree of graphical subtlety in the GPU shaders, particularly involving water, which has reflection, refraction and warp effects.

In the code, we also some used meta-programming technique to produce utility functions dynamically, in order to guarantee the ability to extend the update rules with new world generation, which are parsed at pre- The automata rules are loosely hardcoded: it is possible to quickly define new behaviors and voxels by simply creating a new world type as a `.rs` file in the `src/world_gen/` folder. This involves defining the world generation function and defining new voxels and voxel colors. Using an extended macro system, new code is dynamically produced to define the user menu and handle all customizations, such as passing voxel colors to the GPU.

#align(center)[
  #figure(
    image("img/muddy_river_bank.png", width: 100%),
    numbering: none,
    caption: [
      #set text(style: "italic")
      Mountain riverside
    ],
  )
]

Some extensions to the codebase would involve looking into parallelizing the simulation ticks to improve performance and potentially create even more complex rulesets. Moreover, a different implementation of the water logic may help improve its behavior, as current rules produce "melting ice-cube" behavior, which does not look real enough, especially when comparing its behavior with the other voxels, which "sprout" and "die" at a much higher rate. Additionally, researching how to apply some rule over larger uniform areas of the voxel octree taking advantage of sparsity to improve performance.
