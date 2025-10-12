
struct Camera {
  inv_view_proj : mat4x4<f32>,
  cam_pos : vec4<f32>, // xyz + pad
};
@group(0) @binding(0) var<uniform> UCam : Camera;

struct World {
  root_size   : f32,
  _pad0       : vec3<f32>,
  root_index  : u32,
  node_count  : u32,
  child_count : u32,
  _pad1       : u32,
};
@group(0) @binding(1) var<uniform> UWorld : World;

struct Node {
  tag         : u32,   // 1=leaf, 2=internal
  mask        : u32,   // present children mask
  first_child : u32,   // index into children[]
  value       : u32,   // low 32 bits of voxel payload
};
@group(0) @binding(2) var<storage, read> Nodes : array<Node>;
@group(0) @binding(3) var<storage, read> Child : array<u32>;

// Fullscreen triangle VS via vertex_id
struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VSOut {
  var p = array<vec2<f32>,3>(
    vec2<f32>(-1.0, -3.0),
    vec2<f32>( 3.0,  1.0),
    vec2<f32>(-1.0,  1.0)
  );
  var uv = (p[vid] * 0.5 + vec2<f32>(0.5,0.5));
  return VSOut(vec4<f32>(p[vid], 0.0, 1.0), uv);
}

/* Ray / AABB helpers */
fn intersect_aabb(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
  let inv = 1.0 / rd;
  let t0 = (bmin - ro) * inv;
  let t1 = (bmax - ro) * inv;
  let tmin = max(max(min(t0.x,t1.x), min(t0.y,t1.y)), min(t0.z,t1.z));
  let tmax = min(min(max(t0.x,t1.x), max(t0.y,t1.y)), max(t0.z,t1.z));
  return vec2<f32>(tmin, tmax);
}

fn aabb_hit(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> bool {
  let t = intersect_aabb(ro, rd, bmin, bmax);
  return t.y >= max(t.x, 0.0);
}

fn child_octant_index(p: vec3<f32>, center: vec3<f32>) -> u32 {
  return (u32(p.x >= center.x)) |
         (u32(p.y >= center.y) << 1u) |
         (u32(p.z >= center.z) << 2u);
}

fn rank_bits(mask: u32, upto_oct: u32) -> u32 {
  // number of set bits in mask for octants < upto_oct
  let before = mask & ((1u << upto_oct) - 1u);
  return countOneBits(before);
}

struct StackEntry {
  idx: u32,
  bmin: vec3<f32>,
  bmax: vec3<f32>,
  tmin: f32,
  tmax: f32,
};

// Was: fn push(mut S: ptr<function, array<StackEntry, 48>>, mut sp: ptr<function, i32>, e: StackEntry)
fn push(S: ptr<function, array<StackEntry, 48>>, sp: ptr<function, i32>, e: StackEntry) {
  (*S)[*sp] = e;
  *sp = *sp + 1;
}

// Was: fn pop(mut S: ptr<function, array<StackEntry, 48>>, mut sp: ptr<function, i32>) -> StackEntry
fn pop(S: ptr<function, array<StackEntry, 48>>, sp: ptr<function, i32>) -> StackEntry {
  *sp = *sp - 1;
  return (*S)[*sp];
}


@fragment
fn fs_ray_octree(in: VSOut) -> @location(0) vec4<f32> {
  // Reconstruct view ray
  let ndc = vec4<f32>(in.uv*2.0-1.0, 1.0, 1.0);
  let world_far = (UCam.inv_view_proj * ndc);
  let p_far = world_far.xyz / world_far.w;
  let ro = UCam.cam_pos.xyz;
  let rd = normalize(p_far - ro);

  let bbox_min = vec3<f32>(0.0);
  let bbox_max = vec3<f32>(UWorld.root_size);

  if (!aabb_hit(ro, rd, bbox_min, bbox_max)) {
    // sky gradient
    let s = max(dot(normalize(rd), vec3<f32>(0.0,1.0,0.0)), 0.0);
    return vec4<f32>(mix(vec3<f32>(0.05,0.07,0.10), vec3<f32>(0.15,0.25,0.35), s), 1.0);
  }

  // Stack-based best-first traversal (approx):
  var S: array<StackEntry, 48>;
  var sp: i32 = 0;

  let root = UWorld.root_index;
  let root_entry = intersect_aabb(ro, rd, bbox_min, bbox_max);
  push(&S, &sp, StackEntry(root, bbox_min, bbox_max, root_entry.x, root_entry.y));

  var hit_t: f32 = 1e30;
  var hit_col: vec3<f32> = vec3<f32>(0.0);

  loop {
    if (sp == 0) { break; }
    let e = pop(&S, &sp);
    if (e.tmin > hit_t || e.tmax < 0.0) { continue; }

    let n = Nodes[e.idx];

    if (n.tag == 1u) {
      // solid block; treat as filled cube
      hit_t = max(e.tmin, 0.0);
      // simple color from value (low 32 bits): hash to a pastel
      let v = f32(n.value);
      hit_col = 0.5 + 0.5 * vec3<f32>(
        fract(sin(v*12.9898) * 43758.5453),
        fract(sin(v*78.233)  * 12345.6789),
        fract(sin(v*39.425)  * 98765.4321));
      break;
    }

    // Internal: test present children, queue by tNear
    if (n.tag == 2u) {
      let size = e.bmax - e.bmin;
      let half = size * 0.5;
      let base = e.bmin;

      // Gather up to 8 child hits in local arrays (insertion-sorted by tmin)
      var tnear: array<f32, 8>;
      var tfar: array<f32, 8>;
      var bmins: array<vec3<f32>, 8>;
      var bmaxs: array<vec3<f32>, 8>;
      var child_idx: array<u32, 8>;
      var cnt: i32 = 0;

      for (var oct: u32 = 0u; oct < 8u; oct = oct + 1u) {
        if ((n.mask & (1u << oct)) == 0u) { continue; }
        let ox = select(0.0, half.x, (oct & 1u) != 0u);
        let oy = select(0.0, half.y, (oct & 2u) != 0u);
        let oz = select(0.0, half.z, (oct & 4u) != 0u);
        let cmin = base + vec3<f32>(ox, oy, oz);
        let cmax = cmin + half;

        let isect = intersect_aabb(ro, rd, cmin, cmax);
        if (isect.y >= max(isect.x, 0.0)) {
          // compute child index from compacted children array
          let rank = rank_bits(n.mask, oct);
          let child = Child[n.first_child + rank];
          // insertion sort (cnt <= 8)
          var i = cnt;
          while (i > 0 && tnear[i-1] > isect.x) {
            tnear[i] = tnear[i-1];
            tfar[i]  = tfar[i-1];
            bmins[i] = bmins[i-1];
            bmaxs[i] = bmaxs[i-1];
            child_idx[i] = child_idx[i-1];
            i -= 1;
          }
          tnear[i] = isect.x; tfar[i] = isect.y;
          bmins[i] = cmin; bmaxs[i] = cmax;
          child_idx[i] = child;
          cnt += 1;
        }
      }

      // push far-to-near so near pops first
      for (var i: i32 = cnt - 1; i >= 0; i -= 1) {
        if (tnear[i] > hit_t) { continue; }
        push(&S, &sp, StackEntry(child_idx[i], bmins[i], bmaxs[i], tnear[i], tfar[i]));
        if (i == 0) { break; } // WGSL for-loop with i32 needs guard
      }
    }
  }

  if (hit_t < 1e29) {
    // simple shading: lambert vs. up-direction fake light + distance fog
    let hit_p = ro + rd * hit_t;
    let nrm = normalize(vec3<f32>(0.5) - fract(hit_p * 1.0)); // fake normal via triplanar-ish
    let l = normalize(vec3<f32>(0.4, 0.9, 0.2));
    let diff = clamp(dot(nrm, l), 0.1, 1.0);
    let fog = clamp(1.0 - exp(-hit_t / (UWorld.root_size * 0.75)), 0.0, 1.0);
    let col = mix(hit_col * diff, vec3<f32>(0.6,0.8,1.0), fog*0.6);
    return vec4<f32>(col, 1.0);
  }

  // background
  let s = max(dot(normalize(rd), vec3<f32>(0.0,1.0,0.0)), 0.0);
  return vec4<f32>(mix(vec3<f32>(0.05,0.07,0.10), vec3<f32>(0.15,0.25,0.35), s), 1.0);
}
