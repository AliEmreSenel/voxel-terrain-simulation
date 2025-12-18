
// ---------- Camera UBO ----------
struct Camera {
  inv_view_proj : mat4x4<f32>,
  cam_pos : vec3<f32>, // xyz + pad
  render_mode: u32,
};
@group(0) @binding(0) var<uniform> UCam : Camera;

// ---------- World UBO (no padding; 16 bytes total) ----------
struct World {
  root_size   : f32,
  root_index  : u32,
  node_count  : u32,
  child_count : u32,
};
@group(0) @binding(1) var<uniform> UWorld : World;

// ---------- Nodes/Children storage ----------
struct Node {
  first_child : u32,   // index into Child[]
  data : u32,          // tag: u8, mask: u8, value: u16
};
@group(0) @binding(2) var<storage, read> Nodes   : array<Node>;
@group(0) @binding(3) var<storage, read> Child   : array<u32>;
@group(0) @binding(4) var<storage, read> Palette : array<vec4<f32>>;

// ---------- Lighting UBO (2 * vec4 = 32 bytes, explicit; avoids padding pitfalls) ----------
struct Lighting {
  sun_dir            : vec4<f32>, // xyz normalized, w unused
  sun_col_intensity  : vec4<f32>, // rgb color, a = intensity
};
@group(0) @binding(5) var<uniform> ULight : Lighting;

// ---------- Post / Fog UBO ----------
struct Post {
  fog_color : vec4<f32>,           // rgb + pad
  params0   : vec4<f32>,           // x=density, y=start, z=exposure, w=gamma
  params1   : vec4<f32>,           // x=max_dist, y=vignette_strength, z/w reserved
};
@group(0) @binding(6) var<uniform> UPost : Post;
// ---------- Fullscreen triangle ----------
struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VSOut {
  var p = array<vec2<f32>,3>(
    vec2<f32>(-1.0, -3.0),
    vec2<f32>( 3.0,  1.0),
    vec2<f32>(-1.0,  1.0)
  );
  let uv = (p[vid] * 0.5 + vec2<f32>(0.5,0.5));
  return VSOut(vec4<f32>(p[vid], 0.0, 1.0), uv);
}

// ---------- Ray/AABB helpers ----------
fn intersect_aabb_preinv(ro: vec3<f32>, inv: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
  let t0 = (bmin - ro) * inv;
  let t1 = (bmax - ro) * inv;
  let tmin = max(max(min(t0.x,t1.x), min(t0.y,t1.y)), min(t0.z,t1.z));
  let tmax = min(min(max(t0.x,t1.x), max(t0.y,t1.y)), max(t0.z,t1.z));
  return vec2<f32>(tmin, tmax);
}
fn aabb_segment_hit(seg: vec2<f32>) -> bool {
  return seg.y >= max(seg.x, 0.0);
}
fn rank_bits_masked(mask8: u32, upto_oct: u32) -> u32 {
  // mask8: low 8 bits encode children
  let before = mask8 & ((1u << upto_oct) - 1u);
  return countOneBits(before);
}

fn lod_should_stop(node_size: f32, tmin: f32) -> bool {
  let lod_scale = UPost.params1.z;
  if (lod_scale <= 0.0) {
    return false;
  }

  let lod_min_size = max(UPost.params1.w, 1.0);
  let dist = max(tmin, 0.0);

  let limit = max(lod_min_size, dist * lod_scale);

  return node_size <= limit;
}
const STACK_SIZE : i32 = 32;

struct StackEntry {
  idx  : u32,       // node index
  bmin : vec3<f32>, // box min
  size : f32,       // edge length of this node’s cube
  tmin : f32,       // ray segment within this node
  tmax : f32
};

fn push(S: ptr<function, array<StackEntry, STACK_SIZE>>, sp: ptr<function, i32>, e: StackEntry) {
    (*S)[*sp] = e;
    *sp = *sp + 1;
}

fn pop(S: ptr<function, array<StackEntry, STACK_SIZE>>, sp: ptr<function, i32>) -> StackEntry {
  *sp = *sp - 1;
  return (*S)[*sp];
}


// ---------- Small integer hash -> [0,1) ----------
fn hash_u32(x: u32) -> u32 {
  var h = x;
  h ^= h >> 16u;  h *= 0x7feb352du;
  h ^= h >> 15u;  h *= 0x846ca68bu;
  h ^= h >> 16u;
  return h;
}
fn hash3_u32(p: vec3<u32>) -> u32 {
  var h = p.x * 0x8da6b343u;
  h ^= p.y * 0xd8163841u;
  h ^= p.z * 0xcb1ab31fu;
  return hash_u32(h);
}
fn hash01_from_u32(h: u32) -> f32 { return f32(h) * (1.0 / 4294967296.0); }

const HASH_CELL_SIZE      : f32 = 1.0;               // tune to taste
const HASH_CELL_INV       : f32 = 1.0 / HASH_CELL_SIZE;

fn Heat(x: f32) -> vec3<f32> {
  let t = clamp(x, 0.0, 1.0) * 3.0;
  return sin(t - vec3<f32>(1.0, 2.0, 3.0)) * 0.5 + 0.5;
}

fn aces_approx(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x*(a*x + b)) / (x*(c*x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Exponential depth-fog factor (0 = no fog, 1 = full fog)
fn fog_factor(dist: f32) -> f32 {
  let density   = UPost.params0.x;
  let start     = UPost.params0.y;
  let max_dist  = UPost.params1.x;
  let t = clamp(dist - start, 0.0, max_dist);
  return clamp(1.0 - exp(-density * t), 0.0, 1.0);
}

fn apply_post(col_in: vec3<f32>, dist: f32, uv: vec2<f32>) -> vec3<f32> {
  // Depth fog blend
  let f = fog_factor(dist);
  let fogged = mix(col_in, UPost.fog_color.xyz, f);

  // Photographic exposure (Reinhard-like via ACES curve; exposure pre-scale)
  let exposure = UPost.params0.z;
  let mapped   = aces_approx(fogged * exposure);

  // Optional gamma (keep 1.0 if the target is sRGB)
  let gamma = max(UPost.params0.w, 1e-6);
  var outc = pow(mapped, vec3<f32>(1.0 / gamma));

  // Vignette (simple, center-preserving)
  let v = uv * (vec2<f32>(1.0) - uv);               // 0 at edges, 0.25 at center
  let vignette = UPost.params1.y;
  let vig = mix(1.0 - vignette, 1.0, (v.x * v.y) * 16.0 /* remap to ~[0..1] */);
  outc *= vig;

  return outc;
}




fn trace_shadow(ro: vec3<f32>, rd: vec3<f32>) -> bool {
  let inv = 1.0 / rd;
  let bbox_min = vec3<f32>(0.0);
  let bbox_max = vec3<f32>(UWorld.root_size);
  let seg = intersect_aabb_preinv(ro, inv, bbox_min, bbox_max);
  if (!aabb_segment_hit(seg)) {
    return false;
  }

  var S: array<StackEntry, STACK_SIZE>;
  var sp: i32 = 0;
  push(&S, &sp, StackEntry(
    UWorld.root_index,
    bbox_min,
    UWorld.root_size,
    max(0.0, seg.x),
    seg.y
  ));

  loop {
    if (sp == 0) { break; }

    let e = pop(&S, &sp);

    let n    = Nodes[e.idx];
    let data = n.data;

    let is_leaf     = (data & 0x01000000u) != 0u;
    let is_internal = (data & 0x02000000u) != 0u;

    // LOD leaf in shadow pass as well
    let lod_leaf = is_internal && lod_should_stop(e.size, e.tmin);

    // Any leaf or LOD leaf along the shadow ray fully occludes
    if (is_leaf || lod_leaf) {
      return true;
    }

    // Internal node
    if (is_internal) {
      let half = e.size * 0.5;
      let base = e.bmin;
      let childMask8 = (data >> 16u) & 0xFFu;

      for (var oct: u32 = 0u; oct < 8u; oct = oct + 1u) {
        if ((childMask8 & (1u << oct)) == 0u) {
          continue;
        }

        let ox = select(0.0, half, (oct & 1u) != 0u);
        let oy = select(0.0, half, (oct & 2u) != 0u);
        let oz = select(0.0, half, (oct & 4u) != 0u);
        let cmin = base + vec3<f32>(ox, oy, oz);
        let cmax = cmin + vec3<f32>(half);

        let isect = intersect_aabb_preinv(ro, inv, cmin, cmax);
        let t0 = max(isect.x, e.tmin);
        let t1 = min(isect.y, e.tmax);
        if (t1 >= max(t0, 0.0)) {
          let rank  = rank_bits_masked(childMask8, oct);
          let child = Child[n.first_child + rank];
          push(&S, &sp, StackEntry(child, cmin, half, t0, t1));
        }
      }
    }
  }

  return false;
}




// ---------- Fragment (primary ray + hard shadows) ----------
fn voxel_normal(
  ro     : vec3<f32>,
  rd     : vec3<f32>,
  inv_rd : vec3<f32>,
  bmin   : vec3<f32>,
  size   : f32
) -> vec3<f32> {
  let bmax = bmin + vec3<f32>(size, size, size);

  let t0v = (bmin - ro) * inv_rd;
  let t1v = (bmax - ro) * inv_rd;

  let tx0 = min(t0v.x, t1v.x);
  let ty0 = min(t0v.y, t1v.y);
  let tz0 = min(t0v.z, t1v.z);

  let t_enter = max(max(tx0, ty0), tz0);

  var nrm = vec3<f32>(0.0);
  if (t_enter == tx0) {
    nrm = vec3<f32>(select(1.0, -1.0, rd.x > 0.0), 0.0, 0.0);
  } else if (t_enter == ty0) {
    nrm = vec3<f32>(0.0, select(1.0, -1.0, rd.y > 0.0), 0.0);
  } else {
    nrm = vec3<f32>(0.0, 0.0, select(1.0, -1.0, rd.z > 0.0));
  }
  return nrm;
}




@fragment
fn fs_ray_octree(in: VSOut) -> @location(0) vec4<f32> {
  // Reconstruct view ray
  let ndc       = vec4<f32>(in.uv * 2.0 - 1.0, 1.0, 1.0);
  let world_far = (UCam.inv_view_proj * ndc);
  let p_far     = world_far.xyz / world_far.w;
  let ro        = UCam.cam_pos;
  let rd        = normalize(p_far - ro);
  let inv       = 1.0 / rd;

  // Root AABB
  let bbox_min = vec3<f32>(0.0);
  let bbox_max = vec3<f32>(UWorld.root_size);
  let world_seg = intersect_aabb_preinv(ro, inv, bbox_min, bbox_max);
  if (!aabb_segment_hit(world_seg)) {
    let s = clamp(dot(rd, vec3<f32>(0.0,1.0,0.0)) * 0.5 + 0.5, 0.0, 1.0);
    let sky = mix(vec3<f32>(0.06,0.08,0.12), vec3<f32>(0.30,0.45,0.70), s);
    let sky_post = apply_post(sky, 1e6, in.uv);
    return vec4<f32>(sky_post, 1.0);
  }

  // Stack
  var S : array<StackEntry, STACK_SIZE>;
  var sp: i32 = 0;
  var d : u32 = 0u;  // node visits for debug heat

  push(&S, &sp, StackEntry(
    UWorld.root_index,
    bbox_min,
    UWorld.root_size,
    max(0.0, world_seg.x),
    world_seg.y
  ));

  // First-hit record
  var hit_pal_idx : u32       = 0u;
  var hit_bmin    : vec3<f32> = vec3<f32>(0.0);
  var hit_size    : f32       = 0.0;
  var hit_t       : f32       = 0.0;
  var have_hit    : bool      = false;

  let L       = ULight.sun_dir.xyz;
  let sun_rgb = ULight.sun_col_intensity.xyz * ULight.sun_col_intensity.w;
  let ambient = vec3<f32>(0.08, 0.08, 0.08);

  // Traversal – only find first hit; no shading/compositing here
  loop {
    if (sp == 0) { break; }
    if (have_hit) { break; }

    let e = pop(&S, &sp);
    d += 1u;

    let n    = Nodes[e.idx];
    let data = n.data;

    let is_leaf     = (data & 0x01000000u) != 0u;
    let is_internal = (data & 0x02000000u) != 0u;

    // Per-node LOD decision (only meaningful on internal nodes)
    let lod_leaf = is_internal && lod_should_stop(e.size, e.tmin);

    // ---------- Leaf or LOD leaf (record first hit only) ----------
    if (is_leaf || lod_leaf) {
      let t_hit = max(e.tmin, 0.0);

      have_hit    = true;
      hit_t       = t_hit;
      hit_pal_idx = data & 0xFFFFu;
      hit_bmin    = e.bmin;
      hit_size    = e.size;

      continue;
    }

    // ---------- Internal node (traverse children) ----------
    if (is_internal) {
      let half_size  = e.size * 0.5;
      let half       = vec3<f32>(half_size, half_size, half_size);
      let base       = e.bmin;
      let childMask8 = (data >> 16u) & 0xFFu;

      // Collect child segments, sorted by t0 (near first)
      var tnear : array<f32, 8>;
      var tfar  : array<f32, 8>;
      var octant: array<u32, 8>;
      var cnt   : i32 = 0;

      for (var oct: u32 = 0u; oct < 8u; oct = oct + 1u) {
        if ((childMask8 & (1u << oct)) == 0u) {
          continue;
        }

        let ox = select(0.0, half.x, (oct & 1u) != 0u);
        let oy = select(0.0, half.y, (oct & 2u) != 0u);
        let oz = select(0.0, half.z, (oct & 4u) != 0u);
        let cmin = base + vec3<f32>(ox, oy, oz);
        let cmax = cmin + half;

        let isect = intersect_aabb_preinv(ro, inv, cmin, cmax);
        let t0 = max(isect.x, e.tmin);
        let t1 = min(isect.y, e.tmax);
        if (t1 >= max(t0, 0.0)) {
          // insertion sort by t0
          var i = cnt;
          while (i > 0 && tnear[i - 1] > t0) {
            tnear[i]   = tnear[i - 1];
            tfar[i]    = tfar[i - 1];
            octant[i]  = octant[i - 1];
            i -= 1;
          }
          tnear[i]  = t0;
          tfar[i]   = t1;
          octant[i] = oct;
          cnt += 1;
        }
      }

      // Push children far→near so they pop near→far
      for (var i: i32 = cnt - 1; i >= 0; i -= 1) {
        let oct = octant[i];

        let ox = select(0.0, half_size, (oct & 1u) != 0u);
        let oy = select(0.0, half_size, (oct & 2u) != 0u);
        let oz = select(0.0, half_size, (oct & 4u) != 0u);
        let cmin = base + vec3<f32>(ox, oy, oz);

        let rank  = rank_bits_masked(childMask8, oct);
        let child = Child[n.first_child + rank];

        push(&S, &sp, StackEntry(child, cmin, half_size, tnear[i], tfar[i]));

        if (i == 0) { break; }
      }
    }
  }

  // ---------- Resolve sky + post ----------

  let s = clamp(dot(rd, vec3<f32>(0.0,1.0,0.0)) * 0.5 + 0.5, 0.0, 1.0);
  let sky = mix(vec3<f32>(0.06,0.08,0.12), vec3<f32>(0.30,0.45,0.70), s);

  // No hit at all → sky (with post, unless heat debug)
  if (!have_hit) {
    if (UCam.render_mode == 2u) {
      // Heat-only debug if nothing hit
      return vec4<f32>(Heat(f32(d) / 128.0), 0.0);
    }
    let sky_post = apply_post(sky, 1e6, in.uv);
    return vec4<f32>(sky_post, 1.0);
  }

  // ---------- Shading for first hit only (outside traversal loop) ----------

  // Albedo from palette, ignore alpha completely
  var albedo = Palette[hit_pal_idx].xyz;

  // Jitter (same logic as before, but done once)
  let center = hit_bmin + vec3<f32>(hit_size * 0.5);
  let g = vec3<u32>(
    u32(floor(center.x * HASH_CELL_INV)),
    u32(floor(center.y * HASH_CELL_INV)),
    u32(floor(center.z * HASH_CELL_INV))
  );
  let j = hash01_from_u32(hash3_u32(g)) - 0.5;
  let strength: f32 = 0.28;
  let jitter = 1.0 + strength * j;
  albedo = clamp(albedo * jitter, vec3<f32>(0.0), vec3<f32>(1.0));

  // Normal from hit voxel
  let nrm = voxel_normal(ro, rd, inv, hit_bmin, hit_size);

  // Shadow ray
  let vox_size_vec = vec3<f32>(hit_size, hit_size, hit_size);
  let eps = max(1e-3, 1e-3 * max(max(vox_size_vec.x, vox_size_vec.y), vox_size_vec.z));
  let occluded = trace_shadow(ro + rd * hit_t + nrm * eps, L);

  let NdotL     = max(dot(nrm, L), 0.0);
  let shadowMul = select(1.0, 0.0, occluded);

  let lit = ambient * albedo
          + shadowMul * NdotL * sun_rgb * albedo;

  // Heat / debug mode: modulate lit by heat, computed after traversal
  if (UCam.render_mode == 2u) {
    let heat = Heat(f32(d) / 128.0);
    return vec4<f32>(lit * heat, 1.0);
  }

  let dist = hit_t;

  if (UCam.render_mode == 0u) {
    // Full post: fog + exposure + gamma + vignette
    let col = apply_post(lit, dist, in.uv);
    return vec4<f32>(col, 1.0);
  } else {
    // Mode 1: raw lit color, no post
    return vec4<f32>(lit, 1.0);
  }
}
