// ==========================================================
// UNIFORMS & STORAGE
// ==========================================================

struct Camera {
  inv_view_proj : mat4x4<f32>,
  cam_pos       : vec3<f32>,
  render_mode   : u32,
};
@group(0) @binding(0) var<uniform> UCam : Camera;

struct World {
  root_size   : f32,
  root_index  : u32,
  node_count  : u32,
  child_count : u32,
};
@group(0) @binding(1) var<uniform> UWorld : World;

struct Node {
  first_child : u32,
  data        : u32,
};
@group(0) @binding(2) var<storage, read> Nodes   : array<Node>;
@group(0) @binding(3) var<storage, read> Child   : array<u32>;
@group(0) @binding(4) var<storage, read> Palette : array<vec4<f32>>;

struct Lighting {
  sun_dir           : vec4<f32>,
  sun_col_intensity : vec4<f32>,
};
@group(0) @binding(5) var<uniform> ULight : Lighting;

struct Post {
  fog_color : vec4<f32>,
  params0   : vec4<f32>,
  params1   : vec4<f32>,
};
@group(0) @binding(6) var<uniform> UPost : Post;

struct Screen {
  resolution : vec2<u32>,
  _pad       : vec2<u32>,
};
@group(0) @binding(7) var<uniform> UScreen : Screen;

@group(0) @binding(8) var out_tex : texture_storage_2d<rgba16float, write>;

// ==========================================================
// CONSTANTS & HELPERS
// ==========================================================

const STACK_SIZE : i32 = 24;
const HASH_CELL_INV  : f32 = 1.0;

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

fn hash01_from_u32(h: u32) -> f32 {
  return f32(h) * (1.0 / 4294967296.0);
}

// ==========================================================
// COLOR / POST UTILS
// ==========================================================

fn Heat(x: f32) -> vec3<f32> {
  let t = clamp(x, 0.0, 1.0) * 3.0;
  return sin(t - vec3<f32>(1.0, 2.0, 3.0)) * 0.5 + 0.5;
}

fn aces_approx(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn fog_factor(dist: f32) -> f32 {
  let density  = UPost.params0.x;
  let start    = UPost.params0.y;
  let max_dist = UPost.params1.x;
  let t = clamp(dist - start, 0.0, max_dist);
  return clamp(1.0 - exp(-density * t), 0.0, 1.0);
}

fn apply_post(col_in: vec3<f32>, dist: f32, uv: vec2<f32>, use_fog: bool) -> vec3<f32> {
  var color = col_in;
  if (use_fog) {
      let f = fog_factor(dist);
      color = mix(color, UPost.fog_color.xyz, f);
  }
  let exposure = UPost.params0.z;
  let mapped   = aces_approx(color * exposure);
  let gamma = max(UPost.params0.w, 1e-6);
  var outc  = pow(mapped, vec3<f32>(1.0 / gamma));
  let v = uv * (vec2<f32>(1.0) - uv);
  let vignette = UPost.params1.y;
  let vig = mix(1.0 - vignette, 1.0, (v.x * v.y) * 16.0);
  outc *= vig;
  return outc;
}

// ==========================================================
// RAY & INTERSECTION
// ==========================================================

struct Ray {
  ro     : vec3<f32>,
  rd     : vec3<f32>,
  inv_rd : vec3<f32>,
  mask   : u32,
};

fn intersect_aabb_preinv(ro: vec3<f32>, inv: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
  let t0 = (bmin - ro) * inv;
  let t1 = (bmax - ro) * inv;
  let tmin = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
  let tmax = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
  return vec2<f32>(tmin, tmax);
}

fn aabb_segment_hit(seg: vec2<f32>) -> bool {
  return seg.y >= max(seg.x, 0.0);
}

fn lod_should_stop(node_size: f32, tmin: f32) -> bool {
  let lod_scale   = UPost.params1.z;
  let lod_min_raw = UPost.params1.w;
  let lod_min     = max(lod_min_raw, 1.0);
  let dist        = max(tmin, 0.0);
  let limit       = max(lod_min, dist * lod_scale);
  let enabled     = lod_scale > 0.0;
  return enabled && node_size <= limit;
}

fn voxel_normal(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, size: f32) -> vec3<f32> {
  let center = bmin + size * 0.5;
  let d      = (ro - center);
  let ad     = abs(d);

  let m = max(ad.x, max(ad.y, ad.z));

  return vec3<f32>(
    select(0.0, sign(d.x), ad.x >= m - 1e-5),
    select(0.0, sign(d.y), ad.y >= m - 1e-5),
    select(0.0, sign(d.z), ad.z >= m - 1e-5)
  );
}

// ==========================================================
// OCTREE TRAVERSAL
// ==========================================================

struct StackEntry {
  idx  : u32,
  bmin : vec3<f32>,
  size : f32,
  tmin : f32,
  tmax : f32,
};

struct HitInfo {
  hit      : bool,
  t        : f32,
  box_min  : vec3<f32>,
  box_size : f32,
  cell     : u32,
  depth    : u32,
};

// ----------------------------------------------------------
// Primary Ray: Needs sorting (Near -> Far)
// ----------------------------------------------------------
fn trace_voxel_hit(ray: Ray, seg: vec2<f32>) -> HitInfo {
  var info : HitInfo;
  info.hit = false;
  info.t   = 1e6;
  info.depth = 0u;

  if (!aabb_segment_hit(seg)) { return info; }

  var S : array<StackEntry, STACK_SIZE>;
  var sp : i32 = 0;

  S[0] = StackEntry(UWorld.root_index, vec3<f32>(0.0), UWorld.root_size, max(0.0, seg.x), seg.y);
  sp = 1;

  var nodesVisited : u32 = 0u;

  loop {
    if (sp <= 0) { break; }
    sp -= 1;
    let e = S[sp];

    nodesVisited += 1u;
    let n    = Nodes[e.idx];
    let data = n.data;

    let is_leaf     = (data & 0x01000000u) != 0u;
    let is_internal = (data & 0x02000000u) != 0u;
    let lod_leaf    = is_internal && lod_should_stop(e.size, e.tmin);

    if (is_leaf || lod_leaf) {
      info.hit      = true;
      info.t        = max(e.tmin, 0.0);
      info.box_min  = e.bmin;
      info.box_size = e.size;
      info.cell     = data & 0xFFFFu;
      info.depth    = nodesVisited;
      return info;
    }

    if (is_internal) {
      let half_size = e.size * 0.5;
      let center    = e.bmin + vec3<f32>(half_size);
      let childMask = (data >> 16u) & 0xFFu;
      let tc = (center - ray.ro) * ray.inv_rd;

      // Primary rays MUST iterate in reverse-order (Far -> Near) to push Near last.
      // We loop 7..0 logical indices.
      for (var i = 7; i >= 0; i--) {
        let logical_idx = u32(i);
        let oct_idx     = logical_idx ^ ray.mask; // Determine physical child

        if ((childMask & (1u << oct_idx)) == 0u) { continue; }

        // Determine side of split plane for T-interval calculation
        // This math relies on the logical index (since logical bit 0 == Near)
        var t0c = e.tmin;
        var t1c = e.tmax;

        if ((logical_idx & 1u) == 0u) { t1c = min(t1c, tc.x); } else { t0c = max(t0c, tc.x); }
        if ((logical_idx & 2u) == 0u) { t1c = min(t1c, tc.y); } else { t0c = max(t0c, tc.y); }
        if ((logical_idx & 4u) == 0u) { t1c = min(t1c, tc.z); } else { t0c = max(t0c, tc.z); }

        if (t1c >= t0c && t1c >= 0.0) {
          let ox = select(0.0, half_size, (oct_idx & 1u) != 0u);
          let oy = select(0.0, half_size, (oct_idx & 2u) != 0u);
          let oz = select(0.0, half_size, (oct_idx & 4u) != 0u);
          let cmin = e.bmin + vec3<f32>(ox, oy, oz);

          let mask_below = childMask & ((1u << oct_idx) - 1u);
          let child_ptr  = n.first_child + countOneBits(mask_below);

          S[sp] = StackEntry(Child[child_ptr], cmin, half_size, t0c, t1c);
          sp += 1;
        }
      }
    }
  }
  info.depth = nodesVisited;
  return info;
}

// ----------------------------------------------------------
// Shadow Ray: Order does NOT matter
// ----------------------------------------------------------
fn trace_shadow(ro: vec3<f32>, rd: vec3<f32>) -> bool {
  let inv_rd = 1.0 / rd;

  let mask   = (select(0u, 1u, rd.x < 0.0) | select(0u, 2u, rd.y < 0.0) | select(0u, 4u, rd.z < 0.0));

  let t_world = intersect_aabb_preinv(ro, inv_rd, vec3<f32>(0.0), vec3<f32>(UWorld.root_size));

  if (t_world.y < max(t_world.x, 0.0)) { return false; }

  let t_min = max(t_world.x, 0.0);
  let t_end = min(t_world.y, UPost.params1.x);

  if (t_min >= t_end) { return false; }

  var S : array<StackEntry, STACK_SIZE>;
  var sp = 0;
  S[0] = StackEntry(UWorld.root_index, vec3<f32>(0.0), UWorld.root_size, t_min, t_end);
  sp = 1;

  loop {
    if (sp <= 0) { return false; }
    sp -= 1;
    let e = S[sp];

    let n = Nodes[e.idx];

    if ((n.data & 0x01000000u) != 0u) {
        return true;
    }

    if ((n.data & 0x02000000u) != 0u) {
      let half_size = e.size * 0.5;
      let center    = e.bmin + vec3<f32>(half_size);
      let childMask = (n.data >> 16u) & 0xFFu;
      let tc        = (center - ro) * inv_rd;

      // Unsorted Physical Loop (0..7)
      for (var oct_idx = 0u; oct_idx < 8u; oct_idx++) {
        if ((childMask & (1u << oct_idx)) == 0u) { continue; }

        let process_mask = oct_idx ^ mask;

        var t0c = e.tmin;
        var t1c = e.tmax;

        if ((process_mask & 1u) == 0u) { t1c = min(t1c, tc.x); } else { t0c = max(t0c, tc.x); }
        if ((process_mask & 2u) == 0u) { t1c = min(t1c, tc.y); } else { t0c = max(t0c, tc.y); }
        if ((process_mask & 4u) == 0u) { t1c = min(t1c, tc.z); } else { t0c = max(t0c, tc.z); }

        if (t1c >= t0c && t1c >= 0.0) {
           let ox = select(0.0, half_size, (oct_idx & 1u) != 0u);
           let oy = select(0.0, half_size, (oct_idx & 2u) != 0u);
           let oz = select(0.0, half_size, (oct_idx & 4u) != 0u);
           let cmin = e.bmin + vec3<f32>(ox, oy, oz);

           let mask_below = childMask & ((1u << oct_idx) - 1u);
           let child_ptr = n.first_child + countOneBits(mask_below);
           S[sp] = StackEntry(Child[child_ptr], cmin, half_size, t0c, t1c);
           sp += 1;
        }
      }
    }
  }
  return false;
}

// ==========================================================
// SHADING
// ==========================================================

fn make_primary_ray(uv: vec2<f32>) -> Ray {
  let ndc       = vec4<f32>(uv * 2.0 - 1.0, 1.0, 1.0);
  let world_far = UCam.inv_view_proj * ndc;
  let p_far     = world_far.xyz / world_far.w;
  let ro        = UCam.cam_pos;
  let rd        = normalize(p_far - ro);
  let inv       = 1.0 / rd;
  let mask      = (select(0u, 1u, rd.x < 0.0) | select(0u, 2u, rd.y < 0.0) | select(0u, 4u, rd.z < 0.0));
  return Ray(ro, rd, inv, mask);
}

fn compute_sky(rd: vec3<f32>) -> vec3<f32> {
  let s = clamp(dot(rd, vec3<f32>(0.0, 1.0, 0.0)) * 0.5 + 0.5, 0.0, 1.0);
  var col = mix(vec3<f32>(0.06, 0.08, 0.12), vec3<f32>(0.30, 0.45, 0.70), s);
  let L = normalize(ULight.sun_dir.xyz);
  let sunCos = clamp(dot(rd, L), 0.0, 1.0);
  let disk = smoothstep(0.99985, 0.99997, sunCos);
  let halo = pow(sunCos, 64.0);
  col += (ULight.sun_col_intensity.xyz * ULight.sun_col_intensity.w) * (disk * 2.0 + halo * 0.15);
  return col;
}

fn shade_voxel(ray: Ray, hit: HitInfo) -> vec3<f32> {
  let pal_idx = pal_index_from_cell(hit.cell);
  var albedo  = Palette[pal_idx].xyz;
  let q  = f32(ca_qty(hit.cell));
  let gain = 0.85 + 0.30 * (q / f32(QTY_MASK));
  albedo = clamp(albedo * gain, vec3<f32>(0.0), vec3<f32>(1.0));

  let g = vec3<u32>(
    u32(hit.box_min.x * HASH_CELL_INV),
    u32(hit.box_min.y * HASH_CELL_INV),
    u32(hit.box_min.z * HASH_CELL_INV)
  );
  let j = hash01_from_u32(hash3_u32(g)) - 0.5;
  albedo = clamp(albedo * (1.0 + 0.28 * j), vec3<f32>(0.0), vec3<f32>(1.0));

  let hit_pos = ray.ro + ray.rd * hit.t;
  let nrm = voxel_normal(hit_pos, ray.rd, hit.box_min, hit.box_size);
  let eps = max(1e-4, 1e-3 * hit.box_size);
  let L       = normalize(ULight.sun_dir.xyz);
  let NdotL = max(dot(nrm, L), 0.0);
  var shadowMul = 1.0;
  if (NdotL > 0.0) {
      if (trace_shadow(hit_pos + nrm * eps, L)) { shadowMul = 0.0; }
  }
  let ambient = vec3<f32>(0.08);
  let sun_rgb = ULight.sun_col_intensity.xyz * ULight.sun_col_intensity.w;
  return ambient * albedo + shadowMul * NdotL * sun_rgb * albedo;
}

struct HitResult {
  color : vec3<f32>,
  dist  : f32,
  heat  : f32,
  hit   : bool,
};

fn shade_primary(uv: vec2<f32>) -> HitResult {
  let ray = make_primary_ray(uv);
  let sky = compute_sky(ray.rd);
  let world_seg = intersect_aabb_preinv(ray.ro, ray.inv_rd, vec3<f32>(0.0), vec3<f32>(UWorld.root_size));

  var res : HitResult;
  res.color = sky;
  res.dist  = 1e6;
  res.heat  = 0.0;
  res.hit   = false;

  if (aabb_segment_hit(world_seg)) {
      let hit = trace_voxel_hit(ray, world_seg);
      res.heat = f32(hit.depth) / 128.0;
      if (hit.hit) {
          let entry_t    = max(world_seg.x, 0.0);
          let dist       = clamp(hit.t - entry_t, 0.0, max(0.0, world_seg.y - entry_t));
          res.color = shade_voxel(ray, hit);
          res.dist  = dist;
          res.hit   = true;
      }
  }
  return res;
}

fn pixel_uv(gid: vec3<u32>) -> vec2<f32> {
  let res   = vec2<f32>(f32(UScreen.resolution.x), f32(UScreen.resolution.y));
  return (vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5)) / res;
}

// ==========================================================
// KERNELS
// ==========================================================

@compute @workgroup_size(8, 8, 1)
fn cs_mode0(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= UScreen.resolution.x || gid.y >= UScreen.resolution.y) { return; }
  let uv   = pixel_uv(gid);
  let base = shade_primary(uv);
  let col = apply_post(base.color, base.dist, uv, base.hit);
  textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(col, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_mode1(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= UScreen.resolution.x || gid.y >= UScreen.resolution.y) { return; }
  let uv   = pixel_uv(gid);
  let base = shade_primary(uv);
  textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(base.color, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_mode2(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= UScreen.resolution.x || gid.y >= UScreen.resolution.y) { return; }
  let uv   = pixel_uv(gid);
  let base = shade_primary(uv);
  let heat_col = Heat(base.heat);
  let col = select(heat_col, base.color * heat_col, base.hit);
  textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(col, 1.0));
}
