

// ---------- Camera UBO ----------
struct Camera {
  inv_view_proj : mat4x4<f32>,
  cam_pos       : vec3<f32>, // xyz + pad
  render_mode   : u32,
};
@group(0) @binding(0) var<uniform> UCam : Camera;

// ---------- World UBO ----------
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
  data        : u32,   // tag: u8, mask: u8, value: u16
};
@group(0) @binding(2) var<storage, read> Nodes   : array<Node>;
@group(0) @binding(3) var<storage, read> Child   : array<u32>;
@group(0) @binding(4) var<storage, read> Palette : array<vec4<f32>>;

// ---------- Lighting UBO ----------
struct Lighting {
  sun_dir           : vec4<f32>, // xyz normalized, w unused
  sun_col_intensity : vec4<f32>, // rgb color, a = intensity
};
@group(0) @binding(5) var<uniform> ULight : Lighting;

// ---------- Post / Fog UBO ----------
struct Post {
  fog_color : vec4<f32>, // rgb + pad
  params0   : vec4<f32>, // x=density, y=start, z=exposure, w=gamma
  params1   : vec4<f32>, // x=max_dist, y=vignette_strength, z=fog_strength, w=fog_power
};
@group(0) @binding(6) var<uniform> UPost : Post;

// ---------- Screen UBO ----------
struct Screen {
  resolution : vec2<u32>, // width, height
  _pad       : vec2<u32>,
};
@group(0) @binding(7) var<uniform> UScreen : Screen;

// ---------- Output storage texture ----------
@group(0) @binding(8) var out_tex : texture_storage_2d<rgba16float, write>;

// ==========================================================
// Helpers: Ray / AABB / stack
// ==========================================================

fn intersect_aabb_preinv(
  ro   : vec3<f32>,
  inv  : vec3<f32>,
  bmin : vec3<f32>,
  bmax : vec3<f32>
) -> vec2<f32> {
  let t0 = (bmin - ro) * inv;
  let t1 = (bmax - ro) * inv;
  let tmin = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
  let tmax = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
  return vec2<f32>(tmin, tmax);
}

fn aabb_segment_hit(seg: vec2<f32>) -> bool {
  return seg.y >= max(seg.x, 0.0);
}

fn rank_bits_masked(mask8: u32, upto_oct: u32) -> u32 {
  let before = mask8 & ((1u << upto_oct) - 1u);
  return countOneBits(before);
}

// LOD stop condition for internal nodes (kept branch-light)
fn lod_should_stop(node_size: f32, tmin: f32) -> bool {
  let lod_scale   = UPost.params1.z;
  let lod_min_raw = UPost.params1.w;
  let lod_min     = max(lod_min_raw, 1.0);
  let dist        = max(tmin, 0.0);
  let limit       = max(lod_min, dist * lod_scale);
  let enabled     = lod_scale > 0.0;
  return enabled && node_size <= limit;
}

const STACK_SIZE : i32 = 32;

struct StackEntry {
  idx  : u32,
  bmin : vec3<f32>,
  size : f32,
  tmin : f32,
  tmax : f32,
};

fn push(S: ptr<function, array<StackEntry, STACK_SIZE>>, sp: ptr<function, i32>, e: StackEntry) {
  (*S)[*sp] = e;
  *sp = *sp + 1;
}

fn pop(S: ptr<function, array<StackEntry, STACK_SIZE>>, sp: ptr<function, i32>) -> StackEntry {
  *sp = *sp - 1;
  return (*S)[*sp];
}

// ==========================================================
// Hash helpers
// ==========================================================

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

const HASH_CELL_SIZE : f32 = 1.0;
const HASH_CELL_INV  : f32 = 1.0 / HASH_CELL_SIZE;

// ==========================================================
// Color helpers (heat map + tone mapping + fog + vignette)
// ==========================================================

fn Heat(x: f32) -> vec3<f32> {
  let t = clamp(x, 0.0, 1.0) * 3.0;
  return sin(t - vec3<f32>(1.0, 2.0, 3.0)) * 0.5 + 0.5;
}

fn aces_approx(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn fog_factor(dist: f32) -> f32 {
  let density  = UPost.params0.x;
  let start    = UPost.params0.y;
  let max_dist = UPost.params1.x;
  let t = clamp(dist - start, 0.0, max_dist);
  return clamp(1.0 - exp(-density * t), 0.0, 1.0);
}

fn apply_post_no_fog(col_in: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
  let exposure = UPost.params0.z;
  let mapped   = aces_approx(col_in * exposure);

  let gamma = max(UPost.params0.w, 1e-6);
  var outc  = pow(mapped, vec3<f32>(1.0 / gamma));

  let v = uv * (vec2<f32>(1.0) - uv);
  let vignette = UPost.params1.y;
  let vig = mix(1.0 - vignette, 1.0, (v.x * v.y) * 16.0);
  outc *= vig;

  return outc;
}

fn apply_post(col_in: vec3<f32>, dist: f32, uv: vec2<f32>) -> vec3<f32> {
  let f      = fog_factor(dist);
  let fogged = mix(col_in, UPost.fog_color.xyz, f);

  let exposure = UPost.params0.z;
  let mapped   = aces_approx(fogged * exposure);

  let gamma = max(UPost.params0.w, 1e-6);
  var outc  = pow(mapped, vec3<f32>(1.0 / gamma));

  let v = uv * (vec2<f32>(1.0) - uv);
  let vignette = UPost.params1.y;
  let vig = mix(1.0 - vignette, 1.0, (v.x * v.y) * 16.0);
  outc *= vig;

  return outc;
}

// ==========================================================
// Ray + sky + normals
// ==========================================================

struct Ray {
  ro     : vec3<f32>,
  rd     : vec3<f32>,
  inv_rd : vec3<f32>,
};

fn make_primary_ray(uv: vec2<f32>) -> Ray {
  let ndc       = vec4<f32>(uv * 2.0 - 1.0, 1.0, 1.0);
  let world_far = UCam.inv_view_proj * ndc;
  let p_far     = world_far.xyz / world_far.w;
  let ro        = UCam.cam_pos;
  let rd        = normalize(p_far - ro);
  let inv       = 1.0 / rd;
  return Ray(ro, rd, inv);
}


fn compute_sky(rd: vec3<f32>) -> vec3<f32> {
  // Base sky gradient (your original)
  let s = clamp(dot(rd, vec3<f32>(0.0, 1.0, 0.0)) * 0.5 + 0.5, 0.0, 1.0);
  var col = mix(vec3<f32>(0.06, 0.08, 0.12), vec3<f32>(0.30, 0.45, 0.70), s);

  // --- Sun (disk + halo) ---
  // Use the same direction you use for lighting:
  // If your sun appears on the wrong side, change L to normalize(-ULight.sun_dir.xyz).
  let L = normalize(ULight.sun_dir.xyz);

  // How aligned the view ray is with the sun direction
  let sunCos = clamp(dot(rd, L), 0.0, 1.0);

  // Disk size in cosine space (bigger = fatter sun)
  // acos(0.99997) ≈ 0.44°, acos(0.99985) ≈ 0.99°
  let cosInner = 0.99997;
  let cosOuter = 0.99985;

  // Soft-edged disk
  let disk = smoothstep(cosOuter, cosInner, sunCos);

  // Wide halo/glow
  let halo = pow(sunCos, 64.0);

  // Sun radiance (matches your lighting setup)
  let sun_rgb = ULight.sun_col_intensity.xyz * ULight.sun_col_intensity.w;

  // Additive contribution (tweak multipliers to taste)
  col += sun_rgb * (disk * 2.0 + halo * 0.15);

  return col;
}


// Branchless voxel normal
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

  let ax = step(ty0, tx0) * step(tz0, tx0);
  let ay = (1.0 - ax) * step(tz0, ty0);
  let az = 1.0 - ax - ay;

  let sx = select(1.0, -1.0, rd.x > 0.0);
  let sy = select(1.0, -1.0, rd.y > 0.0);
  let sz = select(1.0, -1.0, rd.z > 0.0);

  return vec3<f32>(ax * sx, ay * sy, az * sz);
}

// ==========================================================
// Octree hit info + traversal
// ==========================================================

struct HitInfo {
  hit      : bool,
  t        : f32,
  box_min  : vec3<f32>,
  box_size : f32,
  cell     : u32,   // low 16 bits of node.data (encoded cell)
  depth    : u32,
};

fn trace_voxel_hit(ray: Ray, seg: vec2<f32>) -> HitInfo {
  var info : HitInfo;
  info.hit      = false;
  info.t        = 1e6;
  info.box_min  = vec3<f32>(0.0);
  info.box_size = 0.0;
  info.cell     = 0u;
  info.depth    = 0u;

  if (!aabb_segment_hit(seg)) {
    return info;
  }

  let bbox_min = vec3<f32>(0.0);

  var S  : array<StackEntry, STACK_SIZE>;
  var sp : i32 = 0;
  var nodesVisited : u32 = 0u;

  push(&S, &sp, StackEntry(
    UWorld.root_index,
    bbox_min,
    UWorld.root_size,
    max(0.0, seg.x),
    seg.y
  ));

  loop {
    if (sp == 0 || info.hit) {
      break;
    }

    let e = pop(&S, &sp);
    nodesVisited += 1u;

    let n    = Nodes[e.idx];
    let data = n.data;

    let is_leaf     = (data & 0x01000000u) != 0u;
    let is_internal = (data & 0x02000000u) != 0u;
    let lod_leaf    = is_internal && lod_should_stop(e.size, e.tmin);

    if (is_leaf || lod_leaf) {
      let t_hit = max(e.tmin, 0.0);
      info.hit      = true;
      info.t        = t_hit;
      info.box_min  = e.bmin;
      info.box_size = e.size;
      info.cell = data & 0xFFFFu;
      continue;
    }

    if (is_internal) {
      let half_size  = e.size * 0.5;
      let half       = vec3<f32>(half_size, half_size, half_size);
      let base       = e.bmin;
      let childMask8 = (data >> 16u) & 0xFFu;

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

        let isect = intersect_aabb_preinv(ray.ro, ray.inv_rd, cmin, cmax);
        let t0 = max(isect.x, e.tmin);
        let t1 = min(isect.y, e.tmax);
        if (t1 >= max(t0, 0.0)) {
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

      for (var i: i32 = cnt - 1; i >= 0; i -= 1) {
        let oct = octant[i];

        let ox = select(0.0, half_size, (oct & 1u) != 0u);
        let oy = select(0.0, half_size, (oct & 2u) != 0u);
        let oz = select(0.0, half_size, (oct & 4u) != 0u);
        let cmin = base + vec3<f32>(ox, oy, oz);

        let rank  = rank_bits_masked(childMask8, oct);
        let child = Child[n.first_child + rank];

        push(&S, &sp, StackEntry(child, cmin, half_size, tnear[i], tfar[i]));
        if (i == 0) {
          break;
        }
      }
    }
  }

  info.depth = nodesVisited;
  return info;
}

// ==========================================================
// Shadows (cheaper: clamped distance, no extra info)
// ==========================================================

fn trace_shadow(ro: vec3<f32>, rd: vec3<f32>) -> bool {
  let ray = Ray(ro, rd, 1.0 / rd);
  let bbox_min = vec3<f32>(0.0);
  let bbox_max = vec3<f32>(UWorld.root_size);
  let seg = intersect_aabb_preinv(ray.ro, ray.inv_rd, bbox_min, bbox_max);

  // Clamp shadow ray length to fog max distance (re-use UPost.params1.x)
  let seg_clamped = vec2<f32>(seg.x, min(seg.y, UPost.params1.x));

  let hit = trace_voxel_hit(ray, seg_clamped);
  return hit.hit;
}

// ==========================================================
// Shading
// ==========================================================

fn compute_heat(nodesVisited: u32) -> f32 {
  return f32(nodesVisited) / 128.0;
}

fn rgb_to_hsv(c: vec3<f32>) -> vec3<f32> {
  let K = vec4<f32>(0.0, -1.0/3.0, 2.0/3.0, -1.0);
  let p = select(vec4<f32>(c.bg, K.wz), vec4<f32>(c.gb, K.xy), c.b < c.g);
  let q = select(vec4<f32>(p.xyw, c.r), vec4<f32>(c.r, p.yzx), p.x < c.r);

  let d = q.x - min(q.w, q.y);
  let e = 1e-10;
  let h = abs(q.z + (q.w - q.y) / (6.0 * d + e));
  let s = d / (q.x + e);
  let v = q.x;
  return vec3<f32>(h, s, v);
}

fn hsv_to_rgb(hsv: vec3<f32>) -> vec3<f32> {
  let h = hsv.x;
  let s = hsv.y;
  let v = hsv.z;

  let K = vec4<f32>(1.0, 2.0/3.0, 1.0/3.0, 3.0);
  let p = abs(fract(vec3<f32>(h) + K.yzw) * 6.0 - vec3<f32>(K.w));
  return v * mix(vec3<f32>(K.x), clamp(p - vec3<f32>(K.x), vec3<f32>(0.0), vec3<f32>(1.0)), s);
}

fn shade_voxel(ray: Ray, hit: HitInfo) -> vec3<f32> {
  let pal_idx = pal_index_from_cell(hit.cell);
  var albedo  = Palette[pal_idx].xyz;

  let q  = f32(ca_qty(hit.cell));
  let qn = q / f32(QTY_MASK); // 0..1

  // brighten/darken within a small range
  let gain = 0.85 + 0.30 * qn;   // 0.85 .. 1.15
  albedo = clamp(albedo * gain, vec3<f32>(0.0), vec3<f32>(1.0));

  // Cheaper jitter: use box_min directly, no floor()
  let g = vec3<u32>(
    u32(hit.box_min.x * HASH_CELL_INV),
    u32(hit.box_min.y * HASH_CELL_INV),
    u32(hit.box_min.z * HASH_CELL_INV)
  );
  let j = hash01_from_u32(hash3_u32(g)) - 0.5;
  let strength: f32 = 0.28;
  let jitter = 1.0 + strength * j;
  albedo = clamp(albedo * jitter, vec3<f32>(0.0), vec3<f32>(1.0));

  let nrm = voxel_normal(ray.ro, ray.rd, ray.inv_rd, hit.box_min, hit.box_size);

  // Cheaper epsilon
  let eps = max(1e-3, 1e-3 * hit.box_size);

  let L       = normalize(ULight.sun_dir.xyz);
  let sun_rgb = ULight.sun_col_intensity.xyz * ULight.sun_col_intensity.w;
  let ambient = vec3<f32>(0.08, 0.08, 0.08);

  let hit_pos  = ray.ro + ray.rd * hit.t;
  let occluded = trace_shadow(hit_pos + nrm * eps, L);

  let NdotL     = max(dot(nrm, L), 0.0);
  let shadowMul = select(1.0, 0.0, occluded);

  let lit = ambient * albedo + shadowMul * NdotL * sun_rgb * albedo;
  return lit;
}

struct HitResult {
  color : vec3<f32>,
  dist  : f32,
  heat  : f32,
  hit   : bool,
};

fn shade_primary(uv: vec2<f32>) -> HitResult {
  let ray = make_primary_ray(uv);

  let bbox_min = vec3<f32>(0.0);
  let bbox_max = vec3<f32>(UWorld.root_size);
  let world_seg = intersect_aabb_preinv(ray.ro, ray.inv_rd, bbox_min, bbox_max);

  let sky = compute_sky(ray.rd);

  var res : HitResult;
  res.color = sky;
  res.dist  = 1e6;
  res.heat  = 0.0;
  res.hit   = false;

  if (!aabb_segment_hit(world_seg)) {
    return res;
  }

  let hit = trace_voxel_hit(ray, world_seg);
  res.heat = compute_heat(hit.depth);

  if (!hit.hit) {
    return res;
  }

  // Fog only accumulates inside world bounds (stops increasing when camera moves away)
  let entry_t    = max(world_seg.x, 0.0);
  let exit_t     = world_seg.y;
  let max_inside = max(0.0, exit_t - entry_t);
  let dist       = clamp(hit.t - entry_t, 0.0, max_inside);

  res.color = shade_voxel(ray, hit);
  res.dist  = dist;
  res.hit   = true;
  return res;
}

// ==========================================================
// Pixel helpers / modes
// ==========================================================


fn pixel_uv(gid: vec3<u32>) -> vec2<f32> {
  let res   = vec2<f32>(f32(UScreen.resolution.x), f32(UScreen.resolution.y));
  let pixel = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5);
  return pixel / res;
}

// ==========================================================
// Compute entry points (no switch, no shade_pixel)
// ==========================================================

// Mode 0: full post
@compute @workgroup_size(8, 8, 1)
fn cs_mode0(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= UScreen.resolution.x || gid.y >= UScreen.resolution.y) {
    return;
  }

  let uv   = pixel_uv(gid);
  let base = shade_primary(uv);

  // no fog on background
  let col = select(apply_post_no_fog(base.color, uv), apply_post(base.color, base.dist, uv), base.hit);

  textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(col, 1.0));
}

// Mode 1: raw lit / sky
@compute @workgroup_size(8, 8, 1)
fn cs_mode1(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= UScreen.resolution.x || gid.y >= UScreen.resolution.y) {
    return;
  }

  let uv   = pixel_uv(gid);
  let base = shade_primary(uv);
  let col  = base.color;

  textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(col, 1.0));
}

// Mode 2: heat / debug
@compute @workgroup_size(8, 8, 1)
fn cs_mode2(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= UScreen.resolution.x || gid.y >= UScreen.resolution.y) {
    return;
  }

  let uv   = pixel_uv(gid);
  let base = shade_primary(uv);

  let heat_col = Heat(base.heat);
  let col = select(heat_col, base.color * heat_col, base.hit);

  textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(col, 1.0));
}
