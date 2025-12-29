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
@group(0) @binding(2) var<storage, read> Nodes    : array<Node>;
@group(0) @binding(3) var<storage, read> Child    : array<u32>;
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

// ==========================================================
// WATER PHYSICS CONSTANTS
// ==========================================================
const WATER_ABSORB  : vec3<f32> = vec3<f32>(0.8, 0.15, 0.04);
const WATER_DENSITY : f32 = 0.4;

// ==========================================================
// UNDERWATER PHYSICS EXTENSION
// ==========================================================

fn get_water_scatter(rd: vec3<f32>, sun_dir: vec3<f32>, sun_col: vec3<f32>) -> vec3<f32> {
    let deep_color    = vec3<f32>(0.0, 0.05, 0.15);
    let shallow_color = vec3<f32>(0.0, 0.3, 0.4);

    let up_factor = smoothstep(-0.5, 0.5, rd.y);
    var scatter = mix(deep_color, shallow_color, up_factor);

    let sun_dot = max(dot(rd, sun_dir), 0.0);
    let sun_shaft = pow(sun_dot, 8.0) * 0.5;

    return scatter + (sun_col * sun_shaft * shallow_color);
}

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

// --- HSV Helpers for Subtype Darkening ---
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

fn get_cell_albedo(cell: u32) -> vec3<f32> {
  let ty  = ca_type(cell);
  let st  = ca_subtype(cell);
  let idx = pal_index_from_cell(cell);
  
  // Get base color from Palette
  // Index mapping: 0=Air, 1=Stone, 2=Dirt, 3=Veget, 4=Water
  var col = Palette[idx].xyz; 

  // --- DIRT SPECIAL HANDLING (Type 2) ---
  if (ty == 2u) {
      if (st == 1u) {
          // Mud: Wet, dark, sticky brown
          col = vec3<f32>(0.25, 0.18, 0.13);
      } else if (st == 2u) {
          // Sand: Pale beige/yellow
          col = vec3<f32>(0.82, 0.78, 0.55);
      } else if (st == 3u) {
          // Gravel: Greyish with a hint of blue/stone
          col = vec3<f32>(0.45, 0.45, 0.48);
      }
      // st == 0 (Soil) uses the default Palette[2] color
  }

  // --- VEGETATION SPECIAL HANDLING (Type 3) ---
  else if (ty == 3u) {
      if (st == 0u) {      
          // Decaying: Brownish/Dead grass
          col = vec3<f32>(0.55, 0.45, 0.25);
      } else if (st == 2u) { 
          // Sea Grass: Teal/Aqua
          col = vec3<f32>(0.0, 0.6, 0.55);
      } else if (st == 3u) { 
          // Shrub: Darker version of base grass
          col = col * 0.6; 
      } else if (st == 4u) { 
          // Log: Wood Brown
          col = vec3<f32>(0.36, 0.25, 0.15);
      } else if (st == 5u) { 
          // Leaf: Vibrant/Bright Green
          col = vec3<f32>(0.2, 0.75, 0.15);
      }
      // st == 1 (Land Grass) uses the default Palette[3] color
  }

  return col;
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
// AO HELPERS
// ==========================================================
fn get_tangent_basis(N: vec3<f32>) -> mat3x3<f32> {
    var up = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(N.y) > 0.999) { up = vec3<f32>(0.0, 0.0, 1.0); }
    let T = normalize(cross(up, N));
    let B = cross(N, T);
    return mat3x3<f32>(T, B, N);
}

// ==========================================================
// LIGHTING CALCULATION
// ==========================================================
fn calculate_lighting(
  pos: vec3<f32>,
  nrm: vec3<f32>,
  rd: vec3<f32>,
  cell_data: u32,
  edge_dist: f32,
  is_transparent: bool,
  do_shadows: bool
) -> vec3<f32> {

  // 1. GET COLOR BASED ON TYPE & SUBTYPE
  var albedo = get_cell_albedo(cell_data);

  // --- SEED 1: VOXEL ID (Stable per block) ---
  // We use this for Albedo variation so the "texture" doesn't shimmer.
  // We push slightly into the block (-nrm * 0.1) to get the integer coord of the voxel itself.
  let p_voxel = floor(pos - nrm * 0.1);
  let g_voxel = vec3<u32>(bitcast<vec3<i32>>(p_voxel));

  // Apply cheap noise to texture using voxel ID
  let j = hash01_from_u32(hash3_u32(g_voxel)) - 0.5;
  albedo = clamp(albedo * (1.0 + 0.02 * j), vec3<f32>(0.0), vec3<f32>(1.0));

  // --- NEW: EDGE DARKENING ---
  // If we are close to the edge of the voxel, darken slightly.
  // This visually separates blocks when they have identical normals.
  let edge_strength = smoothstep(0.85, 1.0, edge_dist);
  albedo *= (1.0 - edge_strength * 0.2);

  let L     = normalize(ULight.sun_dir.xyz);
  let NdotL = max(dot(nrm, L), 0.0);

  // --- AMBIENT OCCLUSION ---
  var occlusion = 0.0;
  if (!is_transparent) {
      var ao_samples = array<vec3<f32>, 6>(
          vec3<f32>(0.05, 0.0, 0.99),
          vec3<f32>(0.28, 0.28, 0.91),
          vec3<f32>(-0.3, 0.1, 0.94),
          vec3<f32>(0.1, -0.4, 0.90),
          vec3<f32>(-0.2, -0.2, 0.95),
          vec3<f32>(0.4, -0.1, 0.91)
      );

      let AO_RADIUS = 0.75;
      let basis = get_tangent_basis(nrm);

      // --- SEED 2: PIXEL POSITION (Varies per pixel) ---
      // We hash the exact floating point position (bitcast to u32).
      // This gives every pixel on the face a unique random rotation, fixing the "single shadow" look.
      // We mix in the normal to ensure corners don't have identical seeds.
      let p_bits = bitcast<vec3<u32>>(pos);
      let n_bits = bitcast<vec3<u32>>(nrm);
      let seed_ao = hash3_u32(p_bits ^ n_bits);

      let rand_ang = hash01_from_u32(seed_ao) * 6.28;
      let cos_r = cos(rand_ang);
      let sin_r = sin(rand_ang);
      let rot_mat = mat2x2<f32>(cos_r, -sin_r, sin_r, cos_r);

      for(var i = 0; i < 6; i++) {
          let s = ao_samples[i];
          let rot_xy = rot_mat * s.xy;
          let local_dir = vec3<f32>(rot_xy, s.z);
          let world_dir = basis * local_dir;

          // Keep the 0.1 offset to prevent acne at large coordinates
          if (trace_shadow(pos + nrm * 0.1, world_dir, AO_RADIUS) < 0.5) {
              occlusion += 1.0;
          }
      }
      occlusion /= 6.0;
  }

  // --- HEMISPHERIC AMBIENT ---
  let sun_intensity = ULight.sun_col_intensity.w;
  let day_factor    = smoothstep(0.0, 0.4, sun_intensity);

  let night_sky = vec3<f32>(0.05, 0.08, 0.15) * 0.4;
  let night_gnd = vec3<f32>(0.02, 0.02, 0.025) * 0.4;
  let day_sky = vec3<f32>(0.4, 0.5, 0.7) * 0.8;
  let day_gnd = vec3<f32>(0.2, 0.18, 0.15) * 0.8;

  let amb_sky = mix(night_sky, day_sky, day_factor);
  let amb_gnd = mix(night_gnd, day_gnd, day_factor);

  let hemi_mix = nrm.y * 0.5 + 0.5;
  var ambient_light = mix(amb_gnd, amb_sky, hemi_mix);

  // Height Gradient
  let height_factor = smoothstep(-20.0, 100.0, pos.y);
  ambient_light *= (0.8 + 0.2 * height_factor);

  let ambient_final = ambient_light * (1.0 - occlusion);

  // --- SPECULAR ---
  var specular = vec3<f32>(0.0);
  if (is_transparent) {
      let H = normalize(L - rd);
      specular = vec3<f32>(pow(max(dot(nrm, H), 0.0), 64.0) * 1.5);
  }

  // --- SHADOW ---
  var shadowVal = 1.0;
  if (do_shadows && NdotL > 0.0) {
      // Use 0.05 bias for sun shadows (less sensitive than AO self-intersection)
      shadowVal = trace_shadow(pos + nrm * 0.05, L, 500.0);
  }

  let sun_rgb = ULight.sun_col_intensity.xyz * sun_intensity;

  return (ambient_final * albedo) + (shadowVal * sun_rgb * (albedo * NdotL + specular));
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

fn trace_reflection(ro: vec3<f32>, rd: vec3<f32>) -> vec3<f32> {
    var color = compute_sky(rd);
    let inv_rd = 1.0 / rd;
    let mask   = (select(0u, 1u, rd.x < 0.0) | select(0u, 2u, rd.y < 0.0) | select(0u, 4u, rd.z < 0.0));

    let world_seg = intersect_aabb_preinv(ro, inv_rd, vec3<f32>(0.0), vec3<f32>(UWorld.root_size));
    if (!aabb_segment_hit(world_seg)) { return color; }

    var S : array<StackEntry, 12>;
    var sp = 0;
    S[0] = StackEntry(UWorld.root_index, vec3<f32>(0.0), UWorld.root_size, max(0.0, world_seg.x), world_seg.y);
    sp = 1;

    let max_ref_dist = 200.0;

    loop {
        if (sp <= 0) { break; }
        sp -= 1;
        let e = S[sp];

        if (e.tmin > max_ref_dist) { continue; }
        let n = Nodes[e.idx];

        if ((n.data & 0x01000000u) != 0u) {
            let t_hit   = max(e.tmin, 0.0);
            let hit_pos = ro + rd * t_hit;
            let norm    = voxel_normal(hit_pos, rd, e.bmin, e.size);
            let cell    = n.data & 0xFFFFu;
            
            // FIX: Just use the helper. Do NOT apply extra darkening logic here.
            let albedo = get_cell_albedo(cell);

            let L     = normalize(ULight.sun_dir.xyz);
            let NdotL = max(dot(norm, L), 0.0);
            let sun    = ULight.sun_col_intensity.xyz * ULight.sun_col_intensity.w;
            let ambient = vec3<f32>(0.1) * max(ULight.sun_col_intensity.w, 0.1);

            color = albedo * (ambient + sun * NdotL);
            break;
        }

        if ((n.data & 0x02000000u) != 0u) {
            let half_size = e.size * 0.5;
            let center    = e.bmin + vec3<f32>(half_size);
            let childMask = (n.data >> 16u) & 0xFFu;
            let tc = (center - ro) * inv_rd;

            for (var i = 7; i >= 0; i--) {
                let logical_idx = u32(i);
                let oct_idx     = logical_idx ^ mask;
                if ((childMask & (1u << oct_idx)) == 0u) { continue; }

                var t0c = e.tmin; var t1c = e.tmax;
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
    return color;
}

// ----------------------------------------------------------
// Primary Ray
// ----------------------------------------------------------
fn trace_and_shade(ray: Ray, seg: vec2<f32>, sky_color: vec3<f32>) -> HitResult {
  var res : HitResult;
  res.color = sky_color;
  res.dist  = 1e6;
  res.hit   = false;
  res.heat  = 0.0;

  if (!aabb_segment_hit(seg)) { return res; }

  var is_underwater = false;
  var current_material_id : u32 = 0xFFFFu;

  var S : array<StackEntry, STACK_SIZE>;
  var sp = 0;
  S[0] = StackEntry(UWorld.root_index, vec3<f32>(0.0), UWorld.root_size, max(0.0, seg.x), seg.y);
  sp = 1;

  var accum_color    = vec3<f32>(0.0);
  var accum_fog      = vec3<f32>(0.0);
  var transmittance  = vec3<f32>(1.0);

  var first_hit_dist = -1.0;
  var depth_counter  = 0u;

  let sun_dir = normalize(ULight.sun_dir.xyz);
  let sun_col = ULight.sun_col_intensity.xyz;
  let water_scatter_color = get_water_scatter(ray.rd, sun_dir, sun_col);

  loop {
    if (sp <= 0) { break; }
    sp -= 1;
    let e = S[sp];

    if (transmittance.x < 0.01 && transmittance.y < 0.01 && transmittance.z < 0.01) { break; }

    depth_counter += 1u;
    let n    = Nodes[e.idx];
    let data = n.data;

    let is_leaf     = (data & 0x01000000u) != 0u;
    let is_internal = (data & 0x02000000u) != 0u;
    let lod_leaf    = is_internal && lod_should_stop(e.size, e.tmin);

    if (is_leaf || lod_leaf) {
        let t_hit = max(e.tmin, 0.0);
        let cell_id = data & 0xFFFFu;

        if (t_hit <= 0.001 && current_material_id == 0xFFFFu) {
             let pal_idx = pal_index_from_cell(cell_id);
             if (Palette[pal_idx].w < 0.98) {
                 is_underwater = true;
                 current_material_id = cell_id;
             }
        }

        let is_same_vol = (cell_id == current_material_id);

        if (is_underwater) {
             let dist_step = max(0.0, min(e.tmax, res.dist) - t_hit);
             let absorption = exp(-WATER_ABSORB * dist_step * WATER_DENSITY);
             let fog_step = water_scatter_color * (vec3<f32>(1.0) - absorption);
             accum_fog += fog_step * transmittance;
             transmittance *= absorption;
        }

        if (is_same_vol) { continue; }

        if (first_hit_dist < 0.0) { first_hit_dist = t_hit; res.hit = true; }

        current_material_id = cell_id;
        let pal_idx = pal_index_from_cell(cell_id);
        let raw_col = Palette[pal_idx];
        let mat_alpha = raw_col.w;
        let is_transparent = mat_alpha < 1.0;

        let hit_pos = ray.ro + ray.rd * t_hit;
        var norm    = voxel_normal(hit_pos, ray.rd, e.bmin, e.size);
        let inside_hit = dot(norm, ray.rd) > 0.0;
        if (inside_hit) { norm = -norm; }

        // --- CALC EDGE DISTANCE FOR OUTLINE EFFECT ---
        let local_pos = (hit_pos - e.bmin) / e.size; // 0..1 in node
        let dist_center = abs(local_pos - 0.5) * 2.0; // 0 center .. 1 edge
        let edge_val = max(dist_center.x, max(dist_center.y, dist_center.z));

        var reflection_color = vec3<f32>(0.0);
        var refl_factor = 0.0;

        if (is_transparent) {
             let F0 = 0.02;
             let NdotV = clamp(dot(norm, -ray.rd), 0.0, 1.0);
             refl_factor = F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0);

             if (inside_hit) {
                 refl_factor = max(refl_factor, smoothstep(0.0, 0.4, 1.0 - NdotV));
             }

             if (transmittance.x > 0.01) {
                 let reflect_dir = reflect(ray.rd, norm);
                 let reflect_pos = hit_pos + norm * 0.001;
                 reflection_color = trace_reflection(reflect_pos, reflect_dir);
             }
        }

        let do_shadows = !is_transparent;
        // Pass edge_val to lighting
        let surface_light = calculate_lighting(
            hit_pos, norm, ray.rd, cell_id, edge_val,
            is_transparent, do_shadows
        );

        accum_color += reflection_color * refl_factor * transmittance;
        accum_color += surface_light * mat_alpha * transmittance * (1.0 - refl_factor);
        transmittance *= (1.0 - mat_alpha) * (1.0 - refl_factor);

        is_underwater = is_transparent;
        continue;
    }

    if (is_internal) {
      let half_size = e.size * 0.5;
      let center    = e.bmin + vec3<f32>(half_size);
      let childMask = (data >> 16u) & 0xFFu;
      let tc = (center - ray.ro) * ray.inv_rd;

      for (var i = 7; i >= 0; i--) {
        let logical_idx = u32(i);
        let oct_idx     = logical_idx ^ ray.mask;
        if ((childMask & (1u << oct_idx)) == 0u) { continue; }

        var t0c = e.tmin; var t1c = e.tmax;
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

  res.color = accum_color + accum_fog + (sky_color * transmittance);

  if (res.hit) {
      res.dist = first_hit_dist;
      res.heat = f32(depth_counter) / 128.0;
  }
  return res;
}

// ----------------------------------------------------------
// Shadow Ray
// ----------------------------------------------------------
fn trace_shadow(ro: vec3<f32>, rd: vec3<f32>, max_dist: f32) -> f32 {
  let inv_rd = 1.0 / rd;
  let t_world = intersect_aabb_preinv(ro, inv_rd, vec3<f32>(0.0), vec3<f32>(UWorld.root_size));
  if (t_world.y < max(t_world.x, 0.0)) { return 1.0; }

  let t_min = max(t_world.x, 0.0);
  let t_end = min(t_world.y, max_dist);
  if (t_min >= t_end) { return 1.0; }

  var S : array<StackEntry, 12>;
  var sp = 0;
  S[0] = StackEntry(UWorld.root_index, vec3<f32>(0.0), UWorld.root_size, t_min, t_end);
  sp = 1;

  loop {
    if (sp <= 0) { return 1.0; }
    sp -= 1;
    let e = S[sp];
    let n = Nodes[e.idx];

    if ((n.data & 0x01000000u) != 0u) {
        let cell    = n.data & 0xFFFFu;
        let pal_idx = pal_index_from_cell(cell);
        let alpha   = Palette[pal_idx].w;
        if (alpha > 0.9) { return 0.0; }
        continue;
    }

    if ((n.data & 0x02000000u) != 0u) {
      let half_size = e.size * 0.5;
      let center    = e.bmin + vec3<f32>(half_size);
      let childMask = (n.data >> 16u) & 0xFFu;
      let tc        = (center - ro) * inv_rd;

      for (var oct_idx = 0u; oct_idx < 8u; oct_idx++) {
        if ((childMask & (1u << oct_idx)) == 0u) { continue; }

        let process_mask = oct_idx ^ (select(0u, 1u, rd.x < 0.0) | select(0u, 2u, rd.y < 0.0) | select(0u, 4u, rd.z < 0.0));
        var t0c = e.tmin; var t1c = e.tmax;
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
  return 1.0;
}

// ==========================================================
// SHADING
// ==========================================================

fn make_primary_ray(uv: vec2<f32>) -> Ray {
  let ndc        = vec4<f32>(uv * 2.0 - 1.0, 1.0, 1.0);
  let world_far = UCam.inv_view_proj * ndc;
  let p_far     = world_far.xyz / world_far.w;
  let rd        = normalize(p_far);
  let ro        = UCam.cam_pos;

  let inv       = 1.0 / rd;
  let mask      = (select(0u, 1u, rd.x < 0.0) | select(0u, 2u, rd.y < 0.0) | select(0u, 4u, rd.z < 0.0));
  return Ray(ro, rd, inv, mask);
}

fn compute_sky(rd: vec3<f32>) -> vec3<f32> {
  let L = normalize(ULight.sun_dir.xyz);
  let sun_height = L.y;
  let sun_view_dot = max(dot(rd, L), 0.0);

  let day_top = vec3<f32>(0.1, 0.4, 0.8);
  let day_hor = vec3<f32>(0.6, 0.8, 0.95);
  let set_top = vec3<f32>(0.1, 0.05, 0.2);
  let set_hor = vec3<f32>(1.0, 0.4, 0.05);
  let nit_top = vec3<f32>(0.0, 0.0, 0.02);
  let nit_hor = vec3<f32>(0.02, 0.05, 0.1);

  let t_day = smoothstep(-0.1, 0.25, sun_height);
  let t_night = smoothstep(-0.1, -0.4, sun_height);

  var curr_top = mix(set_top, day_top, t_day);
  var curr_hor = mix(set_hor, day_hor, t_day);

  curr_top = mix(curr_top, nit_top, t_night);
  curr_hor = mix(curr_hor, nit_hor, t_night);

  let horizon_grad = clamp(dot(rd, vec3<f32>(0.0, 1.0, 0.0)) * 0.5 + 0.5, 0.0, 1.0);
  let grad_curve = pow(horizon_grad, 0.6);
  var col = mix(curr_hor, curr_top, grad_curve);

  let glow_intensity = (1.0 - t_day) * (1.0 - t_night);
  let sun_glow = pow(sun_view_dot, 16.0) * vec3<f32>(1.0, 0.5, 0.2) * glow_intensity * 0.6;
  col += sun_glow;

  let sun_brightness = smoothstep(-0.2, 0.1, sun_height);
  let disk = smoothstep(0.99985, 0.99997, sun_view_dot);
  let halo = pow(sun_view_dot, 64.0);
  let sun_color_uniform = ULight.sun_col_intensity.xyz * ULight.sun_col_intensity.w;
  col += sun_color_uniform * (disk * 2.0 + halo * 0.15) * sun_brightness;

  return col;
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

  if (!aabb_segment_hit(world_seg)) {
      var res : HitResult;
      res.color = sky;
      res.dist  = 1e6;
      res.heat  = 0.0;
      res.hit   = false;
      return res;
  }
  return trace_and_shade(ray, world_seg, sky);
}

// ==========================================================
// KERNELS
// ==========================================================

fn pixel_uv(gid: vec3<u32>) -> vec2<f32> {
  let res = vec2<f32>(f32(UScreen.resolution.x), f32(UScreen.resolution.y));
  return (vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5)) / res;
}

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
  let col = select(heat_col * 0.2, heat_col, base.hit);
  textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(col, 1.0));
}
