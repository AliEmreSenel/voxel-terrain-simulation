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


// ==========================================================
// WATER PHYSICS
// ==========================================================
// Absorption coefficients (High Red = Blue/Cyan water)
// ==========================================================
// WATER PHYSICS CONSTANTS
// ==========================================================
// Absorption: Red (x) dies fast (0.8), Green (y) medium, Blue (z) travels far (0.04)
const WATER_ABSORB  : vec3<f32> = vec3<f32>(0.8, 0.15, 0.04);

// Lower density slightly so we can see further
const WATER_DENSITY : f32 = 0.4;
// ==========================================================
// UNDERWATER PHYSICS EXTENSION
// ==========================================================

// Simply returns the color of the light scattered by the water volume
fn get_water_scatter(rd: vec3<f32>, sun_dir: vec3<f32>, sun_col: vec3<f32>) -> vec3<f32> {
    // Deep/Shallow gradient
    let deep_color    = vec3<f32>(0.0, 0.05, 0.15);
    let shallow_color = vec3<f32>(0.0, 0.3, 0.4);

    // Gradient based on look direction
    let up_factor = smoothstep(-0.5, 0.5, rd.y);
    var scatter = mix(deep_color, shallow_color, up_factor);

    // Sun shaft (in-scattering)
    // We add this to the scatter color so the water "glows" when looking near the sun
    let sun_dot = max(dot(rd, sun_dir), 0.0);
    let sun_shaft = pow(sun_dot, 8.0) * 0.5; // Softer, wider shaft

    // Combine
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

// Deterministic Golden Spiral distribution
// Returns a direction on the hemisphere based on sample index 'i'
fn golden_hemisphere_dir(n: vec3<f32>, i: u32, total: u32, rotation: f32) -> vec3<f32> {
    let phi = 2.3999632; // Golden Angle

    // 1. Calculate the spiral pattern
    let v = (f32(i) + 0.5) / f32(total); // Normalized index

    // 2. Add random rotation to theta (breaks the banding artifacts)
    let theta = phi * f32(i) + rotation;

    // 3. Cosine Weighted distribution (pushes rays towards the normal)
    // This reduces noise because rays near the horizon (which often miss) are fewer.
    let p = acos(sqrt(1.0 - v));

    let local_x = sin(p) * cos(theta);
    let local_y = sin(p) * sin(theta);
    let local_z = cos(p);

    let basis = get_tangent_basis(n);
    return basis * vec3<f32>(local_x, local_y, local_z);
}

fn calculate_lighting(
  pos: vec3<f32>,
  nrm: vec3<f32>,
  rd: vec3<f32>,
  cell_data: u32,
  box_min: vec3<f32>,
  is_transparent: bool,
  do_shadows: bool
) -> vec3<f32> {

  let pal_idx = pal_index_from_cell(cell_data);
  var albedo  = Palette[pal_idx].xyz;

  // Cheap noise for texture variation
  let g = vec3<u32>(u32(abs(pos.x)*100.0), u32(abs(pos.y)*100.0), u32(abs(pos.z)*100.0));
  let j = hash01_from_u32(hash3_u32(g)) - 0.5;
  albedo = clamp(albedo * (1.0 + 0.02 * j), vec3<f32>(0.0), vec3<f32>(1.0));

  let L     = normalize(ULight.sun_dir.xyz);
  let NdotL = max(dot(nrm, L), 0.0);

  // --- AMBIENT OCCLUSION (OPTIMIZED) ---
  var occlusion = 0.0;
  if (!is_transparent) {
      // FIX: Define samples locally so they can be indexed by 'i'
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

      // Random rotation angle based on position hash
      let seed_rot = hash3_u32(g);
      let rand_ang = hash01_from_u32(seed_rot) * 6.28;
      let cos_r = cos(rand_ang);
      let sin_r = sin(rand_ang);
      // 2D Rotation matrix for the tangent plane
      let rot_mat = mat2x2<f32>(cos_r, -sin_r, sin_r, cos_r);

      for(var i = 0; i < 6; i++) {
          let s = ao_samples[i];
          // Rotate sample around Z (local up)
          let rot_xy = rot_mat * s.xy;
          let local_dir = vec3<f32>(rot_xy, s.z);

          let world_dir = basis * local_dir;

          // trace_shadow returns 0.0 if blocked, 1.0 if free
          // We want 1.0 if blocked (occlusion)
          if (trace_shadow(pos + nrm * 0.05, world_dir, AO_RADIUS) < 0.5) {
              occlusion += 1.0;
          }
      }
      occlusion /= 6.0;
  }

  let ambient = vec3<f32>(0.3) * (1.0 - occlusion);

  // --- SPECULAR ---
  var specular = vec3<f32>(0.0);
  if (is_transparent) {
      let H = normalize(L - rd);
      specular = vec3<f32>(pow(max(dot(nrm, H), 0.0), 64.0) * 1.5);
  }

  // --- SHADOW ---
  var shadowVal = 1.0;
  if (do_shadows && NdotL > 0.0) {
      shadowVal = trace_shadow(pos + nrm * 1e-3, L, 500.0);
  }

  let sun_rgb = ULight.sun_col_intensity.xyz * ULight.sun_col_intensity.w;
  return (ambient * albedo) + (shadowVal * sun_rgb * (albedo * NdotL + specular));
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
// Reflection Ray: Sorted traversal, but lightweight
// ----------------------------------------------------------
fn trace_reflection(ro: vec3<f32>, rd: vec3<f32>) -> vec3<f32> {
    // Default to Sky Color if we miss everything
    var color = compute_sky(rd);

    // Precompute inverse direction and traversal mask (same as primary ray)
    let inv_rd = 1.0 / rd;
    let mask   = (select(0u, 1u, rd.x < 0.0) | select(0u, 2u, rd.y < 0.0) | select(0u, 4u, rd.z < 0.0));

    // Intersect World
    let world_seg = intersect_aabb_preinv(ro, inv_rd, vec3<f32>(0.0), vec3<f32>(UWorld.root_size));
    if (!aabb_segment_hit(world_seg)) { return color; }

    // Optimization: Smaller stack for reflections (save registers)
    var S : array<StackEntry, 12>;
    var sp = 0;
    S[0] = StackEntry(UWorld.root_index, vec3<f32>(0.0), UWorld.root_size, max(0.0, world_seg.x), world_seg.y);
    sp = 1;

    // Limit reflection distance to avoid tracing forever
    let max_ref_dist = 200.0;

    loop {
        if (sp <= 0) { break; }
        sp -= 1;
        let e = S[sp];

        // Distance cull
        if (e.tmin > max_ref_dist) { continue; }

        let n = Nodes[e.idx];

        // --- LEAF ---
        if ((n.data & 0x01000000u) != 0u) {
            // Hit!
            let t_hit   = max(e.tmin, 0.0);
            let hit_pos = ro + rd * t_hit;
            let norm    = voxel_normal(hit_pos, rd, e.bmin, e.size);

            // Material Info
            let cell    = n.data & 0xFFFFu;
            let pal_idx = pal_index_from_cell(cell);
            let albedo  = Palette[pal_idx].xyz;

            // Simple Lighting for Reflection (Ambient + Sun Diffuse)
            // Note: We skip shadow rays inside reflections for performance
            let L     = normalize(ULight.sun_dir.xyz);
            let NdotL = max(dot(norm, L), 0.0);
            let sun   = ULight.sun_col_intensity.xyz * ULight.sun_col_intensity.w;
            let ambient = vec3<f32>(0.1); // Slightly higher ambient for reflections looks better

            color = albedo * (ambient + sun * NdotL);
            break; // Stop at first hit (simplification: no transparency in reflections)
        }

        // --- INTERNAL ---
        if ((n.data & 0x02000000u) != 0u) {
            // Standard sorted traversal logic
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
// Primary Ray: Needs sorting (Near -> Far)
// ----------------------------------------------------------
fn trace_and_shade(ray: Ray, seg: vec2<f32>, sky_color: vec3<f32>) -> HitResult {
  var res : HitResult;
  res.color = sky_color;
  res.dist  = 1e6;
  res.hit   = false;
  res.heat  = 0.0;

  if (!aabb_segment_hit(seg)) { return res; }

  // -- STATE TRACKING --
  var is_underwater = false;
  var current_material_id : u32 = 0xFFFFu;

  // Check if camera starts underwater
  // (Simplified check: if very close to start, check the node)
  // Ideally, pass 'camera_is_underwater' uniform from CPU,
  // but here we can check the first node if t_min is near 0.

  var S : array<StackEntry, STACK_SIZE>;
  var sp = 0;
  S[0] = StackEntry(UWorld.root_index, vec3<f32>(0.0), UWorld.root_size, max(0.0, seg.x), seg.y);
  sp = 1;

  var accum_color    = vec3<f32>(0.0); // Surface colors
  var accum_fog      = vec3<f32>(0.0); // Water glow/fog
  var transmittance  = vec3<f32>(1.0); // Remaining light throughput

  var first_hit_dist = -1.0;
  var depth_counter  = 0u;

  // Pre-calculate sun info for scatter
  let sun_dir = normalize(ULight.sun_dir.xyz);
  let sun_col = ULight.sun_col_intensity.xyz;
  let water_scatter_color = get_water_scatter(ray.rd, sun_dir, sun_col);

  loop {
    if (sp <= 0) { break; }
    sp -= 1;
    let e = S[sp];

    // Optimization: If transmittance is zero, stop tracing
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

        // --- 1. DETECT IF WE START INSIDE WATER ---
        if (t_hit <= 0.001 && current_material_id == 0xFFFFu) {
             let pal_idx = pal_index_from_cell(cell_id);
             // Assume alpha < 0.98 is water
             if (Palette[pal_idx].w < 0.98) {
                 is_underwater = true;
                 current_material_id = cell_id;
             }
        }

        let is_same_vol = (cell_id == current_material_id);

        // --- 2. TRAVERSING WATER VOLUME ---
        // If we are currently "in" water (either started there or entered it),
        // we must apply fog and absorption for the distance of this node/step.
        if (is_underwater) {
             let dist_step = max(0.0, min(e.tmax, res.dist) - t_hit);

             // How much light is absorbed by the water in this step?
             let absorption = exp(-WATER_ABSORB * dist_step * WATER_DENSITY);

             // Integral for constant density fog:
             // Light added = ScatterColor * (1.0 - absorption) * current_transmittance
             let fog_step = water_scatter_color * (vec3<f32>(1.0) - absorption);
             accum_fog += fog_step * transmittance;

             // Darken the remaining light
             transmittance *= absorption;
        }

        // If this is just empty space or continuing same water, skip surface logic
        if (is_same_vol) { continue; }

        // --- 3. HIT A SURFACE ---
        if (first_hit_dist < 0.0) { first_hit_dist = t_hit; res.hit = true; }

        // Update current material tracker
        current_material_id = cell_id;
        let pal_idx = pal_index_from_cell(cell_id);
        let raw_col = Palette[pal_idx];
        let mat_alpha = raw_col.w;
        let is_transparent = mat_alpha < 1.0;

        // Surface Physics
        let hit_pos = ray.ro + ray.rd * t_hit;
        var norm    = voxel_normal(hit_pos, ray.rd, e.bmin, e.size);
        let inside_hit = dot(norm, ray.rd) > 0.0; // Are we hitting the "ceiling" of the water?
        if (inside_hit) { norm = -norm; }

        // --- A. REFLECTION (FRESNEL) ---
        var reflection_color = vec3<f32>(0.0);
        var refl_factor = 0.0;

        if (is_transparent) {
             // 1. Calculate Fresnel (Schlick approximation)
             let F0 = 0.02; // Water F0
             let NdotV = clamp(dot(norm, -ray.rd), 0.0, 1.0);
             refl_factor = F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0);

             // Increase reflection if hitting surface from underwater (Total Internal Reflection hint)
             if (inside_hit) {
                 refl_factor = max(refl_factor, smoothstep(0.0, 0.4, 1.0 - NdotV));
             }

             // 2. Trace Reflection Ray
             // (Only if we have enough light remaining to make it worth it)
             if (transmittance.x > 0.01) {
                 let reflect_dir = reflect(ray.rd, norm);
                 // Offset slightly to avoid self-intersection
                 let reflect_pos = hit_pos + norm * 0.001;

                 // Reuse your existing lightweight reflection tracer
                 reflection_color = trace_reflection(reflect_pos, reflect_dir);
             }
        }

        // --- B. LIGHTING ---
        let do_shadows = !is_transparent;
        let surface_light = calculate_lighting(
            hit_pos, norm, ray.rd, cell_id, e.bmin,
            is_transparent, do_shadows
        );

        // --- C. COMPOSITION ---
        // 1. Add Reflection (scaled by Fresnel)
        accum_color += reflection_color * refl_factor * transmittance;

        // 2. Add Surface Diffuse/Specular (scaled by Alpha and remaining energy)
        // Note: The energy for refraction is (1.0 - refl_factor)
        accum_color += surface_light * mat_alpha * transmittance * (1.0 - refl_factor);

        // 3. Update Transmittance for the next step (going INTO the water)
        // We lose light to reflection, and we lose light to opacity
        transmittance *= (1.0 - mat_alpha) * (1.0 - refl_factor);

        // Update State: We are now inside water if we just hit the surface
        is_underwater = is_transparent;

        continue;
    }

    // --- INTERNAL NODE TRAVERSAL (Standard) ---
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

  // --- FINAL COMPOSITION ---
  // Color = (Solid Surfaces) + (Accumulated Water Fog) + (Sky * Remaining Transmittance)
  res.color = accum_color + accum_fog + (sky_color * transmittance);

  if (res.hit) {
      res.dist = first_hit_dist;
      res.heat = f32(depth_counter) / 128.0;
  }
  return res;
}

// ----------------------------------------------------------
// Shadow Ray: Order does NOT matter
// ----------------------------------------------------------
fn trace_shadow(ro: vec3<f32>, rd: vec3<f32>, max_dist: f32) -> f32 {
  let inv_rd = 1.0 / rd;
  // No mask needed for unsorted traversal

  let t_world = intersect_aabb_preinv(ro, inv_rd, vec3<f32>(0.0), vec3<f32>(UWorld.root_size));
  if (t_world.y < max(t_world.x, 0.0)) { return 1.0; }

  let t_min = max(t_world.x, 0.0);
  let t_end = min(t_world.y, max_dist);
  if (t_min >= t_end) { return 1.0; }

  // Use a smaller stack for shadows to save registers
  var S : array<StackEntry, 12>;
  var sp = 0;
  S[0] = StackEntry(UWorld.root_index, vec3<f32>(0.0), UWorld.root_size, t_min, t_end);
  sp = 1;

  loop {
    if (sp <= 0) { return 1.0; } // No blockers found, light reaches point
    sp -= 1;
    let e = S[sp];
    let n = Nodes[e.idx];

    // --- LEAF ---
    if ((n.data & 0x01000000u) != 0u) {
        let cell    = n.data & 0xFFFFu;
        let pal_idx = pal_index_from_cell(cell);
        let alpha   = Palette[pal_idx].w;

        // OPTIMIZATION:
        // If it's solid, we are blocked. Return 0.0 immediately.
        // If it's water (alpha < 0.9), we pretend it doesn't exist for the shadow ray.
        // This makes it fast (light goes through water) but loses the "colored shadow" tint.
        if (alpha > 0.9) {
            return 0.0;
        }

        // If transparent, just continue (ignore this voxel)
        continue;
    }

    // --- INTERNAL (Unsorted = Faster) ---
    if ((n.data & 0x02000000u) != 0u) {
      let half_size = e.size * 0.5;
      let center    = e.bmin + vec3<f32>(half_size);
      let childMask = (n.data >> 16u) & 0xFFu;
      let tc        = (center - ro) * inv_rd;

      // Unsorted loop 0..7
      for (var oct_idx = 0u; oct_idx < 8u; oct_idx++) {
        if ((childMask & (1u << oct_idx)) == 0u) { continue; }

        // Logic to intersect child AABB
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
  let ndc       = vec4<f32>(uv * 2.0 - 1.0, 1.0, 1.0);
  let world_far = UCam.inv_view_proj * ndc;
  let p_far     = world_far.xyz / world_far.w;
  let ro        = UCam.cam_pos;
  let rd        = normalize(p_far - ro);
  let inv       = 1.0 / rd;
  // Precompute mask for octree traversal order
  let mask      = (select(0u, 1u, rd.x < 0.0) | select(0u, 2u, rd.y < 0.0) | select(0u, 4u, rd.z < 0.0));
  return Ray(ro, rd, inv, mask);
}

fn compute_sky(rd: vec3<f32>) -> vec3<f32> {
  // 1. Get Sun Info
  let L = normalize(ULight.sun_dir.xyz);
  let sun_height = L.y;
  let sun_view_dot = max(dot(rd, L), 0.0);

  // 2. Define Color Palettes
  // Day: Deep Blue Zenith, Cyan Horizon
  let day_top = vec3<f32>(0.1, 0.4, 0.8);
  let day_hor = vec3<f32>(0.6, 0.8, 0.95);

  // Sunset: Dark Purple Zenith, Burning Orange Horizon
  let set_top = vec3<f32>(0.1, 0.05, 0.2);
  let set_hor = vec3<f32>(1.0, 0.4, 0.05);

  // Night: Black Zenith, Deep Blue Horizon
  let nit_top = vec3<f32>(0.0, 0.0, 0.02);
  let nit_hor = vec3<f32>(0.02, 0.05, 0.1);

  // 3. Determine Mixing Weights based on Sun Height
  // t_day: 0.0 = Sunset, 1.0 = Full Day
  let t_day = smoothstep(-0.1, 0.25, sun_height);
  // t_night: 0.0 = Sunset/Day, 1.0 = Full Night
  let t_night = smoothstep(-0.1, -0.4, sun_height);

  // 4. Blend Palettes
  // First blend Sunset <-> Day
  var curr_top = mix(set_top, day_top, t_day);
  var curr_hor = mix(set_hor, day_hor, t_day);

  // Then blend Result <-> Night
  curr_top = mix(curr_top, nit_top, t_night);
  curr_hor = mix(curr_hor, nit_hor, t_night);

  // 5. Draw Sky Gradient (Screen Y)
  // Maps -1..1 to 0..1 for vertical gradient
  let horizon_grad = clamp(dot(rd, vec3<f32>(0.0, 1.0, 0.0)) * 0.5 + 0.5, 0.0, 1.0);
  // Push the horizon color lower so the zenith color dominates most of the sky
  let grad_curve = pow(horizon_grad, 0.6);
  var col = mix(curr_hor, curr_top, grad_curve);

  // 6. Add Sunset "Glow" (Mie Scattering approximation)
  // Adds a large orange haze around the sun when it's low (sunset phase)
  // We only want this glow when t_day is low (sunset) and not deep night
  let glow_intensity = (1.0 - t_day) * (1.0 - t_night);
  let sun_glow = pow(sun_view_dot, 16.0) * vec3<f32>(1.0, 0.5, 0.2) * glow_intensity * 0.6;
  col += sun_glow;

  // 7. Render Sun Disk
  // Reduce sun brightness at night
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

  // Intersect the World AABB
  let world_seg = intersect_aabb_preinv(ray.ro, ray.inv_rd, vec3<f32>(0.0), vec3<f32>(UWorld.root_size));

  // If we miss the root box entirely, return sky immediately
  if (!aabb_segment_hit(world_seg)) {
      var res : HitResult;
      res.color = sky;
      res.dist  = 1e6;
      res.heat  = 0.0;
      res.hit   = false;
      return res;
  }

  // Use the new transparency-aware tracer
  // (Ensure you have included the 'trace_and_shade' function from the previous step)
  return trace_and_shade(ray, world_seg, sky);
}

// ==========================================================
// KERNELS
// ==========================================================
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

  // Apply post-processing (Fog, Tonemap, Vignette)
  // Note: Fog calculation inside apply_post might need tuning for transparency,
  // but using base.dist (distance to first hit) is standard.
  let col = apply_post(base.color, base.dist, uv, base.hit);

  textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(col, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_mode1(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= UScreen.resolution.x || gid.y >= UScreen.resolution.y) { return; }
  let uv   = pixel_uv(gid);
  let base = shade_primary(uv);
  // Raw color without post-processing
  textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(base.color, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_mode2(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= UScreen.resolution.x || gid.y >= UScreen.resolution.y) { return; }
  let uv   = pixel_uv(gid);
  let base = shade_primary(uv);

  // Heat visualization (Traveral Depth)
  let heat_col = Heat(base.heat);

  // If we hit nothing (sky), show the heat map faint or mixed with sky
  // If we hit something, show the heat map clearly
  let col = select(heat_col * 0.2, heat_col, base.hit);

  textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(col, 1.0));
}
