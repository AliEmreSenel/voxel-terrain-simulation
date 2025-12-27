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
const HASH_CELL_INV  : f32 = 1.0;// ==========================================================
// WATER PHYSICS
// ==========================================================
// Absorption coefficients (High Red = Blue/Cyan water)
const WATER_ABSORB : vec3<f32> = vec3<f32>(0.8, 0.2, 0.02);
const WATER_DENSITY : f32 = 1.5;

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
fn calculate_lighting(
    pos: vec3<f32>,
    nrm: vec3<f32>,
    rd: vec3<f32>,
    cell_data: u32,
    box_min: vec3<f32>,
    is_transparent: bool,
    do_shadows: bool      // <--- NEW PARAMETER
) -> vec3<f32> {

    let pal_idx = pal_index_from_cell(cell_data);
    var albedo  = Palette[pal_idx].xyz;

    let q = f32(ca_qty(cell_data));
    let gain = 0.85 + 0.30 * (q / f32(QTY_MASK));
    albedo = clamp(albedo * gain, vec3<f32>(0.0), vec3<f32>(1.0));

    let g = vec3<u32>(
        u32(box_min.x * HASH_CELL_INV),
        u32(box_min.y * HASH_CELL_INV),
        u32(box_min.z * HASH_CELL_INV)
    );
    let j = hash01_from_u32(hash3_u32(g)) - 0.5;
    albedo = clamp(albedo * (1.0 + 0.01 * j), vec3<f32>(0.0), vec3<f32>(1.0));

    let L     = normalize(ULight.sun_dir.xyz);
    let NdotL = max(dot(nrm, L), 0.0);

    // Water Specular
    var specular = vec3<f32>(0.0);
    if (is_transparent) {
        let H = normalize(L - rd);
        let NdotH = max(dot(nrm, H), 0.0);
        specular = vec3<f32>(pow(NdotH, 64.0) * 1.5);
    }

    // Shadow Cast
    var shadowVal = 1.0;

    // OPTIMIZATION: Only trace shadow if NdotL > 0 AND do_shadows is true
    if (do_shadows && NdotL > 0.0) {
        // Shorter max distance (500.0) for performance
        shadowVal = trace_shadow(pos + nrm * 1e-3, L, 500.0);
    }

    let ambient = vec3<f32>(0.08);
    let sun_rgb = ULight.sun_col_intensity.xyz * ULight.sun_col_intensity.w;

    return (ambient * albedo) + (shadowVal * NdotL * sun_rgb * albedo) + (shadowVal * specular * sun_rgb);
}// ==========================================================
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

  var S : array<StackEntry, STACK_SIZE>;
  var sp = 0;
  S[0] = StackEntry(UWorld.root_index, vec3<f32>(0.0), UWorld.root_size, max(0.0, seg.x), seg.y);
  sp = 1;

  var accum_color    = vec3<f32>(0.0);
  // CHANGED: Transmittance is now RGB to support colored absorption
  var transmittance  = vec3<f32>(1.0);

  var first_hit_dist = -1.0;
  var depth_counter  = 0u;
  var last_pal_idx : u32 = 0xFFFFu;

  loop {
    if (sp <= 0) { break; }
    sp -= 1;
    let e = S[sp];

    depth_counter += 1u;
    let n    = Nodes[e.idx];
    let data = n.data;

    let is_leaf     = (data & 0x01000000u) != 0u;
    let is_internal = (data & 0x02000000u) != 0u;
    let lod_leaf    = is_internal && lod_should_stop(e.size, e.tmin);

    if (is_leaf || lod_leaf) {
        let t_hit = max(e.tmin, 0.0);

        // --- CAMERA INSIDE BLOCK CHECK ---
        if (t_hit < 0.005) {
            let cell_id = data & 0xFFFFu;
            last_pal_idx = pal_index_from_cell(cell_id);
            if (first_hit_dist < 0.0) { first_hit_dist = 0.0; res.hit = true; }

            // If we start inside water, we need to absorb light until the exit of this voxel
            let pal_idx = pal_index_from_cell(cell_id);
            let alpha = Palette[pal_idx].w;
            if (alpha < 0.98) {
                let dist_exit = max(0.0, e.tmax - 0.0); // Dist from camera to voxel wall
                let absorption = exp(-WATER_ABSORB * dist_exit * WATER_DENSITY);
                transmittance *= absorption;
            }
            continue;
        }

        if (first_hit_dist < 0.0) {
            first_hit_dist = t_hit;
            res.hit = true;
        }

        let cell_id = data & 0xFFFFu;
        let pal_idx = pal_index_from_cell(cell_id);
        let raw_col = Palette[pal_idx];
        let mat_alpha = raw_col.w;

        let is_same_material = (pal_idx == last_pal_idx);
        last_pal_idx = pal_idx;

        // --- INTERNAL/FOG OPTIMIZATION ---
        // If traversing inside the same large body of water/material
        if (is_same_material && mat_alpha < 1.0) {
            // Cheap absorption approximation for internal boundaries
            let dist = max(0.0, e.tmax - t_hit);
            transmittance *= exp(-WATER_ABSORB * dist * WATER_DENSITY);
        }
        else {
            let hit_pos = ray.ro + ray.rd * t_hit;
            var norm    = voxel_normal(hit_pos, ray.rd, e.bmin, e.size);

            let inside_hit = dot(norm, ray.rd) > 0.0;
            if (inside_hit) { norm = -norm; }

            // --- FRESNEL & REFLECTION ---
            var refl_factor = 0.0;
            let is_transparent = mat_alpha < 1.0;

            if (is_transparent) {
                let F0 = 0.02;
                let NdotV = clamp(dot(norm, -ray.rd), 0.0, 1.0);
                refl_factor = F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0);
                if (inside_hit) { refl_factor *= 0.5; }

                // --- CHANGED: Calculate Reflection Vector & Trace ---
                let reflect_dir = reflect(ray.rd, norm);

                // Offset origin slightly to prevent self-intersection
                let reflect_pos = hit_pos + norm * 0.001;

                // Trace the reflection ray
                let reflected_color = trace_reflection(reflect_pos, reflect_dir);

                // Add to accumulator
                accum_color += reflected_color * refl_factor * transmittance;
            }

            // --- LIGHTING ---
            let do_shadows = !is_transparent;
            let lit_color = calculate_lighting(
                hit_pos, norm, ray.rd, cell_id, e.bmin,
                is_transparent, do_shadows
            );

            // Accumulate Light
            // Note: Light reflects OFF the surface, so we use current transmittance
            let effective_transmittance = transmittance * (1.0 - refl_factor);
            accum_color += lit_color * mat_alpha * effective_transmittance;

            // --- BEER'S LAW / ABSORPTION UPDATE ---
            // 1. Pass through the interface (alpha)
            transmittance = effective_transmittance * (1.0 - mat_alpha);

            // 2. Pass through the volume of the voxel
            // The ray travels from t_hit (entry) to e.tmax (exit) inside this voxel
            if (is_transparent) {
                let dist_through_voxel = max(0.0, e.tmax - t_hit);
                let absorption = exp(-WATER_ABSORB * dist_through_voxel * WATER_DENSITY);
                transmittance *= absorption;
            }
        }

        // Stop if we ran out of light
        if (transmittance.x < 0.01 && transmittance.y < 0.01 && transmittance.z < 0.01) { break; }
        continue;
    }

    // --- INTERNAL NODE TRAVERSAL ---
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

  res.color = accum_color + (sky_color * transmittance);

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
