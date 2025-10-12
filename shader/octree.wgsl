
// ---------- Camera UBO ----------
struct Camera {
  inv_view_proj : mat4x4<f32>,
  cam_pos : vec4<f32>, // xyz + pad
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
  tag         : u32,   // 1=leaf, 2=internal
  mask        : u32,   // present children mask
  first_child : u32,   // index into Child[]
  value       : u32,   // low 32 bits of payload
};
@group(0) @binding(2) var<storage, read> Nodes : array<Node>;
@group(0) @binding(3) var<storage, read> Child : array<u32>;
@group(0) @binding(4) var<storage, read> Palette: array<vec3<f32>>;

// ---------- Lighting UBO (2 * vec4 = 32 bytes, explicit; avoids padding pitfalls) ----------
struct Lighting {
  sun_dir            : vec4<f32>, // xyz normalized, w unused
  sun_col_intensity  : vec4<f32>, // rgb color, a = intensity
};
@group(0) @binding(5) var<uniform> ULight : Lighting;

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
fn rank_bits(mask: u32, upto_oct: u32) -> u32 {
  let before = mask & ((1u << upto_oct) - 1u);
  return countOneBits(before);
}

// ---------- Traversal helpers ----------
struct StackEntry {
  idx: u32,
  bmin: vec3<f32>,
  bmax: vec3<f32>,
  tmin: f32,
  tmax: f32,
};
fn push(S: ptr<function, array<StackEntry, 64>>, sp: ptr<function, i32>, e: StackEntry) {
  (*S)[*sp] = e; *sp = *sp + 1;
}
fn pop(S: ptr<function, array<StackEntry, 64>>, sp: ptr<function, i32>) -> StackEntry {
  *sp = *sp - 1; return (*S)[*sp];
}

// Return true if any solid leaf is hit along the ray inside world AABB.
// Used for *shadow* queries (hard shadows).
fn trace_shadow(ro: vec3<f32>, rd: vec3<f32>) -> bool {
  let bbox_min = vec3<f32>(0.0);
  let bbox_max = vec3<f32>(UWorld.root_size);
  let seg = intersect_aabb(ro, rd, bbox_min, bbox_max);
  if (seg.y <= max(seg.x, 0.0)) { return false; }

  var S: array<StackEntry, 64>;
  var sp: i32 = 0;
  push(&S, &sp, StackEntry(UWorld.root_index, bbox_min, bbox_max, max(0.0, seg.x), seg.y));

  loop {
    if (sp == 0) { break; }
    let e = pop(&S, &sp);
    if (e.tmax < e.tmin) { continue; }

    let n = Nodes[e.idx];
    if (n.tag == 1u) {
      return true; // occluded
    }
    if (n.tag == 2u) {
      let size = e.bmax - e.bmin;
      let half = size * 0.5;
      let base = e.bmin;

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
        // clamp to parent segment
        let t0 = max(isect.x, e.tmin);
        let t1 = min(isect.y, e.tmax);
        if (t1 >= max(t0, 0.0)) {
          let rank = rank_bits(n.mask, oct);
          let child = Child[n.first_child + rank];

          // insertion sort by t0
          var i = cnt;
          while (i > 0 && tnear[i-1] > t0) {
            tnear[i] = tnear[i-1]; tfar[i]  = tfar[i-1];
            bmins[i] = bmins[i-1]; bmaxs[i] = bmaxs[i-1];
            child_idx[i] = child_idx[i-1];
            i -= 1;
          }
          tnear[i] = t0; tfar[i] = t1;
          bmins[i] = cmin; bmaxs[i] = cmax;
          child_idx[i] = child;
          cnt += 1;
        }
      }

      // push far-to-near so near pops first
      for (var i: i32 = cnt - 1; i >= 0; i -= 1) {
        push(&S, &sp, StackEntry(child_idx[i], bmins[i], bmaxs[i], tnear[i], tfar[i]));
        if (i == 0) { break; }
      }
    }
  }
  return false;
}



// ---------- Fragment (primary ray + hard shadows) ----------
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
    let s = clamp(dot(normalize(rd), vec3<f32>(0.0,1.0,0.0)) * 0.5 + 0.5, 0.0, 1.0);
    return vec4<f32>(mix(vec3<f32>(0.06,0.08,0.12), vec3<f32>(0.30,0.45,0.70), s), 1.0);
  }

  // Stack-based traversal
  var S: array<StackEntry, 64>;
  var sp: i32 = 0;

  let root = UWorld.root_index;
  let root_entry = intersect_aabb(ro, rd, bbox_min, bbox_max);
  push(&S, &sp, StackEntry(root, bbox_min, bbox_max, root_entry.x, root_entry.y));

  var hit_t: f32 = 1e30;
  var hit_col: vec3<f32> = vec3<f32>(0.0);
  var hit_bmin: vec3<f32> = vec3<f32>(0.0);
  var hit_bmax: vec3<f32> = vec3<f32>(0.0);

  loop {
    if (sp == 0) { break; }
    let e = pop(&S, &sp);
    if (e.tmin > hit_t || e.tmax < 0.0) { continue; }

    let n = Nodes[e.idx];

    if (n.tag == 1u) {
      hit_t = max(e.tmin, 0.0);
      hit_bmin = e.bmin;
      hit_bmax = e.bmax;

      // simple material from value (low 32 bits): hash to a color
      hit_col = Palette[n.value];
      break;
    }

    if (n.tag == 2u) {
      let size = e.bmax - e.bmin;
      let half = size * 0.5;
      let base = e.bmin;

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
          let rank = rank_bits(n.mask, oct);
          let child = Child[n.first_child + rank];

          // insertion sort by tnear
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

      for (var i: i32 = cnt - 1; i >= 0; i -= 1) {
        if (tnear[i] > hit_t) { continue; }
        push(&S, &sp, StackEntry(child_idx[i], bmins[i], bmaxs[i], tnear[i], tfar[i]));
        if (i == 0) { break; }
      }
    }
  }

  // Miss => background
  if (hit_t >= 1e29) {
    let s = clamp(dot(normalize(rd), vec3<f32>(0.0,1.0,0.0)) * 0.5 + 0.5, 0.0, 1.0);
    return vec4<f32>(mix(vec3<f32>(0.06,0.08,0.12), vec3<f32>(0.30,0.45,0.70), s), 1.0);
  }

  // Geometric face normal from the cube we entered
  // (axis whose near t is the largest)
  let inv = 1.0 / rd;
  let t0 = (hit_bmin - ro) * inv;
  let t1 = (hit_bmax - ro) * inv;
  let tx0 = min(t0.x, t1.x);
  let ty0 = min(t0.y, t1.y);
  let tz0 = min(t0.z, t1.z);
  let t_enter = max(max(tx0, ty0), tz0);

  var nrm = vec3<f32>(0.0);
  if (t_enter == tx0) {
    // if rd.x>0, we hit x-min face => normal = (-1,0,0), else (+1,0,0)
    nrm = vec3<f32>(select(1.0, -1.0, rd.x > 0.0), 0.0, 0.0);
  } else if (t_enter == ty0) {
    nrm = vec3<f32>(0.0, select(1.0, -1.0, rd.y > 0.0), 0.0);
  } else {
    nrm = vec3<f32>(0.0, 0.0, select(1.0, -1.0, rd.z > 0.0));
  }

  // Lighting
  let L = normalize(ULight.sun_dir.xyz);
  let NdotL = max(dot(nrm, L), 0.0);

  // Shadow ray (small offset to avoid self-hit)
  let vox_size = hit_bmax - hit_bmin;
  let eps = max(1e-3, 1e-3 * max(max(vox_size.x, vox_size.y), vox_size.z));
  let occluded = trace_shadow(ro + rd * hit_t + nrm * eps, L);

  let sun_rgb = ULight.sun_col_intensity.xyz * ULight.sun_col_intensity.w;
  let ambient = vec3<f32>(0.12, 0.12, 0.13);

  let lit = ambient * hit_col + (select(1.0, 0.0, occluded) * NdotL) * sun_rgb * hit_col;
  return vec4<f32>(lit, 1.0);
}
