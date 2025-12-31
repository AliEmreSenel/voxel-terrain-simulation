struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VSOut {
  var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -3.0), vec2<f32>(3.0, 1.0), vec2<f32>(-1.0, 1.0));
  return VSOut(vec4<f32>(p[vid], 0.0, 1.0), p[vid] * 0.5 + 0.5);
}

@group(0) @binding(0) var ray_tex : texture_2d<f32>;
@group(0) @binding(1) var ray_sampler : sampler;

fn get_luma(color: vec3<f32>) -> f32 { return dot(color, vec3<f32>(0.299, 0.587, 0.114)); }

fn apply_fxaa_and_sharpen(uv: vec2<f32>, tex_dims: vec2<f32>) -> vec3<f32> {
    let rcpRes = 1.0 / tex_dims;
    let rgbM   = textureSample(ray_tex, ray_sampler, uv).xyz;
    let rgbNW  = textureSample(ray_tex, ray_sampler, uv + vec2<f32>(-1.0, -1.0) * rcpRes).xyz;
    let rgbNE  = textureSample(ray_tex, ray_sampler, uv + vec2<f32>( 1.0, -1.0) * rcpRes).xyz;
    let rgbSW  = textureSample(ray_tex, ray_sampler, uv + vec2<f32>(-1.0,  1.0) * rcpRes).xyz;
    let rgbSE  = textureSample(ray_tex, ray_sampler, uv + vec2<f32>( 1.0,  1.0) * rcpRes).xyz;

    let lumaM  = get_luma(rgbM);
    let lumaNW = get_luma(rgbNW);
    let lumaNE = get_luma(rgbNE);
    let lumaSW = get_luma(rgbSW);
    let lumaSE = get_luma(rgbSE);
    let lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
    let lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));

    var dir = vec2<f32>(-((lumaNW + lumaNE) - (lumaSW + lumaSE)), ((lumaNW + lumaSW) - (lumaNE + lumaSE)));
    let dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * (0.25 * 0.125), 0.0078125);
    let rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = min(vec2<f32>(8.0, 8.0), max(vec2<f32>(-8.0, -8.0), dir * rcpDirMin)) * rcpRes;

    let rgbA = 0.5 * (textureSample(ray_tex, ray_sampler, uv + dir * (1.0/3.0 - 0.5)).xyz + textureSample(ray_tex, ray_sampler, uv + dir * (2.0/3.0 - 0.5)).xyz);
    let rgbB = rgbA * 0.5 + 0.25 * (textureSample(ray_tex, ray_sampler, uv + dir * -0.5).xyz + textureSample(ray_tex, ray_sampler, uv + dir * 0.5).xyz);
    let lumaB = get_luma(rgbB);

    var color = select(rgbB, rgbA, (lumaB < lumaMin) || (lumaB > lumaMax));

    // Simple Sharpening (Contrast Adaptive-ish) using the neighbor samples we already took
    let blur = (rgbNW + rgbNE + rgbSW + rgbSE) * 0.25;
    color = color + (color - blur) * 0.15; // 0.15 strength
    return color;
}

fn apply_chromatic_aberration(uv: vec2<f32>, col_center: vec3<f32>, dims: vec2<f32>) -> vec3<f32> {
    let dist = length(uv - 0.5);
    // Only apply aberration at edges
    let strength = smoothstep(0.2, 0.8, dist) * 2.0;
    let offset = vec2<f32>(strength / dims.x, 0.0);

    // We reuse the FXAA result for Green (Center) and offset Red/Blue slightly
    let r = textureSample(ray_tex, ray_sampler, uv + offset).x;
    let b = textureSample(ray_tex, ray_sampler, uv - offset).z;
    return vec3<f32>(r, col_center.y, b);
}

fn apply_dither(col: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let noise = fract(sin(dot(uv, vec2<f32>(12.9898, 78.233))) * 43758.5453);
    return col + (noise - 0.5) / 255.0;
}

@fragment
fn fs_present(in: VSOut) -> @location(0) vec4<f32> {
  let dims = vec2<f32>(textureDimensions(ray_tex));

  // 1. Anti-Aliasing + Subtle Sharpen
  var col = apply_fxaa_and_sharpen(in.uv, dims);

  // 2. Chromatic Aberration (Lens Distortion Effect)
  col = apply_chromatic_aberration(in.uv, col, dims);

  // 3. Subtle Film Grain (Static) to reduce "digital" look
  let grain = (fract(sin(dot(in.uv, vec2<f32>(17.0, 43.0))) * 10000.0) - 0.5) * 0.015;
  col += grain;

  // 4. Dithering (Removes banding in dark/foggy areas)
  col = apply_dither(col, in.uv);

  return vec4<f32>(col, 1.0);
}
