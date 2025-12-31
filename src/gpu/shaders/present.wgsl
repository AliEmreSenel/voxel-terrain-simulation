struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VSOut {
  var p = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -3.0),
    vec2<f32>( 3.0,  1.0),
    vec2<f32>(-1.0,  1.0)
  );
  var out: VSOut;
  out.pos = vec4<f32>(p[vid], 0.0, 1.0);
  out.uv = p[vid] * 0.5 + vec2<f32>(0.5, 0.5);
  return out;
}

@group(0) @binding(0)
var ray_tex : texture_2d<f32>;

@group(0) @binding(1)
var ray_sampler : sampler;

// --- FXAA HELPERS ---
fn get_luma(color: vec3<f32>) -> f32 {
    return dot(color, vec3<f32>(0.299, 0.587, 0.114));
}

fn apply_fxaa(uv: vec2<f32>, tex_dims: vec2<f32>) -> vec4<f32> {
    let FXAA_SPAN_MAX = 8.0;
    let FXAA_REDUCE_MUL = 1.0/8.0;
    let FXAA_REDUCE_MIN = 1.0/128.0;

    let res = tex_dims;
    let rcpRes = 1.0 / res;

    let rgbNW = textureSample(ray_tex, ray_sampler, uv + vec2<f32>(-1.0, -1.0) * rcpRes).xyz;
    let rgbNE = textureSample(ray_tex, ray_sampler, uv + vec2<f32>( 1.0, -1.0) * rcpRes).xyz;
    let rgbSW = textureSample(ray_tex, ray_sampler, uv + vec2<f32>(-1.0,  1.0) * rcpRes).xyz;
    let rgbSE = textureSample(ray_tex, ray_sampler, uv + vec2<f32>( 1.0,  1.0) * rcpRes).xyz;
    let rgbM  = textureSample(ray_tex, ray_sampler, uv).xyz;

    let lumaNW = get_luma(rgbNW);
    let lumaNE = get_luma(rgbNE);
    let lumaSW = get_luma(rgbSW);
    let lumaSE = get_luma(rgbSE);
    let lumaM  = get_luma(rgbM);

    let lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
    let lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));

    // Edge Detection
    var dir = vec2<f32>(
        -((lumaNW + lumaNE) - (lumaSW + lumaSE)),
        ((lumaNW + lumaSW) - (lumaNE + lumaSE))
    );

    let dirReduce = max(
        (lumaNW + lumaNE + lumaSW + lumaSE) * (0.25 * FXAA_REDUCE_MUL),
        FXAA_REDUCE_MIN
    );
    let rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);

    dir = min(vec2<f32>(FXAA_SPAN_MAX,  FXAA_SPAN_MAX),
          max(vec2<f32>(-FXAA_SPAN_MAX, -FXAA_SPAN_MAX),
          dir * rcpDirMin)) * rcpRes;

    let rgbA = (1.0/2.0) * (
        textureSample(ray_tex, ray_sampler, uv + dir * (1.0/3.0 - 0.5)).xyz +
        textureSample(ray_tex, ray_sampler, uv + dir * (2.0/3.0 - 0.5)).xyz);
    let rgbB = rgbA * (1.0/2.0) + (1.0/4.0) * (
        textureSample(ray_tex, ray_sampler, uv + dir * (0.0/3.0 - 0.5)).xyz +
        textureSample(ray_tex, ray_sampler, uv + dir * (3.0/3.0 - 0.5)).xyz);

    let lumaB = get_luma(rgbB);

    if((lumaB < lumaMin) || (lumaB > lumaMax)) {
        return vec4<f32>(rgbA, 1.0);
    } else {
        return vec4<f32>(rgbB, 1.0);
    }
}

@fragment
fn fs_present(in: VSOut) -> @location(0) vec4<f32> {
  // Use texture dimensions directly for resolution independence
  let dims = vec2<f32>(textureDimensions(ray_tex));
  return apply_fxaa(in.uv, dims);
}
