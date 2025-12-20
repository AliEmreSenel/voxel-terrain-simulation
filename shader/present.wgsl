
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

@fragment
fn fs_present(in: VSOut) -> @location(0) vec4<f32> {
  return textureSample(ray_tex, ray_sampler, in.uv);
}
