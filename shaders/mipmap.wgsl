// Compute equivalent of the linear sRGB blit in gfx-rs/wgpu's mipmap example.
struct Params {
    source: vec2<u32>,
    origin: vec2<u32>,
    input_size: vec2<u32>,
    output_size: vec2<u32>,
}
@group(0) @binding(0) var<storage, read> p: Params;
@group(0) @binding(1) var<storage, read> pixels: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;

fn load_linear(pos: vec2<u32>) -> vec4<f32> {
    let xy = min(pos, p.input_size - 1u);
    let s = unpack4x8unorm(pixels[xy.y * p.input_size.x + xy.x]);
    let rgb = select(pow((s.rgb + 0.055) / 1.055, vec3f(2.4)),
                     s.rgb / 12.92, s.rgb <= vec3f(0.04045));
    return vec4f(rgb, s.a);
}

@compute @workgroup_size(8, 8)
fn downsample(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= p.output_size) { return; }

    // Use full-image pixel centers even where a tile meets its neighbour.
    let dst = max(p.source / 2u, vec2u(1u));
    // source = 2 * dst + remainder. Keep the large integer offset local.
    let uv = (vec2f(p.origin + id.xy) + 0.5) / vec2f(dst);
    let pos = vec2f(id.xy * 2u) + 0.5 + uv * (vec2f(p.source) - 2.0 * vec2f(dst));
    let base = vec2u(pos);
    let t = fract(pos);
    let top = mix(load_linear(base), load_linear(base + vec2u(1, 0)), t.x);
    let bottom = mix(load_linear(base + vec2u(0, 1)), load_linear(base + vec2u(1, 1)), t.x);
    let c = mix(top, bottom, t.y);
    let rgb = select(1.055 * pow(c.rgb, vec3f(1.0 / 2.4)) - 0.055,
                     12.92 * c.rgb, c.rgb <= vec3f(0.0031308));
    output[id.y * p.output_size.x + id.x] = pack4x8unorm(vec4f(rgb, c.a));
}
