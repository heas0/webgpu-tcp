// Direct 2-D convolution. One dispatch per tile for every kernel radius.
struct Params {
    size: vec2u,
    radius: u32,
    halo: u32,
    weights: array<f32, 33>,
    linear: array<f32, 256>,
}
@group(0) @binding(0) var<storage, read> p: Params;
@group(0) @binding(1) var<storage, read> pixels: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(8, 8)
fn gaussian(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= p.size) { return; }
    let stride = p.size.x + 2u * p.halo;
    let center = (id.y + p.halo) * stride + id.x + p.halo;
    let r = i32(p.radius);
    var accum = vec4f(0.0);
    for (var dy = -r; dy <= r; dy++) {
        let offset = i32(center) + dy * i32(stride);
        var row = vec4f(0.0);
        for (var dx = -r; dx <= r; dx++) {
            let rgba = pixels[u32(offset + dx)];
            let rgb = vec3f(p.linear[rgba & 255u], p.linear[(rgba >> 8u) & 255u],
                            p.linear[(rgba >> 16u) & 255u]);
            let alpha = f32(rgba >> 24u) / 255.0;
            row += vec4f(rgb, 1.0) * (alpha * p.weights[abs(dx)]);
        }
        accum += row * p.weights[abs(dy)];
    }
    let linear = accum.rgb / max(accum.a, 1e-20);
    let srgb = select(1.055 * pow(linear, vec3f(1.0 / 2.4)) - 0.055,
                      12.92 * linear, linear <= vec3f(0.0031308));
    output[id.y * p.size.x + id.x] = pack4x8unorm(vec4f(srgb, accum.a));
}
