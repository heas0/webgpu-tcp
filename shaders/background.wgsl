@group(0) @binding(0) var<storage, read> params: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(64)
fn background(@builtin(global_invocation_id) id: vec3<u32>) {
    var x = id.x + params[0];
    for (var i = 0u; i < params[1]; i++) {
        x = (x ^ (x >> 16u)) * 0x7feb352du + 0x846ca68bu;
    }
    out[id.x] = x;
}
