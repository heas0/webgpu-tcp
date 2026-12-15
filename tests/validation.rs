use gpu_scheduler::{
    task::{MAX_BYTES, MAX_SHADER_BYTES},
    workloads::addition,
};

#[test]
fn rejects_bad_buffer_sizes_and_excess_inputs() {
    let mut req = addition(0);
    for size in [0, 1, 6, MAX_BYTES as u64 + 4, u64::MAX] {
        req.output_size = size;
        assert!(req.validate().is_err());
    }
    req.output_size = MAX_BYTES as u64;
    for inputs in [
        vec![vec![]],
        vec![vec![0; 3]],
        vec![vec![0; 4]; 8],
        vec![vec![0; MAX_BYTES], vec![0; 4]],
    ] {
        req.input_buffers = inputs;
        assert!(req.validate().is_err());
    }
    req.input_buffers = vec![vec![0; 4]; 7];
    req.validate().unwrap();
    req.input_buffers.clear();
    req.validate().unwrap();
}

#[test]
fn checks_dispatch_and_shader_metadata() {
    let mut req = addition(0);
    for size in [[0, 1, 1], [1, 65_536, 1], [1, 1, 0]] {
        req.workgroups = size;
        assert!(req.validate().is_err());
    }
    req.workgroups = [1, 65535, 1];
    req.validate().unwrap();
    req.entry_point = Some(" ".into());
    assert!(req.validate().is_err());
    req.entry_point = None;
    for src in ["\n ".to_owned(), "x".repeat(MAX_SHADER_BYTES + 1)] {
        req.wgsl_source = src;
        assert!(req.validate().is_err());
    }
}
