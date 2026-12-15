use crate::task::{Priority, TaskRequest};
use anyhow::{Result, ensure};

const ADD_LEN: u32 = 257;
const LP_LEN: u32 = 65_536;

fn bytes(words: impl IntoIterator<Item = u32>) -> Vec<u8> {
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

pub fn addition(task_id: u64) -> TaskRequest {
    let seed = task_id as u32;
    TaskRequest {
        task_id,
        priority: Priority::High,
        wgsl_source: include_str!("../shaders/add.wgsl").into(),
        entry_point: Some("add".into()),
        input_buffers: vec![
            bytes(0..ADD_LEN),
            bytes((0..ADD_LEN).map(|i| seed.wrapping_add(i * 2))),
        ],
        output_size: (ADD_LEN * 4).into(),
        workgroups: [ADD_LEN.div_ceil(64), 1, 1],
    }
}

pub fn background(task_id: u64, iterations: u32) -> TaskRequest {
    TaskRequest {
        task_id,
        priority: Priority::Low,
        wgsl_source: include_str!("../shaders/background.wgsl").into(),
        entry_point: None,
        input_buffers: vec![bytes([task_id as u32, iterations])],
        output_size: (LP_LEN * 4).into(),
        workgroups: [LP_LEN / 64, 1, 1],
    }
}

pub fn verify(priority: Priority, id: u64, iterations: u32, output: &[u8]) -> Result<()> {
    let word = |i: u32| {
        let start = i as usize * 4;
        u32::from_le_bytes(output[start..start + 4].try_into().unwrap())
    };
    match priority {
        Priority::High => {
            ensure!(
                output.len() == ADD_LEN as usize * 4,
                "wrong addition length"
            );
            for i in 0..ADD_LEN {
                ensure!(
                    word(i) == (id as u32).wrapping_add(3 * i),
                    "addition mismatch at {i}"
                );
            }
        }
        Priority::Low => {
            ensure!(output.len() == LP_LEN as usize * 4, "wrong LP length");
            for i in [0, LP_LEN / 2, LP_LEN - 1] {
                let mut x = i.wrapping_add(id as u32);
                for _ in 0..iterations {
                    x = (x ^ (x >> 16))
                        .wrapping_mul(0x7feb352d)
                        .wrapping_add(0x846ca68b);
                }
                ensure!(word(i) == x, "LP mismatch at {i}");
            }
        }
    }
    Ok(())
}
