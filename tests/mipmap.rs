use anyhow::Result;
use gpu_scheduler::{
    gpu::GpuExecutorState,
    mipmap::next_level,
    task::{Priority, TaskResponse},
};
use image::{Rgba, RgbaImage};

#[test]
fn tiles_fit_the_wire_budget_and_preserve_ids() -> Result<()> {
    let input = RgbaImage::new(1025, 513);
    let mut id = 10;
    let result = next_level(&input, Priority::Low, &mut id, |task| {
        task.validate()?;
        assert_eq!(task.priority, Priority::Low);
        Ok(TaskResponse {
            task_id: task.task_id,
            result: Ok(vec![task.task_id as u8; task.output_size as usize]),
            metrics: Default::default(),
        })
    })?;
    assert_eq!(id, 16);
    assert_eq!(result.dimensions(), (512, 256));
    assert_eq!(result[(254, 254)][0], 10);
    assert_eq!(result[(255, 254)][0], 11);
    assert_eq!(result[(511, 255)][0], 15);
    Ok(())
}

// Independent full-image CPU reference, in linear light.
fn reference(src: &RgbaImage, x: u32, y: u32, channel: usize) -> u8 {
    let coord = |i: u32, n: u32| (i as f64 + 0.5) * n as f64 / (n / 2).max(1) as f64 - 0.5;
    let u = coord(x, src.width());
    let v = coord(y, src.height());
    let mut sum = 0.0;
    for (i, wx) in [(u.floor(), 1.0 - u.fract()), (u.ceil(), u.fract())] {
        for (j, wy) in [(v.floor(), 1.0 - v.fract()), (v.ceil(), v.fract())] {
            let s = src[(i as u32, j as u32)][channel] as f64 / 255.0;
            let linear = if channel == 3 {
                s
            } else if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
            sum += linear * wx * wy;
        }
    }
    let s = if channel == 3 {
        sum
    } else if sum <= 0.0031308 {
        sum * 12.92
    } else {
        1.055 * sum.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round() as u8
}

#[test]
#[ignore = "requires a physical GPU"]
fn mipmap_matches_cpu_including_tile_edges() -> Result<()> {
    let mut gpu = GpuExecutorState::new()?;
    let mut id = 1;
    for (w, h) in [(2, 2), (1, 19), (12, 1), (521, 515), (1024, 768)] {
        let src = RgbaImage::from_fn(w, h, |x, y| {
            Rgba([
                (x * 127) as u8,
                (y * 79) as u8,
                (x ^ y) as u8,
                (x * 33 + y * 67) as u8,
            ])
        });
        let dst = next_level(&src, Priority::High, &mut id, |req| gpu.execute(&req))?;
        for (x, y, pixel) in dst.enumerate_pixels() {
            for c in 0..4 {
                let expected = reference(&src, x, y, c);
                assert!(
                    pixel[c].abs_diff(expected) <= 1,
                    "{w}x{h} ({x},{y}) channel {c}: {} vs {expected}",
                    pixel[c]
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires results from the two-client mipmap benchmark"]
fn check_saved_mipmap_results() -> Result<()> {
    let dir = std::env::var_os("MIPMAP_RESULTS")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "results/mipmap-gtx1650".into());
    for (class, side) in [("hp", 512), ("lp", 4096)] {
        let input = image::open(dir.join(format!("{class}.png")))?.into_rgba8();
        let output = image::open(dir.join(format!("{class}-result.png")))?.into_rgba8();
        assert_eq!(input.dimensions(), (side, side));
        assert_eq!(output.dimensions(), (side / 2, side / 2));
        let mut max_error = 0;
        for (x, y, pixel) in output.enumerate_pixels() {
            for c in 0..4 {
                max_error = max_error.max(pixel[c].abs_diff(reference(&input, x, y, c)));
            }
        }
        println!(
            "{class}: {} pixels, max channel error {max_error}",
            side * side / 4
        );
        assert!(max_error <= 1);
    }
    Ok(())
}
