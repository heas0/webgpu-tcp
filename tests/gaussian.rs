use anyhow::Result;
use gpu_scheduler::{
    gaussian::{blur, tiles},
    gpu::GpuExecutorState,
    task::Priority,
};
use image::{Rgba, RgbaImage};

// Independent f64 CPU reference: two separable passes over the entire image,
// keeping only a sliding window of horizontal results in memory.
fn compare(src: &RgbaImage, dst: &RgbaImage, r: usize) {
    let (w, h) = src.dimensions();
    assert_eq!(src.dimensions(), dst.dimensions());
    let weights: Vec<_> = (0..=2 * r)
        .map(|i| {
            let x = i as f64 - r as f64;
            (-4.5 * x * x / (r * r) as f64).exp()
        })
        .collect();
    let norm = weights.iter().sum::<f64>().powi(2);
    let mut rows = std::collections::VecDeque::new();
    let mut max_error = 0;
    for j in 0..h as usize + 2 * r {
        let y = j.saturating_sub(r).min(h as usize - 1) as u32;
        let pixels: Vec<_> = (0..w)
            .map(|x| {
                let [red, green, blue, a] = src[(x, y)].0;
                let linear = |b: u8| {
                    let v = b as f64 / 255.0;
                    let l = if v <= 0.04045 {
                        v / 12.92
                    } else {
                        ((v + 0.055) / 1.055).powf(2.4)
                    };
                    l * a as f64
                };
                [linear(red), linear(green), linear(blue), a as f64]
            })
            .collect();
        let mut row = vec![[0.0; 4]; w as usize];
        for (x, out) in row.iter_mut().enumerate() {
            for (i, k) in weights.iter().enumerate() {
                let pixel = pixels[(x + i).saturating_sub(r).min(w as usize - 1)];
                for c in 0..4 {
                    out[c] += pixel[c] * k;
                }
            }
        }
        rows.push_back(row);
        if j < 2 * r {
            continue;
        }
        let mut sum = vec![[0.0; 4]; w as usize];
        for (row, k) in rows.iter().zip(&weights) {
            for (out, pixel) in sum.iter_mut().zip(row) {
                for c in 0..4 {
                    out[c] += pixel[c] * k;
                }
            }
        }
        rows.pop_front();
        for (x, s) in sum.iter().enumerate() {
            let encode = |v: f64| {
                let l = if s[3] > 0.0 { v / s[3] } else { 0.0 };
                let rgb = if l <= 0.0031308 {
                    12.92 * l
                } else {
                    1.055 * l.powf(1.0 / 2.4) - 0.055
                };
                (rgb * 255.0).round() as u8
            };
            let expected = [
                encode(s[0]),
                encode(s[1]),
                encode(s[2]),
                (s[3] / norm).round() as u8,
            ];
            let pos = (x as u32, (j - 2 * r) as u32);
            for (actual, reference) in dst[pos].0.into_iter().zip(expected) {
                let diff = actual.abs_diff(reference);
                assert!(diff <= 1, "r={r}, {pos:?}: {actual} vs {reference}");
                max_error = max_error.max(diff);
            }
        }
    }
    println!("{w}x{h}, radius {r}, max channel error {max_error}");
}

#[test]
fn radius_does_not_change_payload_or_layout() -> Result<()> {
    let input = RgbaImage::new(512, 512);
    for bad in [0, 33] {
        assert!(tiles(&input, Priority::Low, bad, 1).is_err());
    }
    for (a, b) in tiles(&input, Priority::Low, 1, 1)?.zip(tiles(&input, Priority::Low, 32, 1)?) {
        a.task.validate()?;
        b.task.validate()?;
        assert_eq!(a.task.input_buffers[1], b.task.input_buffers[1]);
        assert_eq!(a.task.output_size, b.task.output_size);
        assert_eq!(a.task.workgroups, b.task.workgroups);
        assert_eq!(
            postcard::to_stdvec(&a.task)?.len(),
            postcard::to_stdvec(&b.task)?.len()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a physical GPU"]
fn gaussian_matches_cpu_across_tile_edges() -> Result<()> {
    let mut gpu = GpuExecutorState::new()?;
    let mut id = 1;
    for (w, h, r) in [
        (1, 1, 1),
        (1, 29, 32),
        (417, 419, 2),
        (425, 431, 12),
        (445, 433, 22),
        (432, 16, 32),
    ] {
        let src = RgbaImage::from_fn(w, h, |x, y| {
            Rgba([
                (x * 31) as u8,
                (y * 43) as u8,
                (x * y) as u8,
                ((x + y) * 71) as u8,
            ])
        });
        let dst = blur(&src, Priority::High, r, &mut id, |req| gpu.execute(&req))?;
        compare(&src, &dst, r as usize);
    }
    Ok(())
}

#[test]
#[ignore = "requires output of the Gaussian benchmark"]
fn check_saved_gaussian_results() -> Result<()> {
    if let Some(dir) = std::env::var_os("GAUSSIAN_RESULTS") {
        return check_directory(std::path::Path::new(&dir));
    }
    for radius in [2, 12, 22] {
        check_directory(std::path::Path::new(&format!(
            "results/gaussian-gtx1650/r{radius}-a"
        )))?;
    }
    Ok(())
}

fn check_directory(dir: &std::path::Path) -> Result<()> {
    let config = std::fs::read_to_string(dir.join("config.txt"))?;
    let radius = config
        .split_whitespace()
        .find_map(|s| s.strip_prefix("lp_radius="))
        .unwrap()
        .parse()?;
    for (class, r) in [("hp", 2), ("lp", radius)] {
        compare(
            &image::open(dir.join(format!("{class}.png")))?.into_rgba8(),
            &image::open(dir.join(format!("{class}-result.png")))?.into_rgba8(),
            r,
        );
    }
    Ok(())
}
