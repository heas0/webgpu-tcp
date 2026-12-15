//! Fixed-size halos keep the input pixels and transfer volume independent of the radius.
use crate::{
    mipmap::{Tile, assemble},
    task::{Priority, TaskRequest, TaskResponse},
};
use anyhow::{Result, ensure};
use image::RgbaImage;

pub const MAX_RADIUS: u32 = 32;
const TILE: u32 = 416;

pub fn blur(
    source: &RgbaImage,
    priority: Priority,
    radius: u32,
    next_id: &mut u64,
    dispatch: impl FnMut(TaskRequest) -> Result<TaskResponse>,
) -> Result<RgbaImage> {
    assemble(
        source.width(),
        source.height(),
        tiles(source, priority, radius, *next_id)?,
        next_id,
        dispatch,
    )
}

pub fn tiles(
    source: &RgbaImage,
    priority: Priority,
    radius: u32,
    first_id: u64,
) -> Result<impl Iterator<Item = Tile> + '_> {
    let (w, h) = source.dimensions();
    ensure!(w > 0 && h > 0, "empty image");
    ensure!(
        (1..=MAX_RADIUS).contains(&radius),
        "radius must be 1..={MAX_RADIUS}"
    );
    let sigma = radius as f64 / 3.0;
    let weight = |i: u32| (-0.5 * (i as f64 / sigma).powi(2)).exp();
    let norm = 1.0 + 2.0 * (1..=radius).map(weight).sum::<f64>();
    let weights = (0..=MAX_RADIUS).map(|i| {
        if i <= radius {
            (weight(i) / norm) as f32
        } else {
            0.0
        }
    });
    let linear = (0..256).map(|i| {
        let s = i as f32 / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    });
    let table: Vec<u8> = weights.chain(linear).flat_map(f32::to_le_bytes).collect();
    let positions = (0..h)
        .step_by(TILE as usize)
        .flat_map(move |y| (0..w).step_by(TILE as usize).map(move |x| (x, y)));
    Ok(positions.enumerate().map(move |(index, (x, y))| {
        let width = TILE.min(w - x);
        let height = TILE.min(h - y);
        let params = [width, height, radius, MAX_RADIUS]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .chain(table.iter().copied())
            // WGSL rounds the struct size to the alignment of vec2u.
            .chain([0; 4])
            .collect();
        // Clamp at the original image boundary, never at an internal seam.
        let padded = RgbaImage::from_fn(width + 2 * MAX_RADIUS, height + 2 * MAX_RADIUS, |i, j| {
            let sx = (x + i).saturating_sub(MAX_RADIUS).min(w - 1);
            let sy = (y + j).saturating_sub(MAX_RADIUS).min(h - 1);
            source[(sx, sy)]
        });
        Tile {
            x,
            y,
            width,
            height,
            task: TaskRequest {
                task_id: first_id + index as u64,
                priority,
                wgsl_source: include_str!("../shaders/gaussian.wgsl").into(),
                entry_point: Some("gaussian".into()),
                input_buffers: vec![params, padded.into_raw()],
                output_size: u64::from(width * height * 4),
                workgroups: [width.div_ceil(8), height.div_ceil(8), 1],
            },
        }
    }))
}
