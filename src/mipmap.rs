//! One mip level, split into independent requests to fit the IPC budget.
use anyhow::{Result, ensure};
use image::{GenericImage, GenericImageView, RgbaImage};

use crate::task::{Priority, TaskRequest, TaskResponse};

// At most 511 x 511 RGBA pixels (including overlap) and 32 bytes of metadata.
const TILE: u32 = 255;

pub struct Tile {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub task: TaskRequest,
}

pub fn next_level(
    source: &RgbaImage,
    priority: Priority,
    next_id: &mut u64,
    dispatch: impl FnMut(TaskRequest) -> Result<TaskResponse>,
) -> Result<RgbaImage> {
    let (w, h) = source.dimensions();
    ensure!(w > 0 && h > 0 && (w, h) != (1, 1), "no smaller mip level");
    let (dw, dh) = ((w / 2).max(1), (h / 2).max(1));
    assemble(dw, dh, tiles(source, priority, *next_id), next_id, dispatch)
}

pub(crate) fn assemble(
    width: u32,
    height: u32,
    tiles: impl Iterator<Item = Tile>,
    next_id: &mut u64,
    mut dispatch: impl FnMut(TaskRequest) -> Result<TaskResponse>,
) -> Result<RgbaImage> {
    let mut output = RgbaImage::new(width, height);
    for tile in tiles {
        tile.task.validate()?;
        let response = dispatch(tile.task)?;
        ensure!(response.task_id == *next_id, "unexpected task ID");
        *next_id += 1;
        let bytes = response.result?;
        ensure!(
            bytes.len() == (tile.width * tile.height * 4) as usize,
            "invalid tile length"
        );
        let result = RgbaImage::from_raw(tile.width, tile.height, bytes).unwrap();
        output.copy_from(&result, tile.x, tile.y)?;
    }
    Ok(output)
}

/// Independent requests shared by the sequential client and the pipelined benchmark.
pub fn tiles(
    source: &RgbaImage,
    priority: Priority,
    first_id: u64,
) -> impl Iterator<Item = Tile> + '_ {
    let (w, h) = source.dimensions();
    let (dw, dh) = ((w / 2).max(1), (h / 2).max(1));
    (0..dh).step_by(TILE as usize).flat_map(move |y| {
        (0..dw).step_by(TILE as usize).map(move |x| {
            let (tw, th) = ((dw - x).min(TILE), (dh - y).min(TILE));
            // On odd axes the bilinear footprint can reach one texel further.
            let iw = (2 * tw + w % 2).min(w - 2 * x);
            let ih = (2 * th + h % 2).min(h - 2 * y);
            let tile = source.view(2 * x, 2 * y, iw, ih).to_image();
            let params = [w, h, x, y, iw, ih, tw, th]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            let task = TaskRequest {
                task_id: first_id
                    + u64::from(y / TILE) * u64::from(dw.div_ceil(TILE))
                    + u64::from(x / TILE),
                priority,
                wgsl_source: include_str!("../shaders/mipmap.wgsl").into(),
                entry_point: Some("downsample".into()),
                input_buffers: vec![params, tile.into_raw()],
                output_size: u64::from(tw * th * 4),
                workgroups: [tw.div_ceil(8), th.div_ceil(8), 1],
            };
            Tile {
                x,
                y,
                width: tw,
                height: th,
                task,
            }
        })
    })
}
