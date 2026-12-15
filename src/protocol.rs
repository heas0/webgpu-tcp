use serde::{Serialize, de::DeserializeOwned};
use std::io::{self, Read, Write};

use crate::task::{MAX_BYTES, MAX_SHADER_BYTES};

pub const MAX_PENDING: usize = 32;
pub const DEFAULT_PORT: u16 = 7878;
const MAX_FRAME: usize = MAX_BYTES + MAX_SHADER_BYTES + 512;

pub fn write_frame<W: Write, T: Serialize>(mut writer: W, value: &T) -> io::Result<()> {
    let data = postcard::to_stdvec(value).map_err(io::Error::other)?;
    check_size(data.len())?;
    writer.write_all(&(data.len() as u32).to_le_bytes())?;
    writer.write_all(&data)
}

pub fn read_frame<R: Read, T: DeserializeOwned>(mut reader: R) -> io::Result<Option<T>> {
    let mut header = [0; 4];
    if reader.read(&mut header[..1])? == 0 {
        return Ok(None);
    }
    reader.read_exact(&mut header[1..])?;
    let size = u32::from_le_bytes(header) as usize;
    check_size(size)?;
    let mut data = vec![0; size];
    reader.read_exact(&mut data)?;
    let (value, tail) = postcard::take_from_bytes(&data).map_err(io::Error::other)?;
    if !tail.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "trailing bytes"));
    }
    Ok(Some(value))
}

fn check_size(size: usize) -> io::Result<()> {
    if !(1..=MAX_FRAME).contains(&size) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid frame length",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{task::TaskRequest, workloads::addition};

    #[test]
    fn framed_stream_and_invalid_lengths() {
        let mut stream = vec![];
        for id in 1..=2 {
            write_frame(&mut stream, &addition(id)).unwrap();
        }
        let mut input = stream.as_slice();
        for id in 1..=2 {
            let task: TaskRequest = read_frame(&mut input).unwrap().unwrap();
            assert_eq!(task.task_id, id);
            task.validate().unwrap();
        }
        assert!(read_frame::<_, TaskRequest>(input).unwrap().is_none());
        for bad in [
            &[0u8; 4][..],
            &[255; 4],
            &[1, 0],
            &[4, 0, 0, 0, 1],
            &[2, 0, 0, 0, 1, 2],
        ] {
            assert!(read_frame::<_, u8>(bad).is_err());
        }
    }
}
