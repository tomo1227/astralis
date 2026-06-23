use rawloader::decode_file;

pub struct RawImage {
    pub pixels: Vec<f32>,
    pub width: usize,
    pub height: usize,
}

pub fn load_raw(path: &str) -> Result<RawImage, String> {
    let raw = decode_file(path).map_err(|e| e.to_string())?;

    let width = raw.width as usize;
    let height = raw.height as usize;

    let max_value = raw
        .whitelevels
        .iter()
        .copied()
        .max()
        .unwrap_or(65535) as f32;

    let pixels: Vec<f32> = match raw.data {
        rawloader::RawImageData::Integer(data) => {
            data.iter()
                .map(|v| *v as f32 / max_value)
                .collect()
        }
        rawloader::RawImageData::Float(data) => {
            data.iter()
                .map(|v| *v / max_value)
                .collect()
        }
    };

    Ok(RawImage { pixels, width, height })
}
