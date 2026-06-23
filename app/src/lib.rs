pub fn load_example(path: &str) -> String {
    match core::load_raw(path) {
        Ok(img) => format!("Loaded RAW: {}x{}", img.width, img.height),
        Err(e) => format!("Error: {}", e),
    }
}
