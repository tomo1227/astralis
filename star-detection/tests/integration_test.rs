use std::fs;
use std::path::PathBuf;

use image::imageops::FilterType;
use image::ImageReader;
use star_detection::{detect_stars_dog, draw_star_points, GrayImageF32};

fn first_test_image() -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../testdata");
    let mut files = fs::read_dir(&dir)
        .expect("testdata directory should exist")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .map(|e| {
                    let e = e.to_ascii_lowercase();
                    e == "jpg" || e == "jpeg" || e == "png"
                })
                .unwrap_or(false)
        })
        .collect::<Vec<PathBuf>>();

    files.sort();
    files
        .into_iter()
        .next()
        .expect("at least one image should exist in testdata")
}

#[test]
fn detects_some_stars_on_real_image() {
    let path = first_test_image();
    let image = ImageReader::open(&path)
        .expect("image should open")
        .decode()
        .expect("image should decode");

    let resized = image.resize(1024, 1024, FilterType::Triangle);

    let luma = resized.to_luma8();
    let f32_img = GrayImageF32::from_luma8(&luma);

    let stars = detect_stars_dog(&f32_img, 1.0, 2.2, 0.015, 4);
    assert!(!stars.is_empty(), "expected at least one detected star");

    let mut out = resized.to_rgb8();
    draw_star_points(&mut out, &stars, 2);
    assert_eq!(out.width(), resized.width());
    assert_eq!(out.height(), resized.height());
}
