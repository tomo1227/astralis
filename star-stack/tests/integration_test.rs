use std::path::PathBuf;

use image::ImageReader;
use star_stack::{
    estimate_similarity_from_reference_stars, stack_images_sigma_clip, SimilarityTransform,
};
use star_detection::{detect_stars_dog, GrayImageF32};

fn test_paths(limit: usize) -> Vec<PathBuf> {
    let mut files = std::fs::read_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../testdata"))
        .expect("testdata should exist")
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
        .collect::<Vec<_>>();

    files.sort();
    files.truncate(limit);
    files
}

#[test]
fn stacks_real_testdata_images() {
    let paths = test_paths(3);
    assert!(paths.len() >= 2, "need at least 2 test images");

    let reference = ImageReader::open(&paths[0])
        .expect("open image")
        .decode()
        .expect("decode image");
    let reference_luma = reference.to_luma8();
    let reference_f32 = GrayImageF32::from_luma8(&reference_luma);
    let reference_stars = detect_stars_dog(&reference_f32, 1.0, 2.2, 0.02, 4);
    assert!(!reference_stars.is_empty(), "reference stars should not be empty");

    let mut transforms = Vec::with_capacity(paths.len());
    transforms.push(SimilarityTransform::identity());

    let mut prior = SimilarityTransform::identity();
    for p in paths.iter().skip(1) {
        let img = ImageReader::open(p)
            .expect("open image")
            .decode()
            .expect("decode image");
        let t = estimate_similarity_from_reference_stars(
            &reference,
            &img,
            &reference_stars,
            prior,
            12,
            0.1,
        );
        transforms.push(t);
        prior = t;
    }

    let out = stack_images_sigma_clip(&paths, &transforms, 2.5, 2).expect("stack should succeed");
    assert_eq!(out.width(), reference.width());
    assert_eq!(out.height(), reference.height());
}
