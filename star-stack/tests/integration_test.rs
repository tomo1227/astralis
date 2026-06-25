use std::path::PathBuf;

use image::ImageReader;
use star_stack::{
    detect_stars_for_stack, estimate_similarity_from_reference_stars, stack_images_sigma_clip,
    SimilarityTransform, StackConfig,
};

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

    let images = paths
        .iter()
        .map(|p| ImageReader::open(p).expect("open image").decode().expect("decode image"))
        .collect::<Vec<_>>();

    let cfg = StackConfig {
        max_dimension: Some(1024),
        threshold: 0.02,
        ..StackConfig::default()
    };

    let reference = &images[0];
    let reference_stars = detect_stars_for_stack(reference, &cfg);
    assert!(!reference_stars.is_empty(), "reference stars should not be empty");

    let mut transforms = Vec::with_capacity(images.len());
    transforms.push(SimilarityTransform::identity());

    let mut prior = SimilarityTransform::identity();
    for img in images.iter().skip(1) {
        let t = estimate_similarity_from_reference_stars(
            reference,
            img,
            &reference_stars,
            prior,
            12,
            0.1,
        );
        transforms.push(t);
        prior = t;
    }

    let out =
        stack_images_sigma_clip(&images, &transforms, 2.5, 2).expect("stack should succeed");
    assert_eq!(out.width(), images[0].width());
    assert_eq!(out.height(), images[0].height());
}
