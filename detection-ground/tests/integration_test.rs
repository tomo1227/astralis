use image::ImageReader;

#[test]
fn can_generate_mask_from_real_image() {
    let img = ImageReader::open("../testdata/DSC01521.jpg")
        .expect("open image")
        .decode()
        .expect("decode image");

    let mask = detection_ground::detect_ground_mask(&img);
    assert_eq!(mask.width(), img.width());
    assert_eq!(mask.height(), img.height());
}
