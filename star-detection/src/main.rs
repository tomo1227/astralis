use clap::Parser;
use image::imageops::FilterType;
use image::ImageReader;
use star_detection::{detect_stars_dog, draw_star_points, GrayImageF32, StarDetection};

#[derive(Parser, Debug)]
#[command(name = "star-detection")]
#[command(about = "Milky Way star detection with DoG (OpenCV-free)")]
struct Args {
    #[arg(help = "Input image path (single image)")]
    input: String,

    #[arg(help = "Output image path")]
    output: String,

    #[arg(long, default_value_t = 1.0)]
    sigma_small: f32,

    #[arg(long, default_value_t = 2.2)]
    sigma_large: f32,

    #[arg(long, default_value_t = 0.03)]
    threshold: f32,

    #[arg(long, default_value_t = 4)]
    min_distance: u32,

    #[arg(long, default_value_t = 2)]
    dot_radius: u32,

    #[arg(long, help = "Max dimension for detection only (faster on huge images)")]
    max_dimension: Option<u32>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    if args.sigma_small >= args.sigma_large {
        return Err("sigma_small must be less than sigma_large".into());
    }

    let image = ImageReader::open(&args.input)?.decode()?;
    let detect_image = if let Some(max_dim) = args.max_dimension {
        if max_dim > 0 && (image.width() > max_dim || image.height() > max_dim) {
            image.resize(max_dim, max_dim, FilterType::Triangle)
        } else {
            image.clone()
        }
    } else {
        image.clone()
    };

    let luma = detect_image.to_luma8();
    let gray_f32 = GrayImageF32::from_luma8(&luma);

    let mut detections = detect_stars_dog(
        &gray_f32,
        args.sigma_small,
        args.sigma_large,
        args.threshold,
        args.min_distance,
    );

    if detect_image.width() != image.width() || detect_image.height() != image.height() {
        let sx = image.width() as f32 / detect_image.width() as f32;
        let sy = image.height() as f32 / detect_image.height() as f32;

        detections = detections
            .into_iter()
            .map(|s| StarDetection {
                x: ((s.x as f32 * sx).round() as u32).min(image.width().saturating_sub(1)),
                y: ((s.y as f32 * sy).round() as u32).min(image.height().saturating_sub(1)),
                response: s.response,
            })
            .collect();
    }

    let mut out = image.to_rgb8();
    draw_star_points(&mut out, &detections, args.dot_radius);
    out.save(&args.output)?;

    println!("Detected {} stars", detections.len());
    println!("Saved output to {}", args.output);

    Ok(())
}
