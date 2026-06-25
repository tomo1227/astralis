use clap::Parser;
use image::ImageReader;
use std::fs;

use detection_ground::StarPoint;

#[derive(Parser, Debug)]
#[command(name = "detection-ground")]
#[command(about = "Detect sky mask from a single image")]
struct Args {
    #[arg(help = "Input image path")]
    input: String,

    #[arg(help = "Output sky mask image path")]
    output: String,

    #[arg(long, help = "Optional CSV file: x,y,intensity per line")]
    stars: Option<String>,

    #[arg(long = "extra-input", help = "Additional input image path (repeatable)")]
    extra_inputs: Vec<String>,

    #[arg(long, default_value_t = 1280, help = "Max dimension used for analysis")]
    analysis_max_dimension: u32,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    let mask = if args.extra_inputs.is_empty() {
        let img = ImageReader::open(&args.input)?.decode()?;
        if let Some(stars_path) = &args.stars {
            let stars = parse_stars_csv(stars_path)?;
            detection_ground::detect_sky_mask_with_max_dimension(
                &img,
                &stars,
                args.analysis_max_dimension,
            )
        } else {
            detection_ground::detect_sky_mask_auto_with_max_dimension(&img, args.analysis_max_dimension)
        }
    } else {
        if args.stars.is_some() {
            return Err("--stars cannot be used together with --extra-input".into());
        }

        let mut images = Vec::with_capacity(1 + args.extra_inputs.len());
        images.push(ImageReader::open(&args.input)?.decode()?);
        for p in &args.extra_inputs {
            images.push(ImageReader::open(p)?.decode()?);
        }

        detection_ground::detect_sky_mask_multi_with_max_dimension(&images, args.analysis_max_dimension)
    };

    mask.save(&args.output)?;

    println!("Saved sky mask to {}", args.output);
    Ok(())
}

fn parse_stars_csv(path: &str) -> Result<Vec<StarPoint>, Box<dyn std::error::Error>> {
    let content = fs::read_to_string(path)?;
    let mut stars = Vec::<StarPoint>::new();

    for (line_no, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let parts = trimmed.split(',').map(str::trim).collect::<Vec<&str>>();
        if parts.len() < 3 {
            return Err(format!("invalid star CSV at line {}", line_no + 1).into());
        }

        let x = parts[0].parse::<u32>()?;
        let y = parts[1].parse::<u32>()?;
        let intensity = parts[2].parse::<f32>()?;
        stars.push(StarPoint { x, y, intensity });
    }

    Ok(stars)
}
