use std::fs;
use std::path::{Path, PathBuf};

use clap::{Parser, ValueEnum};
use image::{image_dimensions, GrayImage, ImageReader};
use serde::Deserialize;
use star_stack::{
    composite_sky_and_ground, estimate_frame_metrics_from_luma,
    estimate_similarity_from_reference_stars, stack_images_average, stack_images_max,
    stack_images_median_approx, stack_images_percentile_mix, stack_images_sigma_clip,
    stack_images_sigma_clip_mean, stack_images_trimmed_mean, stack_images_weighted_mean,
    SimilarityTransform,
};
use star_detection::StarDetection;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum StackMode {
    Average,
    SigmaClip,
    Mean,
    Median,
    Max,
    Percentile,
    SigmaClipMean,
    WeightedMean,
}

fn stack_mode_uses_metrics(mode: StackMode) -> bool {
    matches!(
        mode,
        StackMode::Mean
            | StackMode::Median
            | StackMode::Percentile
            | StackMode::SigmaClipMean
            | StackMode::WeightedMean
    )
}

#[derive(Parser, Debug)]
#[command(name = "star-stack")]
#[command(about = "Star-based image stacking using star-detection results")]
struct Args {
    #[arg(help = "Input directory containing images")]
    input_dir: String,

    #[arg(help = "Output composited image path")]
    output: String,

    #[arg(long, default_value_t = 10)]
    max_images: usize,

    #[arg(long, default_value_t = 14)]
    search_radius: u32,

    #[arg(long, default_value_t = 0.15)]
    match_min_peak: f32,

    #[arg(long, default_value_t = 2.5)]
    sigma_clip_k: f32,

    #[arg(long, default_value_t = 2)]
    sigma_clip_iters: u32,

    #[arg(long, default_value_t = 0.1)]
    trim_ratio: f32,

    #[arg(long, default_value_t = 0.5)]
    middle_ratio: f32,

    #[arg(long, default_value_t = 0.9)]
    percentile_p: f32,

    #[arg(long, default_value_t = 2.5)]
    sigma_score_k: f32,

    #[arg(long, default_value_t = 2.0)]
    weight_beta: f32,

    #[arg(long, default_value_t = 0.5)]
    weight_gamma: f32,

    #[arg(long, value_enum, default_value_t = StackMode::SigmaClip)]
    stack_mode: StackMode,

    #[arg(long, value_enum, default_value_t = StackMode::Mean)]
    ground_stack_mode: StackMode,

    #[arg(long, help = "Reference image path (must be included in input images)")]
    reference_image: String,

    #[arg(long, help = "JSON path for reference stars")]
    reference_stars: String,

    #[arg(long, default_value_t = 5)]
    ground_feather: u32,

    #[arg(long, help = "Path to an externally prepared ground mask")]
    ground_mask: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    // 重い処理に入る前に、入力セットの条件を確認する。
    let paths = collect_images(&args.input_dir, args.max_images)?;
    if paths.len() < 2 {
        return Err("Need at least 2 images for stacking".into());
    }

    let reference_index = find_reference_index(&paths, &args.reference_image)?;

    let (w, h) = image_dimensions(&paths[reference_index])?;
    for p in &paths {
        let (pw, ph) = image_dimensions(p)?;
        if pw != w || ph != h {
            return Err("All input images must have the same dimensions".into());
        }
    }

    let (reference_width, reference_height) = (w, h);

    let reference_stars = load_reference_stars_json(
        &args.reference_stars,
        reference_width,
        reference_height,
    )?;
    println!(
        "[{}] {} reference stars",
        reference_index,
        reference_stars.len()
    );

    let luma_images = load_luma_images(&paths)?;

    // 選択した基準フレームに対する空側の位置合わせ変換を推定する。
    let mut transforms = vec![SimilarityTransform::identity(); paths.len()];

    let reference_image = &luma_images[reference_index];
    let mut prior = SimilarityTransform::identity();
    for i in (reference_index + 1)..paths.len() {
        let img = &luma_images[i];
        let t = estimate_similarity_from_reference_stars(
            reference_image,
            img,
            &reference_stars,
            prior,
            args.search_radius,
            args.match_min_peak,
        );
        println!(
            "[{}] transform a={:.6} b={:.6} tx={:.3} ty={:.3}",
            i, t.a, t.b, t.tx, t.ty
        );
        transforms[i] = t;
        prior = t;
    }

    prior = SimilarityTransform::identity();
    for i in (0..reference_index).rev() {
        let img = &luma_images[i];
        let t = estimate_similarity_from_reference_stars(
            reference_image,
            img,
            &reference_stars,
            prior,
            args.search_radius,
            args.match_min_peak,
        );
        println!(
            "[{}] transform a={:.6} b={:.6} tx={:.3} ty={:.3}",
            i, t.a, t.b, t.tx, t.ty
        );
        transforms[i] = t;
        prior = t;
    }

    let metrics = if stack_mode_uses_metrics(args.stack_mode) {
        Some(
            estimate_frame_metrics_from_luma(&luma_images, &transforms, &reference_stars)
                .ok_or("Failed to compute frame metrics")?,
        )
    } else {
        None
    };

    // 地上スタックは恒等変換を使い、地上物の安定性を保つ。
    let ground_transforms = vec![SimilarityTransform::identity(); paths.len()];
    let ground_metrics = if stack_mode_uses_metrics(args.ground_stack_mode) {
        Some(
            estimate_frame_metrics_from_luma(&luma_images, &ground_transforms, &reference_stars)
                .ok_or("Failed to compute ground frame metrics")?,
        )
    } else {
        None
    };

    // 外部で用意した空/地上マスクを読み込む。
    let ground_mask = ImageReader::open(&args.ground_mask)?.decode()?.into_luma8();
    if ground_mask.width() != reference_width || ground_mask.height() != reference_height {
        return Err(format!(
            "Ground mask dimensions must match reference image: mask={}x{}, reference={}x{}",
            ground_mask.width(),
            ground_mask.height(),
            reference_width,
            reference_height
        )
        .into());
    }
    println!("Loaded ground mask from {}", args.ground_mask);

    // 空は星合わせ後にスタックする。
    let sky_stack = match args.stack_mode {
        StackMode::Average => stack_images_average(&paths, &transforms),
        StackMode::SigmaClip => {
            stack_images_sigma_clip(&paths, &transforms, args.sigma_clip_k, args.sigma_clip_iters)
        }
        StackMode::Mean => stack_images_trimmed_mean(
            &paths,
            &transforms,
            metrics
                .as_ref()
                .expect("internal error: sky metrics missing for selected stack_mode"),
            args.trim_ratio,
        ),
        StackMode::Median => {
            stack_images_median_approx(
                &paths,
                &transforms,
                metrics
                    .as_ref()
                    .expect("internal error: sky metrics missing for selected stack_mode"),
                args.middle_ratio,
            )
        }
        StackMode::Max => stack_images_max(&paths, &transforms),
        StackMode::Percentile => {
            stack_images_percentile_mix(
                &paths,
                &transforms,
                metrics
                    .as_ref()
                    .expect("internal error: sky metrics missing for selected stack_mode"),
                args.percentile_p,
                args.trim_ratio,
            )
        }
        StackMode::SigmaClipMean => {
            stack_images_sigma_clip_mean(
                &paths,
                &transforms,
                metrics
                    .as_ref()
                    .expect("internal error: sky metrics missing for selected stack_mode"),
                args.sigma_score_k,
            )
        }
        StackMode::WeightedMean => stack_images_weighted_mean(
            &paths,
            &transforms,
            metrics
                .as_ref()
                .expect("internal error: sky metrics missing for selected stack_mode"),
            args.weight_beta,
            args.weight_gamma,
        ),
    }
    .ok_or("Sky stacking failed due to inconsistent inputs/mode parameters")?;

    // 地上は星合わせなしでスタックする。
    let ground_stack = match args.ground_stack_mode {
        StackMode::Average => stack_images_average(&paths, &ground_transforms),
        StackMode::SigmaClip => {
            stack_images_sigma_clip(&paths, &ground_transforms, args.sigma_clip_k, args.sigma_clip_iters)
        }
        StackMode::Mean => stack_images_trimmed_mean(
            &paths,
            &ground_transforms,
            ground_metrics
                .as_ref()
                .expect("internal error: ground metrics missing for selected ground_stack_mode"),
            args.trim_ratio,
        ),
        StackMode::Median => {
            stack_images_median_approx(
                &paths,
                &ground_transforms,
                ground_metrics
                    .as_ref()
                    .expect("internal error: ground metrics missing for selected ground_stack_mode"),
                args.middle_ratio,
            )
        }
        StackMode::Max => stack_images_max(&paths, &ground_transforms),
        StackMode::Percentile => {
            stack_images_percentile_mix(
                &paths,
                &ground_transforms,
                ground_metrics
                    .as_ref()
                    .expect("internal error: ground metrics missing for selected ground_stack_mode"),
                args.percentile_p,
                args.trim_ratio,
            )
        }
        StackMode::SigmaClipMean => {
            stack_images_sigma_clip_mean(
                &paths,
                &ground_transforms,
                ground_metrics
                    .as_ref()
                    .expect("internal error: ground metrics missing for selected ground_stack_mode"),
                args.sigma_score_k,
            )
        }
        StackMode::WeightedMean => stack_images_weighted_mean(
            &paths,
            &ground_transforms,
            ground_metrics
                .as_ref()
                .expect("internal error: ground metrics missing for selected ground_stack_mode"),
            args.weight_beta,
            args.weight_gamma,
        ),
    }
    .ok_or("Ground stacking failed due to inconsistent inputs/mode parameters")?;

    // マスク境界をフェザーしつつ空と地上の結果を合成する。
    let stacked = composite_sky_and_ground(&sky_stack, &ground_stack, &ground_mask, args.ground_feather)
        .ok_or("Failed compositing sky and ground")?;
    if let Some(parent) = Path::new(&args.output).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    stacked.save(&args.output)?;
    println!("Saved composite image to {}", args.output);

    Ok(())
}

fn collect_images(dir: &str, max_images: usize) -> Result<Vec<PathBuf>, Box<dyn std::error::Error>> {
    // 一般的な写真形式のみを対象にし、順序を安定化するためにソートする。
    let mut files = fs::read_dir(dir)?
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
    if max_images > 0 && files.len() > max_images {
        files.truncate(max_images);
    }

    Ok(files)
}

fn load_luma_images(paths: &[PathBuf]) -> Result<Vec<GrayImage>, Box<dyn std::error::Error>> {
    paths
        .iter()
        .map(|p| {
            Ok(ImageReader::open(p)?
                .decode()?
                .into_luma8())
        })
        .collect()
}

#[derive(Debug, Deserialize)]
struct StarDetectionJson {
    x: u32,
    y: u32,
    response: Option<f32>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ReferenceStarsFile {
    Array(Vec<StarDetectionJson>),
    Wrapped { stars: Vec<StarDetectionJson> },
}

fn find_reference_index(
    paths: &[PathBuf],
    reference_image_path: &str,
) -> Result<usize, Box<dyn std::error::Error>> {
    let target = fs::canonicalize(reference_image_path)?;

    for (idx, p) in paths.iter().enumerate() {
        if let Ok(canonical) = fs::canonicalize(p) {
            if canonical == target {
                return Ok(idx);
            }
        }
    }

    Err(format!(
        "reference_image not found in selected input set: {}",
        reference_image_path
    )
    .into())
}

fn load_reference_stars_json(
    path: &str,
    width: u32,
    height: u32,
) -> Result<Vec<StarDetection>, Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(path)?;
    let parsed: ReferenceStarsFile = serde_json::from_str(&raw)?;

    let stars = match parsed {
        ReferenceStarsFile::Array(v) => v,
        ReferenceStarsFile::Wrapped { stars } => stars,
    };

    let out = stars
        .into_iter()
        .map(|s| StarDetection {
            x: s.x.min(width.saturating_sub(1)),
            y: s.y.min(height.saturating_sub(1)),
            response: s.response.unwrap_or(1.0),
        })
        .collect::<Vec<_>>();

    Ok(out)
}
