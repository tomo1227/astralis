use std::fs;

use clap::{Args, Parser};
use image::{DynamicImage, imageops::FilterType};
use image::ImageReader;
use serde::Serialize;
use star_detection::{detect_stars_dog, draw_star_points, GrayImageF32, StarDetection};

#[derive(Parser, Debug)]
#[command(name = "star-detection")]
#[command(about = "DoGによる天の川の星検出（OpenCVを使用しない実装）")]
struct Cli {
    #[arg(help = "入力画像のパス（単一画像）")]
    input: String,

    #[arg(help = "出力画像のパス")]
    output: String,

    #[arg(long, help = "検出結果をJSONで保存するパス（任意）")]
    output_json: Option<String>,

    #[arg(long, default_value_t = 2, help = "出力画像に描画する点の半径")]
    dot_radius: u32,

    #[arg(long, help = "検出時のみ画像を縮小する最大サイズ（描画は元画像に対して行う）")]
    max_dimension: Option<u32>,

    #[command(flatten)]
    dog: DogParams,
}

// DoGパラメータ
#[derive(Args, Debug)]
struct DogParams {
    #[arg(long, default_value_t = 1.0, help = "小さい方のガウシアンの標準偏差")]
    sigma_small: f32,

    #[arg(long, default_value_t = 2.2, help = "大きい方のガウシアンの標準偏差")]
    sigma_large: f32,

    #[arg(long, default_value_t = 0.03, help = "星として採用するDoG応答の閾値")]
    threshold: f32,

    #[arg(long, default_value_t = 4, help = "検出点同士の最小距離（近い点は1つにまとめる）")]
    min_distance: u32
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // コマンドライン引数を取得
    let cli = Cli::parse();

    // 入力画像を読み込む
    let input_img = ImageReader::open(&cli.input)?.decode()?;

    // DoGによる星検出
    let detections = dog(&input_img, &cli.dog, cli.max_dimension)?;

    // 元画像に検出結果を描画
    let mut out = input_img.to_rgb8();
    draw_star_points(&mut out, &detections, cli.dot_radius);

    out.save(&cli.output)?;

    if let Some(path) = &cli.output_json {
        save_detections_json(path, &detections)?;
        println!("Saved detections json to {}", path);
    }

    println!("Detected {} stars", detections.len());
    println!("Saved output to {}", cli.output);

    Ok(())
}

#[derive(Debug, Serialize)]
struct StarDetectionJson {
    x: u32,
    y: u32,
    response: f32,
}

#[derive(Debug, Serialize)]
struct StarDetectionsFile {
    stars: Vec<StarDetectionJson>,
}

fn save_detections_json(path: &str, detections: &[StarDetection]) -> Result<(), Box<dyn std::error::Error>> {
    let stars = detections
        .iter()
        .map(|s| StarDetectionJson {
            x: s.x,
            y: s.y,
            response: s.response,
        })
        .collect::<Vec<_>>();

    let payload = StarDetectionsFile { stars };
    let json = serde_json::to_string_pretty(&payload)?;
    fs::write(path, json)?;
    Ok(())
}

fn dog(
    image: &DynamicImage,
    params: &DogParams,
    max_dimension: Option<u32>,
) -> Result<Vec<StarDetection>, Box<dyn std::error::Error>> {

    // DoGのパラメータを検証
    if params.sigma_small >= params.sigma_large {
        return Err("sigma_small must be less than sigma_large".into());
    }

    // 必要なら検出用画像だけ縮小
    let detect_image = if let Some(max_dim) = max_dimension {
        if max_dim > 0 && (image.width() > max_dim || image.height() > max_dim) {
            image.resize(max_dim, max_dim, FilterType::Triangle)
        } else {
            image.clone()
        }
    } else {
        image.clone()
    };

    // グレースケール画像へ変換
    let luma = detect_image.to_luma8();

    // 検出アルゴリズム用のf32画像へ変換
    let gray_f32 = GrayImageF32::from_luma8(&luma);

    // DoGによる星検出
    let mut detections = detect_stars_dog(
        &gray_f32,
        params.sigma_small,
        params.sigma_large,
        params.threshold,
        params.min_distance,
    );

    // 元画像座標へ変換
    if detect_image.width() != image.width() || detect_image.height() != image.height() {
        let sx = image.width() as f32 / detect_image.width() as f32;
        let sy = image.height() as f32 / detect_image.height() as f32;

        detections = detections
            .into_iter()
            .map(|s| StarDetection {
                x: ((s.x as f32 * sx).round() as u32)
                    .min(image.width().saturating_sub(1)),
                y: ((s.y as f32 * sy).round() as u32)
                    .min(image.height().saturating_sub(1)),
                response: s.response,
            })
            .collect();
    }

    Ok(detections)
}
