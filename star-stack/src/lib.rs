use std::path::PathBuf;

use image::{image_dimensions, GrayImage, ImageReader, Rgb, RgbImage};
use rayon::prelude::*;
use star_detection::StarDetection;

#[derive(Debug, Clone, Copy)]
pub struct SimilarityTransform {
    pub a: f32,
    pub b: f32,
    pub tx: f32,
    pub ty: f32,
}

impl SimilarityTransform {
    // 恒等変換を返す。
    pub fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            tx: 0.0,
            ty: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FrameMetrics {
    pub score: f32,
    pub star_score: f32,
}

// 参照画像の星を基準に、現在画像への相似変換を反復推定する。
pub fn estimate_similarity_from_reference_stars(
    reference_luma: &GrayImage,
    current_luma: &GrayImage,
    reference_stars: &[StarDetection],
    initial: SimilarityTransform,
    search_radius: u32,
    min_peak: f32,
) -> SimilarityTransform {
    if reference_stars.len() < 3 {
        return initial;
    }

    let ref_luma = reference_luma;
    let cur_luma = current_luma;

    let mut model = initial;
    // 参照星と輝度ピークの対応付けと再推定を数回反復して収束を狙う。
    for _ in 0..3 {
        let pairs = match_reference_stars_to_image(
            ref_luma,
            cur_luma,
            reference_stars,
            model,
            search_radius,
            min_peak,
        );

        if pairs.len() < 3 {
            break;
        }

        if let Some(next) = solve_similarity(&pairs) {
            model = next;
        }
    }

    model
}

// 逆変換サンプリングを用いた単純平均スタックを行う。
pub fn stack_images_average(paths: &[PathBuf], transforms: &[SimilarityTransform]) -> Option<RgbImage> {
    if paths.is_empty() || paths.len() != transforms.len() {
        return None;
    }

    stack_images_average_on_indices(paths, transforms, &all_indices(paths.len()))
}

// 画素ごとにシグマクリップして外れ値を抑えた平均スタックを行う。
pub fn stack_images_sigma_clip(
    paths: &[PathBuf],
    transforms: &[SimilarityTransform],
    sigma_k: f32,
    iterations: u32,
) -> Option<RgbImage> {
    if paths.is_empty() || paths.len() != transforms.len() {
        return None;
    }

    let (width, height) = validate_image_dimensions(paths)?;
    let images = load_rgb_images(paths)?;
    let warp_maps = transforms
        .iter()
        .map(|t| build_warp_map(width, height, *t))
        .collect::<Vec<_>>();
    let image_buffers = images
        .iter()
        .map(|img| img.as_raw().as_slice())
        .collect::<Vec<_>>();
    let stride = (width as usize) * 3;

    let n_pix = (width * height) as usize;
    let mut mean = vec![[0.0_f32; 3]; n_pix];
    let mut std = vec![[0.0_f32; 3]; n_pix];
    let passes = iterations.max(1);

    // 反復ごとにシグマクリップ判定を更新する。画像ロードと座標変換は事前計算済み。
    for pass in 0..passes {
        mean.par_iter_mut()
            .zip(std.par_iter_mut())
            .enumerate()
            .for_each(|(idx, (mean_px, std_px))| {
                let prev_mean = *mean_px;
                let prev_std = *std_px;

                let mut sum = [0.0_f32; 3];
                let mut sum2 = [0.0_f32; 3];
                let mut cnt = [0_u16; 3];

                for frame_idx in 0..image_buffers.len() {
                    let sample = warp_maps[frame_idx][idx];
                    if sample.x0 == INVALID_WARP_X {
                        continue;
                    }

                    let p = sample_bilinear_from_warp(image_buffers[frame_idx], stride, &sample);
                    for c in 0..3 {
                        let keep = if pass == 0 {
                            true
                        } else {
                            let s = prev_std[c];
                            s <= 1e-6 || (p[c] - prev_mean[c]).abs() <= sigma_k * s
                        };

                        if keep {
                            sum[c] += p[c];
                            sum2[c] += p[c] * p[c];
                            cnt[c] += 1;
                        }
                    }
                }

                for c in 0..3 {
                    if cnt[c] == 0 {
                        mean_px[c] = 0.0;
                        std_px[c] = 0.0;
                        continue;
                    }

                    let n = cnt[c] as f32;
                    let m = sum[c] / n;
                    let var = (sum2[c] / n - m * m).max(0.0);
                    mean_px[c] = m;
                    std_px[c] = var.sqrt();
                }
            });
    }

    let mut out_raw = vec![0_u8; (width * height * 3) as usize];
    out_raw
        .par_chunks_mut(3)
        .enumerate()
        .for_each(|(idx, px)| {
            px[0] = mean[idx][0].clamp(0.0, 255.0) as u8;
            px[1] = mean[idx][1].clamp(0.0, 255.0) as u8;
            px[2] = mean[idx][2].clamp(0.0, 255.0) as u8;
        });

    RgbImage::from_raw(width, height, out_raw)
}

#[derive(Clone, Copy)]
struct WarpSample {
    x0: u32,
    y0: u32,
    fx: f32,
    fy: f32,
}

const INVALID_WARP_X: u32 = u32::MAX;

fn build_warp_map(width: u32, height: u32, t: SimilarityTransform) -> Vec<WarpSample> {
    let n_pix = (width * height) as usize;
    let invalid = WarpSample {
        x0: INVALID_WARP_X,
        y0: 0,
        fx: 0.0,
        fy: 0.0,
    };

    if width < 2 || height < 2 {
        return vec![invalid; n_pix];
    }

    let det = t.a * t.a + t.b * t.b;
    if det <= 1e-8 {
        return vec![invalid; n_pix];
    }

    let inv_det = 1.0 / det;
    let dsx_dx = t.a * inv_det;
    let dsy_dx = -t.b * inv_det;
    let dsx_dy = t.b * inv_det;
    let dsy_dy = t.a * inv_det;

    // x=0,y=0 での逆変換座標を起点にし、x/y 方向の増分だけで走査する。
    let mut row_sx = (-t.a * t.tx - t.b * t.ty) * inv_det;
    let mut row_sy = (t.b * t.tx - t.a * t.ty) * inv_det;

    let max_x = (width - 1) as f32;
    let max_y = (height - 1) as f32;
    let mut map = vec![invalid; n_pix];

    for y in 0..height {
        let mut sx = row_sx;
        let mut sy = row_sy;
        let mut idx = (y * width) as usize;
        for _ in 0..width {
            if sx >= 0.0 && sy >= 0.0 && sx < max_x && sy < max_y {
                let x0 = sx.floor() as u32;
                let y0 = sy.floor() as u32;
                map[idx] = WarpSample {
                    x0,
                    y0,
                    fx: sx - x0 as f32,
                    fy: sy - y0 as f32,
                };
            }

            sx += dsx_dx;
            sy += dsy_dx;
            idx += 1;
        }

        row_sx += dsx_dy;
        row_sy += dsy_dy;
    }

    map
}

fn sample_bilinear_from_warp(raw: &[u8], stride: usize, sample: &WarpSample) -> [f32; 3] {
    let x0 = sample.x0 as usize;
    let y0 = sample.y0 as usize;
    let fx = sample.fx;
    let fy = sample.fy;

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    let base = y0 * stride + x0 * 3;
    let right = base + 3;
    let down = base + stride;
    let down_right = down + 3;

    let mut out = [0.0_f32; 3];
    for c in 0..3 {
        let p00 = raw[base + c] as f32;
        let p10 = raw[right + c] as f32;
        let p01 = raw[down + c] as f32;
        let p11 = raw[down_right + c] as f32;
        out[c] = p00 * w00 + p10 * w10 + p01 * w01 + p11 * w11;
    }

    out
}

fn load_rgb_images(paths: &[PathBuf]) -> Option<Vec<RgbImage>> {
    paths.iter().map(open_rgb_image).collect()
}

fn prepare_warp_runtime(
    paths: &[PathBuf],
    transforms: &[SimilarityTransform],
) -> Option<(u32, u32, Vec<RgbImage>, Vec<Vec<WarpSample>>)> {
    if paths.is_empty() || paths.len() != transforms.len() {
        return None;
    }

    let (width, height) = validate_image_dimensions(paths)?;
    let images = load_rgb_images(paths)?;
    let warp_maps = transforms
        .iter()
        .map(|t| build_warp_map(width, height, *t))
        .collect::<Vec<_>>();

    Some((width, height, images, warp_maps))
}

fn all_indices(n: usize) -> Vec<usize> {
    (0..n).collect()
}

pub fn estimate_frame_metrics_from_luma(
    luma_images: &[GrayImage],
    transforms: &[SimilarityTransform],
    reference_stars: &[StarDetection],
) -> Option<Vec<FrameMetrics>> {
    if luma_images.is_empty() || luma_images.len() != transforms.len() {
        return None;
    }

    let (width, height) = {
        let first = luma_images.first()?;
        (first.width(), first.height())
    };
    if luma_images
        .iter()
        .skip(1)
        .any(|img| img.width() != width || img.height() != height)
    {
        return None;
    }

    // 全体輝度スコアと参照星位置の輝度スコアを併用してフレーム品質を表す。
    luma_images
        .par_iter()
        .zip(transforms.par_iter())
        .map(|(luma, t)| {
            let step_x = (luma.width() / 128).max(1);
            let step_y = (luma.height() / 128).max(1);

            let mut sum = 0.0_f32;
            let mut n = 0_u32;
            let mut y = 0;
            while y < luma.height() {
                let mut x = 0;
                while x < luma.width() {
                    sum += luma.get_pixel(x, y)[0] as f32 / 255.0;
                    n += 1;
                    x += step_x;
                }
                y += step_y;
            }

            let score = if n > 0 { sum / n as f32 } else { 0.0 };

            let mut star_sum = 0.0_f32;
            let mut star_n = 0_u32;
            for s in reference_stars.iter().take(3000) {
                let (sx, sy) = inverse_transform_point(*t, s.x as f32, s.y as f32);
                if let Some(v) = sample_luma_bilinear(&luma, sx, sy) {
                    star_sum += v;
                    star_n += 1;
                }
            }
            let star_score = if star_n > 0 {
                star_sum / star_n as f32
            } else {
                0.0
            };

            Some(FrameMetrics { score, star_score })
        })
        .collect()
}

/// スコア両端を除外したフレーム群で平均スタックする。
pub fn stack_images_trimmed_mean(
    paths: &[PathBuf],
    transforms: &[SimilarityTransform],
    metrics: &[FrameMetrics],
    trim_ratio: f32,
) -> Option<RgbImage> {
    let selected = select_trimmed_indices(metrics, trim_ratio)?;
    stack_images_average_on_indices(paths, transforms, &selected)
}

/// スコア中央値付近の帯域を使って中央値近似スタックを行う。
pub fn stack_images_median_approx(
    paths: &[PathBuf],
    transforms: &[SimilarityTransform],
    metrics: &[FrameMetrics],
    middle_ratio: f32,
) -> Option<RgbImage> {
    if paths.is_empty() || paths.len() != transforms.len() || paths.len() != metrics.len() {
        return None;
    }

    // スコア中央値近傍のフレーム帯を選んで平均し、中央値的な頑健性を近似する。
    let mut pairs = metrics
        .iter()
        .enumerate()
        .map(|(i, m)| (m.score, i))
        .collect::<Vec<_>>();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let n = pairs.len();
    let band = ((n as f32 * middle_ratio.clamp(0.1, 1.0)).round() as usize).clamp(1, n);
    let start = (n.saturating_sub(band)) / 2;
    let selected = pairs[start..(start + band)]
        .iter()
        .map(|(_, i)| *i)
        .collect::<Vec<_>>();

    stack_images_average_on_indices(paths, transforms, &selected)
}

/// 画素ごとの最大値を採用する最大値スタックを行う。
pub fn stack_images_max(
    paths: &[PathBuf],
    transforms: &[SimilarityTransform],
) -> Option<RgbImage> {
    if paths.is_empty() || paths.len() != transforms.len() {
        return None;
    }

    let (width, height, images, warp_maps) = prepare_warp_runtime(paths, transforms)?;
    let stride = (width as usize) * 3;
    let image_buffers = images
        .iter()
        .map(|img| img.as_raw().as_slice())
        .collect::<Vec<_>>();

    let mut out_raw = vec![0_u8; (width * height * 3) as usize];
    out_raw
        .par_chunks_mut(3)
        .enumerate()
        .for_each(|(idx, px)| {
            let mut best = [0.0_f32; 3];

            for frame_idx in 0..image_buffers.len() {
                let sample = warp_maps[frame_idx][idx];
                if sample.x0 == INVALID_WARP_X {
                    continue;
                }

                let p = sample_bilinear_from_warp(image_buffers[frame_idx], stride, &sample);
                best[0] = best[0].max(p[0]);
                best[1] = best[1].max(p[1]);
                best[2] = best[2].max(p[2]);
            }

            px[0] = best[0].clamp(0.0, 255.0) as u8;
            px[1] = best[1].clamp(0.0, 255.0) as u8;
            px[2] = best[2].clamp(0.0, 255.0) as u8;
        });

    RgbImage::from_raw(width, height, out_raw)
}

/// トリム平均と最大値を混合してパーセンタイル風の見た目を作る。
pub fn stack_images_percentile_mix(
    paths: &[PathBuf],
    transforms: &[SimilarityTransform],
    metrics: &[FrameMetrics],
    p: f32,
    trim_ratio: f32,
) -> Option<RgbImage> {
    // 中央寄り平均画像と最大値画像を混合し、ハイライト保持を調整する。
    let mean_img = stack_images_trimmed_mean(paths, transforms, metrics, trim_ratio)?;
    let max_img = stack_images_max(paths, transforms)?;
    let alpha = ((p - 0.5) / 0.48).clamp(0.0, 0.35);

    let width = mean_img.width();
    let height = mean_img.height();
    let mut out = RgbImage::new(width, height);

    for y in 0..height {
        for x in 0..width {
            let m = mean_img.get_pixel(x, y);
            let mx = max_img.get_pixel(x, y);
            let r = (m[0] as f32 * (1.0 - alpha) + mx[0] as f32 * alpha).clamp(0.0, 255.0) as u8;
            let g = (m[1] as f32 * (1.0 - alpha) + mx[1] as f32 * alpha).clamp(0.0, 255.0) as u8;
            let b = (m[2] as f32 * (1.0 - alpha) + mx[2] as f32 * alpha).clamp(0.0, 255.0) as u8;
            out.put_pixel(x, y, Rgb([r, g, b]));
        }
    }

    Some(out)
}

/// スコアのシグマクリップでフレーム選別して平均スタックする。
pub fn stack_images_sigma_clip_mean(
    paths: &[PathBuf],
    transforms: &[SimilarityTransform],
    metrics: &[FrameMetrics],
    k: f32,
) -> Option<RgbImage> {
    if paths.is_empty() || paths.len() != transforms.len() || paths.len() != metrics.len() {
        return None;
    }

    let n = metrics.len() as f32;
    let mu = metrics.iter().map(|m| m.score).sum::<f32>() / n;
    let var = metrics
        .iter()
        .map(|m| {
            let d = m.score - mu;
            d * d
        })
        .sum::<f32>()
        / n;
    let sigma = var.sqrt();

    let selected = if sigma <= 1e-6 {
        (0..metrics.len()).collect::<Vec<_>>()
    } else {
        metrics
            .iter()
            .enumerate()
            .filter(|(_, m)| (m.score - mu).abs() <= k * sigma)
            .map(|(i, _)| i)
            .collect::<Vec<_>>()
    };

    if selected.is_empty() {
        return stack_images_average(paths, transforms);
    }

    stack_images_average_on_indices(paths, transforms, &selected)
}

/// フレーム品質に応じた重み付き平均スタックを行う。
pub fn stack_images_weighted_mean(
    paths: &[PathBuf],
    transforms: &[SimilarityTransform],
    metrics: &[FrameMetrics],
    beta: f32,
    gamma: f32,
) -> Option<RgbImage> {
    if paths.is_empty() || paths.len() != transforms.len() || paths.len() != metrics.len() {
        return None;
    }

    let mut s = metrics.iter().map(|m| m.score).collect::<Vec<_>>();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let s_med = s[s.len() / 2].max(1e-6);

    let b_max = metrics
        .iter()
        .map(|m| m.star_score)
        .fold(0.0_f32, |acc, v| acc.max(v))
        .max(1e-6);

    // 明るさ偏差と星スコアから重みを作り、寄与度を画素合成へ反映する。
    let weights = metrics
        .iter()
        .map(|m| {
            let term_s = 1.0 / (1.0 + beta * (m.score - s_med).abs() / s_med);
            let term_b = 1.0 + gamma * (m.star_score / b_max).min(1.0);
            (term_s * term_b).clamp(0.0, 4.0)
        })
        .collect::<Vec<_>>();

    stack_images_weighted(paths, transforms, &weights)
}

/// 空スタックと地上スタックを地上マスクでブレンド合成する。
pub fn composite_sky_and_ground(
    sky_stack: &RgbImage,
    ground_stack: &RgbImage,
    ground_mask: &GrayImage,
    feather_radius: u32,
) -> Option<RgbImage> {
    if sky_stack.width() != ground_stack.width()
        || sky_stack.height() != ground_stack.height()
        || sky_stack.width() != ground_mask.width()
        || sky_stack.height() != ground_mask.height()
    {
        return None;
    }

    // 地上マスクの値をアルファとして、空スタックと地上スタックを合成する。
    let soft = if feather_radius == 0 {
        ground_mask.clone()
    } else {
        feather_mask(ground_mask, feather_radius)
    };

    let mut out = RgbImage::new(sky_stack.width(), sky_stack.height());
    for y in 0..out.height() {
        for x in 0..out.width() {
            let a = soft.get_pixel(x, y)[0] as f32 / 255.0;
            let s = sky_stack.get_pixel(x, y);
            let g = ground_stack.get_pixel(x, y);

            out.put_pixel(
                x,
                y,
                Rgb([
                    ((1.0 - a) * s[0] as f32 + a * g[0] as f32).clamp(0.0, 255.0) as u8,
                    ((1.0 - a) * s[1] as f32 + a * g[1] as f32).clamp(0.0, 255.0) as u8,
                    ((1.0 - a) * s[2] as f32 + a * g[2] as f32).clamp(0.0, 255.0) as u8,
                ]),
            );
        }
    }

    Some(out)
}

/// マスクを近傍平均して境界をなだらかにする。
fn feather_mask(mask: &GrayImage, radius: u32) -> GrayImage {
    let w = mask.width() as usize;
    let h = mask.height() as usize;
    let r = radius as usize;

    let mut integral = vec![0u32; (w + 1) * (h + 1)];

    // 積分画像作成
    for y in 0..h {
        let mut row_sum = 0u32;

        for x in 0..w {
            row_sum += mask.get_pixel(x as u32, y as u32)[0] as u32;

            integral[(y + 1) * (w + 1) + x + 1] =
                integral[y * (w + 1) + x + 1]
                + row_sum;
        }
    }

    let mut out = GrayImage::new(w as u32, h as u32);

    for y in 0..h {
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let y0 = y.saturating_sub(r);
            let x1 = (x + r + 1).min(w);
            let y1 = (y + r + 1).min(h);

            let area = ((x1 - x0) * (y1 - y0)) as u32;

            let sum =
                integral[y1 * (w + 1) + x1]
                - integral[y0 * (w + 1) + x1]
                - integral[y1 * (w + 1) + x0]
                + integral[y0 * (w + 1) + x0];

            out.put_pixel(
                x as u32,
                y as u32,
                image::Luma([(sum / area) as u8]),
            );
        }
    }

    out
}

// トリム率に基づき採用するフレームインデックスを返す。
fn select_trimmed_indices(metrics: &[FrameMetrics], trim_ratio: f32) -> Option<Vec<usize>> {
    if metrics.is_empty() {
        return None;
    }
    // score の両端を trim_ratio 分だけ捨てて中央帯のインデックスを返す。
    let mut pairs = metrics
        .iter()
        .enumerate()
        .map(|(i, m)| (m.score, i))
        .collect::<Vec<_>>();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let n = pairs.len();
    let trim = ((n as f32) * trim_ratio.clamp(0.0, 0.45)).floor() as usize;
    let start = trim.min(n - 1);
    let end = n.saturating_sub(trim).max(start + 1);

    Some(pairs[start..end].iter().map(|(_, i)| *i).collect())
}

// 指定インデックスのフレームだけを使って平均スタックする。
fn stack_images_average_on_indices(
    paths: &[PathBuf],
    transforms: &[SimilarityTransform],
    indices: &[usize],
) -> Option<RgbImage> {
    if paths.is_empty() || paths.len() != transforms.len() || indices.is_empty() {
        return None;
    }

    for &i in indices {
        if i >= paths.len() {
            return None;
        }
    }

    let (width, height, images, warp_maps) = prepare_warp_runtime(paths, transforms)?;
    let stride = (width as usize) * 3;
    let image_buffers = images
        .iter()
        .map(|img| img.as_raw().as_slice())
        .collect::<Vec<_>>();

    let mut out_raw = vec![0_u8; (width * height * 3) as usize];
    out_raw
        .par_chunks_mut(3)
        .enumerate()
        .for_each(|(idx, px)| {
            let mut sum = [0.0_f32; 3];
            let mut cnt = 0_u16;

            for &frame_idx in indices {
                let sample = warp_maps[frame_idx][idx];
                if sample.x0 == INVALID_WARP_X {
                    continue;
                }

                let p = sample_bilinear_from_warp(image_buffers[frame_idx], stride, &sample);
                sum[0] += p[0];
                sum[1] += p[1];
                sum[2] += p[2];
                cnt += 1;
            }

            if cnt == 0 {
                px[0] = 0;
                px[1] = 0;
                px[2] = 0;
                return;
            }

            let c = cnt as f32;
            px[0] = (sum[0] / c).clamp(0.0, 255.0) as u8;
            px[1] = (sum[1] / c).clamp(0.0, 255.0) as u8;
            px[2] = (sum[2] / c).clamp(0.0, 255.0) as u8;
        });

    RgbImage::from_raw(width, height, out_raw)
}

// 画素ごとに重み付き平均でスタックする内部実装。
fn stack_images_weighted(
    paths: &[PathBuf],
    transforms: &[SimilarityTransform],
    weights: &[f32],
) -> Option<RgbImage> {
    if paths.is_empty() || paths.len() != transforms.len() || paths.len() != weights.len() {
        return None;
    }

    let (width, height, images, warp_maps) = prepare_warp_runtime(paths, transforms)?;
    let stride = (width as usize) * 3;
    let image_buffers = images
        .iter()
        .map(|img| img.as_raw().as_slice())
        .collect::<Vec<_>>();

    let mut out_raw = vec![0_u8; (width * height * 3) as usize];
    out_raw
        .par_chunks_mut(3)
        .enumerate()
        .for_each(|(idx, px)| {
            let mut sum = [0.0_f32; 3];
            let mut wsum = 0.0_f32;

            for frame_idx in 0..image_buffers.len() {
                let w = weights[frame_idx];
                if w <= 0.0 {
                    continue;
                }

                let sample = warp_maps[frame_idx][idx];
                if sample.x0 == INVALID_WARP_X {
                    continue;
                }

                let p = sample_bilinear_from_warp(image_buffers[frame_idx], stride, &sample);
                sum[0] += p[0] * w;
                sum[1] += p[1] * w;
                sum[2] += p[2] * w;
                wsum += w;
            }

            if wsum <= 1e-8 {
                px[0] = 0;
                px[1] = 0;
                px[2] = 0;
                return;
            }

            px[0] = (sum[0] / wsum).clamp(0.0, 255.0) as u8;
            px[1] = (sum[1] / wsum).clamp(0.0, 255.0) as u8;
            px[2] = (sum[2] / wsum).clamp(0.0, 255.0) as u8;
        });

    RgbImage::from_raw(width, height, out_raw)
}

// グレースケール画像を双線形補間でサンプリングする。
fn sample_luma_bilinear(img: &image::GrayImage, x: f32, y: f32) -> Option<f32> {
    let w = img.width();
    let h = img.height();

    if x < 0.0 || y < 0.0 || x >= (w - 1) as f32 || y >= (h - 1) as f32 {
        return None;
    }

    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let x1 = x0 + 1;
    let y1 = y0 + 1;

    let fx = x - x0 as f32;
    let fy = y - y0 as f32;

    let p00 = img.get_pixel(x0, y0)[0] as f32 / 255.0;
    let p10 = img.get_pixel(x1, y0)[0] as f32 / 255.0;
    let p01 = img.get_pixel(x0, y1)[0] as f32 / 255.0;
    let p11 = img.get_pixel(x1, y1)[0] as f32 / 255.0;

    let v0 = p00 * (1.0 - fx) + p10 * fx;
    let v1 = p01 * (1.0 - fx) + p11 * fx;
    Some(v0 * (1.0 - fy) + v1 * fy)
}

// 画像群のサイズ整合を検証し、基準サイズを返す。
fn validate_image_dimensions(paths: &[PathBuf]) -> Option<(u32, u32)> {
    let first = paths.first()?;
    let (width, height) = image_dimensions(first).ok()?;

    for path in paths.iter().skip(1) {
        let (w, h) = image_dimensions(path).ok()?;
        if w != width || h != height {
            return None;
        }
    }

    Some((width, height))
}

/// 画像を RGB8 で読み込む。
fn open_rgb_image(path: &PathBuf) -> Option<RgbImage> {
    let img = ImageReader::open(path).ok()?.decode().ok()?;
    Some(img.to_rgb8())
}

/// 画像をグレースケールで読み込む。
fn open_luma_image(path: &PathBuf) -> Option<GrayImage> {
    let img = ImageReader::open(path).ok()?.decode().ok()?;
    Some(img.to_luma8())
}

/// 参照星と現在画像の局所ピークを対応付けてペアを返す。
fn match_reference_stars_to_image(
    reference_luma: &image::GrayImage,
    current_luma: &image::GrayImage,
    reference_stars: &[StarDetection],
    model: SimilarityTransform,
    search_radius: u32,
    min_peak: f32,
) -> Vec<(f32, f32, f32, f32)> {
    let mut pairs = Vec::new();
    let w = current_luma.width() as i32;
    let h = current_luma.height() as i32;
    let r = search_radius as i32;
    let min_contrast = (min_peak * 0.18).max(0.02);

    // 参照星の予測位置周辺を探索し、局所コントラスト最大のピークを対応点にする。
    for star in reference_stars.iter().take(2500) {
        let tx = star.x as f32;
        let ty = star.y as f32;

        let (px, py) = inverse_transform_point(model, tx, ty);
        let cx = px.round() as i32;
        let cy = py.round() as i32;

        if cx < 1 || cy < 1 || cx >= w - 1 || cy >= h - 1 {
            continue;
        }

        let mut best = None;
        let mut best_contrast = -1.0_f32;

        let y0 = (cy - r).max(1);
        let y1 = (cy + r).min(h - 2);
        let x0 = (cx - r).max(1);
        let x1 = (cx + r).min(w - 2);

        for yy in y0..=y1 {
            for xx in x0..=x1 {
                let c = current_luma.get_pixel(xx as u32, yy as u32)[0] as f32 / 255.0;
                if c < min_peak {
                    continue;
                }

                let mut ring_sum = 0.0_f32;
                let mut ring_n = 0.0_f32;
                for ny in (yy - 1)..=(yy + 1) {
                    for nx in (xx - 1)..=(xx + 1) {
                        if nx == xx && ny == yy {
                            continue;
                        }
                        ring_sum += current_luma.get_pixel(nx as u32, ny as u32)[0] as f32 / 255.0;
                        ring_n += 1.0;
                    }
                }

                let contrast = c - ring_sum / ring_n;
                if contrast > best_contrast {
                    best_contrast = contrast;
                    best = Some((xx, yy, c));
                }
            }
        }

        if best_contrast < min_contrast {
            continue;
        }

        if let Some((bx, by, _peak)) = best {
            let (sx, sy) = refine_peak_subpixel(current_luma, bx, by);
            let ref_v = reference_luma.get_pixel(star.x, star.y)[0] as f32 / 255.0;
            if ref_v >= min_peak * 0.5 {
                pairs.push((sx, sy, tx, ty));
            }
        }
    }

    pairs
}

// 3x3 近傍の重心でピーク位置をサブピクセル補正する。
fn refine_peak_subpixel(luma: &image::GrayImage, x: i32, y: i32) -> (f32, f32) {
    let mut min_v = 1.0_f32;
    for ny in (y - 1)..=(y + 1) {
        for nx in (x - 1)..=(x + 1) {
            let v = luma.get_pixel(nx as u32, ny as u32)[0] as f32 / 255.0;
            min_v = min_v.min(v);
        }
    }

    let mut wsum = 0.0_f32;
    let mut xs = 0.0_f32;
    let mut ys = 0.0_f32;
    for ny in (y - 1)..=(y + 1) {
        for nx in (x - 1)..=(x + 1) {
            let v = luma.get_pixel(nx as u32, ny as u32)[0] as f32 / 255.0;
            let w = (v - min_v).max(0.0);
            wsum += w;
            xs += w * nx as f32;
            ys += w * ny as f32;
        }
    }

    if wsum <= 1e-8 {
        (x as f32, y as f32)
    } else {
        (xs / wsum, ys / wsum)
    }
}

/// 相似変換の逆写像で出力座標を入力座標へ変換する。
fn inverse_transform_point(t: SimilarityTransform, tx: f32, ty: f32) -> (f32, f32) {
    // 相似変換の逆写像で、出力座標から入力座標へ戻す。
    let det = t.a * t.a + t.b * t.b;
    if det <= 1e-8 {
        return (tx, ty);
    }

    let vx = tx - t.tx;
    let vy = ty - t.ty;
    let sx = (t.a * vx + t.b * vy) / det;
    let sy = (-t.b * vx + t.a * vy) / det;
    (sx, sy)
}
