use image::{DynamicImage, GrayImage, Rgb, RgbImage};
use star_detection::{detect_stars_dog, GrayImageF32, StarDetection};

#[derive(Debug, Clone, Copy)]
pub struct SimilarityTransform {
    pub a: f32,
    pub b: f32,
    pub tx: f32,
    pub ty: f32,
}

impl SimilarityTransform {
    /// 恒等変換を返す。
    pub fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            tx: 0.0,
            ty: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StackConfig {
    pub max_dimension: Option<u32>,
    pub sigma_small: f32,
    pub sigma_large: f32,
    pub threshold: f32,
    pub min_distance: u32,
    pub max_match_distance: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct FrameMetrics {
    pub score: f32,
    pub star_score: f32,
}

impl Default for StackConfig {
    /// 標準的な星検出・マッチング設定で初期化する。
    fn default() -> Self {
        Self {
            max_dimension: Some(1536),
            sigma_small: 1.0,
            sigma_large: 2.2,
            threshold: 0.03,
            min_distance: 4,
            max_match_distance: 24.0,
        }
    }
}

/// スタック用に星を検出し、必要なら元解像度へ座標を再スケーリングする。
pub fn detect_stars_for_stack(image: &DynamicImage, cfg: &StackConfig) -> Vec<StarDetection> {
    // 検出コストを抑えるため、必要に応じて縮小画像で星検出する。
    let img = resized_for_detection(image, cfg.max_dimension);
    let luma = img.to_luma8();
    let gray_f32 = GrayImageF32::from_luma8(&luma);

    let mut stars = detect_stars_dog(
        &gray_f32,
        cfg.sigma_small,
        cfg.sigma_large,
        cfg.threshold,
        cfg.min_distance,
    );

    if img.width() != image.width() || img.height() != image.height() {
        // 縮小画像で得た座標を元解像度へ戻す。
        let sx = image.width() as f32 / img.width() as f32;
        let sy = image.height() as f32 / img.height() as f32;
        for s in &mut stars {
            s.x = ((s.x as f32 * sx).round() as u32).min(image.width().saturating_sub(1));
            s.y = ((s.y as f32 * sy).round() as u32).min(image.height().saturating_sub(1));
        }
    }

    stars
}

/// 参照画像の星を基準に、現在画像への相似変換を反復推定する。
pub fn estimate_similarity_from_reference_stars(
    reference_image: &DynamicImage,
    current_image: &DynamicImage,
    reference_stars: &[StarDetection],
    initial: SimilarityTransform,
    search_radius: u32,
    min_peak: f32,
) -> SimilarityTransform {
    if reference_stars.len() < 3 {
        return initial;
    }

    let ref_luma = reference_image.to_luma8();
    let cur_luma = current_image.to_luma8();

    let mut model = initial;
    // 参照星と輝度ピークの対応付けと再推定を数回反復して収束を狙う。
    for _ in 0..3 {
        let pairs = match_reference_stars_to_image(
            &ref_luma,
            &cur_luma,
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

/// 星の対応から平行移動のみを推定する。
pub fn estimate_translation_by_star_matching(
    reference: &[StarDetection],
    current: &[StarDetection],
    max_match_distance: f32,
) -> SimilarityTransform {
    let (tx, ty) = estimate_translation_median(reference, current, max_match_distance);
    SimilarityTransform {
        tx,
        ty,
        ..SimilarityTransform::identity()
    }
}

/// 星の対応から回転・拡大縮小・平行移動を含む相似変換を推定する。
pub fn estimate_similarity_by_star_matching(
    reference: &[StarDetection],
    current: &[StarDetection],
    max_match_distance: f32,
) -> SimilarityTransform {
    if reference.len() < 3 || current.len() < 3 {
        return estimate_translation_by_star_matching(reference, current, max_match_distance);
    }

    // まず平行移動を粗く推定して対応点探索の初期値に使う。
    let (coarse_tx, coarse_ty) = estimate_translation_median(reference, current, max_match_distance * 1.5);
    let mut pairs = build_pairs(reference, current, coarse_tx, coarse_ty, max_match_distance * 1.5);

    if pairs.len() < 3 {
        return SimilarityTransform {
            tx: coarse_tx,
            ty: coarse_ty,
            ..SimilarityTransform::identity()
        };
    }

    let mut model = solve_similarity(&pairs).unwrap_or(SimilarityTransform {
        tx: coarse_tx,
        ty: coarse_ty,
        ..SimilarityTransform::identity()
    });

    // 外れ対応を間引きながらモデルを再推定する。
    for _ in 0..2 {
        let thr2 = max_match_distance * max_match_distance;
        pairs.retain(|(sx, sy, tx, ty)| {
            let px = model.a * *sx - model.b * *sy + model.tx;
            let py = model.b * *sx + model.a * *sy + model.ty;
            let dx = px - *tx;
            let dy = py - *ty;
            dx * dx + dy * dy <= thr2
        });

        if pairs.len() < 3 {
            break;
        }

        if let Some(next_model) = solve_similarity(&pairs) {
            model = next_model;
        }
    }

    model
}

/// 最近傍対応のオフセット中央値で平行移動を頑健に推定する。
fn estimate_translation_median(
    reference: &[StarDetection],
    current: &[StarDetection],
    max_match_distance: f32,
) -> (f32, f32) {
    if reference.is_empty() || current.is_empty() {
        return (0.0, 0.0);
    }

    let max_d2 = max_match_distance * max_match_distance;
    let mut offsets = Vec::<(f32, f32)>::new();

    for r in reference.iter().take(2500) {
        let mut best_d2 = f32::INFINITY;
        let mut best = None;

        for c in current.iter().take(2500) {
            let dx = r.x as f32 - c.x as f32;
            let dy = r.y as f32 - c.y as f32;
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best = Some((dx, dy));
            }
        }

        if best_d2 <= max_d2 {
            if let Some(v) = best {
                offsets.push(v);
            }
        }
    }

    if offsets.is_empty() {
        return (0.0, 0.0);
    }

    // 最近傍対応のオフセット集合から中央値を取り、外れ値耐性を高める。
    offsets.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let tx = offsets[offsets.len() / 2].0;

    offsets.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let ty = offsets[offsets.len() / 2].1;

    (tx, ty)
}

/// 粗い平行移動を使って星対応ペアを構築する。
fn build_pairs(
    reference: &[StarDetection],
    current: &[StarDetection],
    coarse_tx: f32,
    coarse_ty: f32,
    max_dist: f32,
) -> Vec<(f32, f32, f32, f32)> {
    let max_d2 = max_dist * max_dist;
    let mut pairs = Vec::new();

    for r in reference.iter().take(2500) {
        let rx = r.x as f32;
        let ry = r.y as f32;
        let mut best = None;
        let mut best_d2 = f32::INFINITY;

        for c in current.iter().take(2500) {
            let cx = c.x as f32 + coarse_tx;
            let cy = c.y as f32 + coarse_ty;
            let dx = rx - cx;
            let dy = ry - cy;
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best = Some((c.x as f32, c.y as f32));
            }
        }

        if best_d2 <= max_d2 {
            if let Some((sx, sy)) = best {
                pairs.push((sx, sy, rx, ry));
            }
        }
    }

    pairs
}

/// 対応点群から最小二乗で相似変換パラメータを解く。
fn solve_similarity(pairs: &[(f32, f32, f32, f32)]) -> Option<SimilarityTransform> {
    if pairs.len() < 3 {
        return None;
    }

    // 重心基準で相似変換（回転・拡大縮小・平行移動）を最小二乗で解く。
    let n = pairs.len() as f32;
    let (mut mx, mut my, mut mu, mut mv) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    for (x, y, u, v) in pairs {
        mx += *x;
        my += *y;
        mu += *u;
        mv += *v;
    }
    mx /= n;
    my /= n;
    mu /= n;
    mv /= n;

    let mut s_xx = 0.0_f32;
    let mut s_xy = 0.0_f32;
    let mut denom = 0.0_f32;

    for (x, y, u, v) in pairs {
        let xc = *x - mx;
        let yc = *y - my;
        let uc = *u - mu;
        let vc = *v - mv;

        s_xx += xc * uc + yc * vc;
        s_xy += xc * vc - yc * uc;
        denom += xc * xc + yc * yc;
    }

    if denom <= 1e-6 {
        return None;
    }

    let a = s_xx / denom;
    let b = s_xy / denom;
    let tx = mu - (a * mx - b * my);
    let ty = mv - (b * mx + a * my);

    Some(SimilarityTransform { a, b, tx, ty })
}

/// 逆変換サンプリングを用いた単純平均スタックを行う。
pub fn stack_images_average(images: &[DynamicImage], transforms: &[SimilarityTransform]) -> Option<RgbImage> {
    if images.is_empty() || images.len() != transforms.len() {
        return None;
    }

    let width = images[0].width();
    let height = images[0].height();

    if images.iter().any(|img| img.width() != width || img.height() != height) {
        return None;
    }

    let mut sum = vec![[0.0_f32; 3]; (width * height) as usize];
    let mut cnt = vec![0_u16; (width * height) as usize];

    // 各出力画素に対して逆変換サンプリングし、平均値を合成する。
    for (img, t) in images.iter().zip(transforms.iter()) {
        let rgb = img.to_rgb8();
        let det = t.a * t.a + t.b * t.b;
        if det <= 1e-8 {
            continue;
        }

        for y in 0..height {
            for x in 0..width {
                let vx = x as f32 - t.tx;
                let vy = y as f32 - t.ty;
                let sx = (t.a * vx + t.b * vy) / det;
                let sy = (-t.b * vx + t.a * vy) / det;

                let p = match sample_bilinear(&rgb, sx, sy) {
                    Some(v) => v,
                    None => continue,
                };

                let idx = (y * width + x) as usize;
                sum[idx][0] += p[0];
                sum[idx][1] += p[1];
                sum[idx][2] += p[2];
                cnt[idx] += 1;
            }
        }
    }

    let mut out = RgbImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) as usize;
            if cnt[idx] == 0 {
                out.put_pixel(x, y, Rgb([0, 0, 0]));
                continue;
            }

            let c = cnt[idx] as f32;
            let r = (sum[idx][0] / c).clamp(0.0, 255.0) as u8;
            let g = (sum[idx][1] / c).clamp(0.0, 255.0) as u8;
            let b = (sum[idx][2] / c).clamp(0.0, 255.0) as u8;
            out.put_pixel(x, y, Rgb([r, g, b]));
        }
    }

    Some(out)
}

/// 画素ごとにシグマクリップして外れ値を抑えた平均スタックを行う。
pub fn stack_images_sigma_clip(
    images: &[DynamicImage],
    transforms: &[SimilarityTransform],
    sigma_k: f32,
    iterations: u32,
) -> Option<RgbImage> {
    if images.is_empty() || images.len() != transforms.len() {
        return None;
    }

    let width = images[0].width();
    let height = images[0].height();

    if images.iter().any(|img| img.width() != width || img.height() != height) {
        return None;
    }

    let rgbs = images.iter().map(|img| img.to_rgb8()).collect::<Vec<_>>();
    let mut out = RgbImage::new(width, height);

    let mut rs = Vec::<f32>::with_capacity(images.len());
    let mut gs = Vec::<f32>::with_capacity(images.len());
    let mut bs = Vec::<f32>::with_capacity(images.len());

    // 画素ごとにシグマクリップをかけ、飛行機軌跡や瞬間ノイズを抑える。
    for y in 0..height {
        for x in 0..width {
            rs.clear();
            gs.clear();
            bs.clear();

            for (rgb, t) in rgbs.iter().zip(transforms.iter()) {
                let det = t.a * t.a + t.b * t.b;
                if det <= 1e-8 {
                    continue;
                }

                let vx = x as f32 - t.tx;
                let vy = y as f32 - t.ty;
                let sx = (t.a * vx + t.b * vy) / det;
                let sy = (-t.b * vx + t.a * vy) / det;

                let p = match sample_bilinear(rgb, sx, sy) {
                    Some(v) => v,
                    None => continue,
                };

                rs.push(p[0]);
                gs.push(p[1]);
                bs.push(p[2]);
            }

            if rs.is_empty() {
                out.put_pixel(x, y, Rgb([0, 0, 0]));
                continue;
            }

            let r = sigma_clip_mean_inplace(&mut rs, sigma_k, iterations).unwrap_or(0.0);
            let g = sigma_clip_mean_inplace(&mut gs, sigma_k, iterations).unwrap_or(0.0);
            let b = sigma_clip_mean_inplace(&mut bs, sigma_k, iterations).unwrap_or(0.0);

            out.put_pixel(
                x,
                y,
                Rgb([
                    r.clamp(0.0, 255.0) as u8,
                    g.clamp(0.0, 255.0) as u8,
                    b.clamp(0.0, 255.0) as u8,
                ]),
            );
        }
    }

    Some(out)
}

/// 各フレームの全体輝度と星位置輝度から品質メトリクスを算出する。
pub fn estimate_frame_metrics(
    images: &[DynamicImage],
    transforms: &[SimilarityTransform],
    reference_stars: &[StarDetection],
) -> Option<Vec<FrameMetrics>> {
    if images.is_empty() || images.len() != transforms.len() {
        return None;
    }

    // 全体輝度スコアと参照星位置の輝度スコアを併用してフレーム品質を表す。
    let mut out = Vec::with_capacity(images.len());
    for (img, t) in images.iter().zip(transforms.iter()) {
        let luma = img.to_luma8();
        let step_x = (img.width() / 128).max(1);
        let step_y = (img.height() / 128).max(1);

        let mut sum = 0.0_f32;
        let mut n = 0_u32;
        let mut y = 0;
        while y < img.height() {
            let mut x = 0;
            while x < img.width() {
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

        out.push(FrameMetrics { score, star_score });
    }

    Some(out)
}

/// スコア両端を除外したフレーム群で平均スタックする。
pub fn stack_images_trimmed_mean(
    images: &[DynamicImage],
    transforms: &[SimilarityTransform],
    metrics: &[FrameMetrics],
    trim_ratio: f32,
) -> Option<RgbImage> {
    let selected = select_trimmed_indices(metrics, trim_ratio)?;
    stack_images_average_on_indices(images, transforms, &selected)
}

/// スコア中央値付近の帯域を使って中央値近似スタックを行う。
pub fn stack_images_median_approx(
    images: &[DynamicImage],
    transforms: &[SimilarityTransform],
    metrics: &[FrameMetrics],
    middle_ratio: f32,
) -> Option<RgbImage> {
    if images.is_empty() || images.len() != transforms.len() || images.len() != metrics.len() {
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

    stack_images_average_on_indices(images, transforms, &selected)
}

/// 画素ごとの最大値を採用する最大値スタックを行う。
pub fn stack_images_max(
    images: &[DynamicImage],
    transforms: &[SimilarityTransform],
) -> Option<RgbImage> {
    if images.is_empty() || images.len() != transforms.len() {
        return None;
    }

    let width = images[0].width();
    let height = images[0].height();
    if images.iter().any(|img| img.width() != width || img.height() != height) {
        return None;
    }

    let rgbs = images.iter().map(|img| img.to_rgb8()).collect::<Vec<_>>();
    let mut out = RgbImage::new(width, height);

    for y in 0..height {
        for x in 0..width {
            let mut best = [0.0_f32; 3];

            for (rgb, t) in rgbs.iter().zip(transforms.iter()) {
                let det = t.a * t.a + t.b * t.b;
                if det <= 1e-8 {
                    continue;
                }

                let vx = x as f32 - t.tx;
                let vy = y as f32 - t.ty;
                let sx = (t.a * vx + t.b * vy) / det;
                let sy = (-t.b * vx + t.a * vy) / det;

                let p = match sample_bilinear(rgb, sx, sy) {
                    Some(v) => v,
                    None => continue,
                };

                best[0] = best[0].max(p[0]);
                best[1] = best[1].max(p[1]);
                best[2] = best[2].max(p[2]);
            }

            out.put_pixel(
                x,
                y,
                Rgb([
                    best[0].clamp(0.0, 255.0) as u8,
                    best[1].clamp(0.0, 255.0) as u8,
                    best[2].clamp(0.0, 255.0) as u8,
                ]),
            );
        }
    }

    Some(out)
}

/// トリム平均と最大値を混合してパーセンタイル風の見た目を作る。
pub fn stack_images_percentile_mix(
    images: &[DynamicImage],
    transforms: &[SimilarityTransform],
    metrics: &[FrameMetrics],
    p: f32,
    trim_ratio: f32,
) -> Option<RgbImage> {
    // 中央寄り平均画像と最大値画像を混合し、ハイライト保持を調整する。
    let mean_img = stack_images_trimmed_mean(images, transforms, metrics, trim_ratio)?;
    let max_img = stack_images_max(images, transforms)?;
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
    images: &[DynamicImage],
    transforms: &[SimilarityTransform],
    metrics: &[FrameMetrics],
    k: f32,
) -> Option<RgbImage> {
    if images.is_empty() || images.len() != transforms.len() || images.len() != metrics.len() {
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
        return stack_images_average(images, transforms);
    }

    stack_images_average_on_indices(images, transforms, &selected)
}

/// フレーム品質に応じた重み付き平均スタックを行う。
pub fn stack_images_weighted_mean(
    images: &[DynamicImage],
    transforms: &[SimilarityTransform],
    metrics: &[FrameMetrics],
    beta: f32,
    gamma: f32,
) -> Option<RgbImage> {
    if images.is_empty() || images.len() != transforms.len() || images.len() != metrics.len() {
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

    stack_images_weighted(images, transforms, &weights)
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
    let w = mask.width();
    let h = mask.height();
    let r = radius as i32;

    // 半径内の単純平均でマスク境界をぼかす。
    let mut out = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0_u32;
            let mut n = 0_u32;

            for yy in (y as i32 - r)..=(y as i32 + r) {
                for xx in (x as i32 - r)..=(x as i32 + r) {
                    if xx < 0 || yy < 0 || xx >= w as i32 || yy >= h as i32 {
                        continue;
                    }
                    sum += mask.get_pixel(xx as u32, yy as u32)[0] as u32;
                    n += 1;
                }
            }

            let v = if n == 0 { 0 } else { (sum / n) as u8 };
            out.put_pixel(x, y, image::Luma([v]));
        }
    }
    out
}

/// トリム率に基づき採用するフレームインデックスを返す。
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

/// 指定インデックスのフレームだけを使って平均スタックする。
fn stack_images_average_on_indices(
    images: &[DynamicImage],
    transforms: &[SimilarityTransform],
    indices: &[usize],
) -> Option<RgbImage> {
    if images.is_empty() || images.len() != transforms.len() || indices.is_empty() {
        return None;
    }

    let width = images[0].width();
    let height = images[0].height();
    if images.iter().any(|img| img.width() != width || img.height() != height) {
        return None;
    }

    let rgbs = images.iter().map(|img| img.to_rgb8()).collect::<Vec<_>>();
    let mut sum = vec![[0.0_f32; 3]; (width * height) as usize];
    let mut cnt = vec![0_u16; (width * height) as usize];

    for &i in indices {
        let rgb = &rgbs[i];
        let t = transforms[i];
        let det = t.a * t.a + t.b * t.b;
        if det <= 1e-8 {
            continue;
        }

        for y in 0..height {
            for x in 0..width {
                let vx = x as f32 - t.tx;
                let vy = y as f32 - t.ty;
                let sx = (t.a * vx + t.b * vy) / det;
                let sy = (-t.b * vx + t.a * vy) / det;

                let p = match sample_bilinear(rgb, sx, sy) {
                    Some(v) => v,
                    None => continue,
                };

                let idx = (y * width + x) as usize;
                sum[idx][0] += p[0];
                sum[idx][1] += p[1];
                sum[idx][2] += p[2];
                cnt[idx] += 1;
            }
        }
    }

    let mut out = RgbImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) as usize;
            if cnt[idx] == 0 {
                out.put_pixel(x, y, Rgb([0, 0, 0]));
                continue;
            }

            let c = cnt[idx] as f32;
            out.put_pixel(
                x,
                y,
                Rgb([
                    (sum[idx][0] / c).clamp(0.0, 255.0) as u8,
                    (sum[idx][1] / c).clamp(0.0, 255.0) as u8,
                    (sum[idx][2] / c).clamp(0.0, 255.0) as u8,
                ]),
            );
        }
    }

    Some(out)
}

/// 画素ごとに重み付き平均でスタックする内部実装。
fn stack_images_weighted(
    images: &[DynamicImage],
    transforms: &[SimilarityTransform],
    weights: &[f32],
) -> Option<RgbImage> {
    if images.is_empty() || images.len() != transforms.len() || images.len() != weights.len() {
        return None;
    }

    let width = images[0].width();
    let height = images[0].height();
    if images.iter().any(|img| img.width() != width || img.height() != height) {
        return None;
    }

    let rgbs = images.iter().map(|img| img.to_rgb8()).collect::<Vec<_>>();
    let mut sum = vec![[0.0_f32; 3]; (width * height) as usize];
    let mut wsum = vec![0.0_f32; (width * height) as usize];

    for ((rgb, t), &w) in rgbs.iter().zip(transforms.iter()).zip(weights.iter()) {
        if w <= 0.0 {
            continue;
        }
        let det = t.a * t.a + t.b * t.b;
        if det <= 1e-8 {
            continue;
        }

        for y in 0..height {
            for x in 0..width {
                let vx = x as f32 - t.tx;
                let vy = y as f32 - t.ty;
                let sx = (t.a * vx + t.b * vy) / det;
                let sy = (-t.b * vx + t.a * vy) / det;

                let p = match sample_bilinear(rgb, sx, sy) {
                    Some(v) => v,
                    None => continue,
                };

                let idx = (y * width + x) as usize;
                sum[idx][0] += p[0] * w;
                sum[idx][1] += p[1] * w;
                sum[idx][2] += p[2] * w;
                wsum[idx] += w;
            }
        }
    }

    let mut out = RgbImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) as usize;
            if wsum[idx] <= 1e-8 {
                out.put_pixel(x, y, Rgb([0, 0, 0]));
                continue;
            }
            let w = wsum[idx];
            out.put_pixel(
                x,
                y,
                Rgb([
                    (sum[idx][0] / w).clamp(0.0, 255.0) as u8,
                    (sum[idx][1] / w).clamp(0.0, 255.0) as u8,
                    (sum[idx][2] / w).clamp(0.0, 255.0) as u8,
                ]),
            );
        }
    }

    Some(out)
}

/// グレースケール画像を双線形補間でサンプリングする。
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

/// 配列を破壊的にシグマクリップし、残りの平均を返す。
fn sigma_clip_mean_inplace(values: &mut Vec<f32>, sigma_k: f32, iterations: u32) -> Option<f32> {
    if values.is_empty() {
        return None;
    }

    // 反復的に平均から kσ を超える値を除外し、残りの平均を返す。
    for _ in 0..iterations {
        if values.len() < 2 {
            break;
        }

        let n = values.len() as f32;
        let mean = values.iter().sum::<f32>() / n;
        let var = values
            .iter()
            .map(|v| {
                let d = *v - mean;
                d * d
            })
            .sum::<f32>()
            / n;
        let std = var.sqrt();

        if std <= 1e-6 {
            break;
        }

        let before = values.len();
        let limit = sigma_k * std;
        values.retain(|v| (*v - mean).abs() <= limit);

        if values.is_empty() || values.len() == before {
            break;
        }
    }

    if values.is_empty() {
        None
    } else {
        Some(values.iter().sum::<f32>() / values.len() as f32)
    }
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

/// 3x3 近傍の重心でピーク位置をサブピクセル補正する。
fn refine_peak_subpixel(luma: &image::GrayImage, x: i32, y: i32) -> (f32, f32) {
    // 3x3 近傍の重心でピーク位置をサブピクセル補正する。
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

/// RGB 画像を双線形補間でサンプリングする。
fn sample_bilinear(img: &RgbImage, x: f32, y: f32) -> Option<[f32; 3]> {
    let w = img.width();
    let h = img.height();

    if x < 0.0 || y < 0.0 || x >= (w - 1) as f32 || y >= (h - 1) as f32 {
        return None;
    }

    // RGB の双線形補間サンプリング。
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let x1 = x0 + 1;
    let y1 = y0 + 1;

    let fx = x - x0 as f32;
    let fy = y - y0 as f32;

    let p00 = img.get_pixel(x0, y0);
    let p10 = img.get_pixel(x1, y0);
    let p01 = img.get_pixel(x0, y1);
    let p11 = img.get_pixel(x1, y1);

    let mut out = [0.0_f32; 3];
    for c in 0..3 {
        let v00 = p00[c] as f32;
        let v10 = p10[c] as f32;
        let v01 = p01[c] as f32;
        let v11 = p11[c] as f32;

        let v0 = v00 * (1.0 - fx) + v10 * fx;
        let v1 = v01 * (1.0 - fx) + v11 * fx;
        out[c] = v0 * (1.0 - fy) + v1 * fy;
    }

    Some(out)
}

/// 星検出向けに最大辺を制限した画像を返す。
fn resized_for_detection(image: &DynamicImage, max_dimension: Option<u32>) -> DynamicImage {
    match max_dimension {
        Some(max_dim)
            if max_dim > 0 && (image.width() > max_dim || image.height() > max_dim) =>
        {
            // 縦横比を維持しつつ最大辺を制限する。
            image.resize(max_dim, max_dim, image::imageops::FilterType::Triangle)
        }
        _ => image.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgb};

    #[test]
    fn median_translation_estimation_works() {
        let reference = vec![
            StarDetection { x: 100, y: 100, response: 1.0 },
            StarDetection { x: 200, y: 120, response: 1.0 },
            StarDetection { x: 320, y: 250, response: 1.0 },
        ];
        let current = vec![
            StarDetection { x: 94, y: 97, response: 1.0 },
            StarDetection { x: 194, y: 117, response: 1.0 },
            StarDetection { x: 314, y: 247, response: 1.0 },
        ];

        let t = estimate_translation_by_star_matching(&reference, &current, 20.0);
        assert!((t.a - 1.0).abs() <= 1e-6);
        assert!(t.b.abs() <= 1e-6);
        assert!((t.tx - 6.0).abs() <= 1.0);
        assert!((t.ty - 3.0).abs() <= 1.0);
    }

    #[test]
    fn similarity_estimation_works_for_rotation_scale_and_shift() {
        let reference = vec![
            StarDetection { x: 300, y: 120, response: 1.0 },
            StarDetection { x: 420, y: 260, response: 1.0 },
            StarDetection { x: 180, y: 310, response: 1.0 },
            StarDetection { x: 260, y: 400, response: 1.0 },
        ];

        let angle = 3.0_f32.to_radians();
        let s = 1.01_f32;
        let a = s * angle.cos();
        let b = s * angle.sin();
        let tx = 6.0_f32;
        let ty = -4.0_f32;

        let current = reference
            .iter()
            .map(|r| {
                let rx = r.x as f32 - tx;
                let ry = r.y as f32 - ty;
                let det = a * a + b * b;
                let cx = (a * rx + b * ry) / det;
                let cy = (-b * rx + a * ry) / det;
                StarDetection {
                    x: cx.round() as u32,
                    y: cy.round() as u32,
                    response: 1.0,
                }
            })
            .collect::<Vec<_>>();

        let t = estimate_similarity_by_star_matching(&reference, &current, 30.0);
        assert!((t.tx - tx).abs() < 2.0);
        assert!((t.ty - ty).abs() < 2.0);
        assert!((t.a - a).abs() < 0.05);
        assert!((t.b - b).abs() < 0.05);
    }

    #[test]
    fn stacking_returns_image_same_size() {
        let img1: DynamicImage = DynamicImage::ImageRgb8(ImageBuffer::from_pixel(16, 12, Rgb([10, 20, 30])));
        let img2: DynamicImage = DynamicImage::ImageRgb8(ImageBuffer::from_pixel(16, 12, Rgb([20, 30, 40])));

        let out = stack_images_average(
            &[img1, img2],
            &[SimilarityTransform::identity(), SimilarityTransform::identity()],
        )
        .expect("stack should succeed");

        assert_eq!(out.width(), 16);
        assert_eq!(out.height(), 12);
    }
}
