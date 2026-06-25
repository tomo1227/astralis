use std::collections::VecDeque;

use image::imageops::FilterType;
use image::{DynamicImage, GrayImage, Luma};
use star_detection::{detect_stars_dog, GrayImageF32, StarDetection};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StarPoint {
    pub x: u32,
    pub y: u32,
    pub intensity: f32,
}

#[derive(Debug, Clone)]
pub struct SkyMaskOptions {
    pub analysis_max_dimension: u32,
    pub grid_cell_size: Option<u32>,
    pub sigma_small: f32,
    pub sigma_large: f32,
    pub star_threshold: f32,
    pub min_distance: u32,
}

impl Default for SkyMaskOptions {
    fn default() -> Self {
        Self {
            analysis_max_dimension: 1280,
            grid_cell_size: None,
            sigma_small: 1.0,
            sigma_large: 2.2,
            star_threshold: 0.03,
            min_distance: 4,
        }
    }
}

#[derive(Debug, Clone)]
struct GridFeatures {
    star_density: Vec<f32>,
    edge_density: Vec<f32>,
    brightness: Vec<f32>,
    texture_variance: Vec<f32>,
    blue_score: Vec<f32>,
    gw: usize,
    gh: usize,
}

pub fn detect_sky_mask(image: &DynamicImage, stars: &[StarPoint]) -> GrayImage {
    detect_sky_mask_with_stars_and_options(image, stars, &SkyMaskOptions::default())
}

pub fn detect_sky_mask_with_max_dimension(
    image: &DynamicImage,
    stars: &[StarPoint],
    max_dimension: u32,
) -> GrayImage {
    let mut opts = SkyMaskOptions::default();
    opts.analysis_max_dimension = max_dimension;
    detect_sky_mask_with_stars_and_options(image, stars, &opts)
}

pub fn detect_sky_mask_auto(image: &DynamicImage) -> GrayImage {
    detect_sky_mask_auto_with_options(image, &SkyMaskOptions::default())
}

pub fn detect_sky_mask_auto_with_max_dimension(image: &DynamicImage, max_dimension: u32) -> GrayImage {
    let mut opts = SkyMaskOptions::default();
    opts.analysis_max_dimension = max_dimension;
    detect_sky_mask_auto_with_options(image, &opts)
}

pub fn detect_sky_mask_multi(images: &[DynamicImage]) -> GrayImage {
    detect_sky_mask_multi_with_options(images, &SkyMaskOptions::default())
}

pub fn detect_sky_mask_multi_with_max_dimension(
    images: &[DynamicImage],
    max_dimension: u32,
) -> GrayImage {
    let mut opts = SkyMaskOptions::default();
    opts.analysis_max_dimension = max_dimension;
    detect_sky_mask_multi_with_options(images, &opts)
}

// Legacy compatibility: returns a ground mask (255 = ground, 0 = sky).
pub fn detect_ground_mask(image: &DynamicImage) -> GrayImage {
    let sky = detect_sky_mask_auto(image);
    let mut ground = GrayImage::new(sky.width(), sky.height());
    for (x, y, p) in sky.enumerate_pixels() {
        ground.put_pixel(x, y, Luma([255_u8.saturating_sub(p[0])]));
    }
    ground
}

pub fn detect_ground_mask_multi(images: &[DynamicImage]) -> GrayImage {
    let sky = detect_sky_mask_multi(images);
    let mut ground = GrayImage::new(sky.width(), sky.height());
    for (x, y, p) in sky.enumerate_pixels() {
        ground.put_pixel(x, y, Luma([255_u8.saturating_sub(p[0])]));
    }
    ground
}

pub fn detect_ground_mask_multi_with_max_dimension(
    images: &[DynamicImage],
    max_dimension: u32,
) -> GrayImage {
    let sky = detect_sky_mask_multi_with_max_dimension(images, max_dimension);
    let mut ground = GrayImage::new(sky.width(), sky.height());
    for (x, y, p) in sky.enumerate_pixels() {
        ground.put_pixel(x, y, Luma([255_u8.saturating_sub(p[0])]));
    }
    ground
}

fn detect_sky_mask_auto_with_options(image: &DynamicImage, opts: &SkyMaskOptions) -> GrayImage {
    let analysis = resize_for_analysis(image, opts.analysis_max_dimension);
    let stars = detect_stars_in_image(&analysis, opts);
    let mask_small = detect_sky_mask_with_stars_and_options(&analysis, &stars, opts);
    if mask_small.width() == image.width() && mask_small.height() == image.height() {
        mask_small
    } else {
        DynamicImage::ImageLuma8(mask_small)
            .resize_exact(image.width(), image.height(), FilterType::Nearest)
            .to_luma8()
    }
}

fn detect_sky_mask_multi_with_options(images: &[DynamicImage], opts: &SkyMaskOptions) -> GrayImage {
    if images.is_empty() {
        return GrayImage::new(0, 0);
    }

    if images.len() == 1 {
        return detect_sky_mask_auto_with_options(&images[0], opts);
    }

    let target_w = images[0].width();
    let target_h = images[0].height();
    let analysis_images = images
        .iter()
        .map(|img| resize_for_analysis(img, opts.analysis_max_dimension))
        .collect::<Vec<DynamicImage>>();

    let aw = analysis_images[0].width();
    let ah = analysis_images[0].height();
    if aw == 0 || ah == 0 {
        return GrayImage::new(target_w, target_h);
    }

    let cell = opts.grid_cell_size.unwrap_or_else(|| choose_grid_cell_size(aw, ah));
    let gw = aw.div_ceil(cell) as usize;
    let gh = ah.div_ceil(cell) as usize;
    let n = gw * gh;

    let mut star_acc = vec![0.0_f32; n];
    let mut edge_acc = vec![0.0_f32; n];
    let mut edge_sq_acc = vec![0.0_f32; n];
    let mut bright_acc = vec![0.0_f32; n];
    let mut texture_acc = vec![0.0_f32; n];
    let mut blue_acc = vec![0.0_f32; n];
        let mut star_consensus = vec![0.0_f32; n];

    for img in &analysis_images {
        let stars = detect_stars_in_image(img, opts);
            let mut star_hit = vec![0_u8; n];
            for s in &stars {
                let cx = (s.x / cell) as usize;
                let cy = (s.y / cell) as usize;
                let idx = grid_index(gw, cx.min(gw - 1), cy.min(gh - 1));
                star_hit[idx] = 1;
            }

        let f = compute_grid_features(img, &stars, cell);
        for i in 0..n {
            star_acc[i] += f.star_density[i];
            edge_acc[i] += f.edge_density[i];
            edge_sq_acc[i] += f.edge_density[i] * f.edge_density[i];
            bright_acc[i] += f.brightness[i];
            texture_acc[i] += f.texture_variance[i];
            blue_acc[i] += f.blue_score[i];
                star_consensus[i] += star_hit[i] as f32;
        }
    }

    let k = analysis_images.len() as f32;
    let mut star_density = vec![0.0_f32; n];
    let mut edge_density = vec![0.0_f32; n];
    let mut edge_temporal_std = vec![0.0_f32; n];
    let mut brightness = vec![0.0_f32; n];
    let mut texture_variance = vec![0.0_f32; n];
    let mut blue_score = vec![0.0_f32; n];

    for i in 0..n {
        star_density[i] = star_acc[i] / k;
        edge_density[i] = edge_acc[i] / k;
        let var = edge_sq_acc[i] / k - edge_density[i] * edge_density[i];
        edge_temporal_std[i] = var.max(0.0).sqrt();
        brightness[i] = bright_acc[i] / k;
        texture_variance[i] = texture_acc[i] / k;
        blue_score[i] = blue_acc[i] / k;
            star_consensus[i] /= k;
    }

    let grid_score = score_from_features(
        &star_density,
        &edge_density,
        Some(&edge_temporal_std),
            Some(&star_consensus),
        &brightness,
        &texture_variance,
        &blue_score,
        gw,
        gh,
    );
    let mask_small = refine_mask_from_grid_score(&analysis_images[0], &grid_score, gw, gh, cell);
    if aw == target_w && ah == target_h {
        mask_small
    } else {
        DynamicImage::ImageLuma8(mask_small)
            .resize_exact(target_w, target_h, FilterType::Nearest)
            .to_luma8()
    }
}

fn detect_sky_mask_with_stars_and_options(
    image: &DynamicImage,
    stars: &[StarPoint],
    opts: &SkyMaskOptions,
) -> GrayImage {
    let analysis = resize_for_analysis(image, opts.analysis_max_dimension);
    let aw = analysis.width();
    let ah = analysis.height();
    if aw == 0 || ah == 0 {
        return GrayImage::new(image.width(), image.height());
    }

    let sx = aw as f32 / image.width() as f32;
    let sy = ah as f32 / image.height() as f32;
    let scaled_stars = stars
        .iter()
        .map(|s| StarPoint {
            x: ((s.x as f32 * sx).round() as u32).min(aw.saturating_sub(1)),
            y: ((s.y as f32 * sy).round() as u32).min(ah.saturating_sub(1)),
            intensity: s.intensity,
        })
        .collect::<Vec<StarPoint>>();

    let cell = opts.grid_cell_size.unwrap_or_else(|| choose_grid_cell_size(aw, ah));
    let f = compute_grid_features(&analysis, &scaled_stars, cell);
    let grid_score = score_from_features(
        &f.star_density,
        &f.edge_density,
        None,
            None,
        &f.brightness,
        &f.texture_variance,
        &f.blue_score,
        f.gw,
        f.gh,
    );
    let mask_small = refine_mask_from_grid_score(&analysis, &grid_score, f.gw, f.gh, cell);
    if image.width() == analysis.width() && image.height() == analysis.height() {
        mask_small
    } else {
        DynamicImage::ImageLuma8(mask_small)
            .resize_exact(image.width(), image.height(), FilterType::Nearest)
            .to_luma8()
    }
}

fn detect_stars_in_image(image: &DynamicImage, opts: &SkyMaskOptions) -> Vec<StarPoint> {
    let luma = image.to_luma8();
    let gray_f32 = GrayImageF32::from_luma8(&luma);
    detect_stars_dog(
        &gray_f32,
        opts.sigma_small,
        opts.sigma_large,
        opts.star_threshold,
        opts.min_distance,
    )
    .into_iter()
    .map(|s: StarDetection| StarPoint {
        x: s.x,
        y: s.y,
        intensity: s.response.max(0.0),
    })
    .collect()
}

fn resize_for_analysis(image: &DynamicImage, max_dim: u32) -> DynamicImage {
    if max_dim == 0 {
        return image.clone();
    }
    if image.width() <= max_dim && image.height() <= max_dim {
        image.clone()
    } else {
        image.resize(max_dim, max_dim, FilterType::Triangle)
    }
}

fn choose_grid_cell_size(w: u32, h: u32) -> u32 {
    let longest = w.max(h);
    let target_cells = 48_u32;
    ((longest / target_cells).max(24)).min(56)
}

fn grid_index(gw: usize, x: usize, y: usize) -> usize {
    y * gw + x
}

fn compute_grid_features(image: &DynamicImage, stars: &[StarPoint], cell: u32) -> GridFeatures {
    let rgb = image.to_rgb8();
    let luma = image.to_luma8();
    let w = image.width();
    let h = image.height();
    let gw = w.div_ceil(cell) as usize;
    let gh = h.div_ceil(cell) as usize;
    let n = gw * gh;

    let mut star_density = vec![0.0_f32; n];
    let mut edge_sum = vec![0.0_f32; n];
    let mut edge_count = vec![0.0_f32; n];
    let mut lum_sum = vec![0.0_f32; n];
    let mut lum_sq_sum = vec![0.0_f32; n];
    let mut lum_count = vec![0.0_f32; n];
    let mut blue_sum = vec![0.0_f32; n];

    accumulate_star_density(&mut star_density, stars, w, h, cell);
    accumulate_color_luma(&rgb, &luma, cell as usize, &mut lum_sum, &mut lum_sq_sum, &mut lum_count, &mut blue_sum);
    accumulate_edges(
        luma.as_raw(),
        w as usize,
        h as usize,
        cell as usize,
        &mut edge_sum,
        &mut edge_count,
    );

    let mut edge_density = vec![0.0_f32; n];
    let mut brightness = vec![0.0_f32; n];
    let mut texture_variance = vec![0.0_f32; n];
    let mut blue_score = vec![0.0_f32; n];

    for i in 0..n {
        edge_density[i] = if edge_count[i] > 0.0 { edge_sum[i] / edge_count[i] } else { 0.0 };
        if lum_count[i] > 0.0 {
            let mean = lum_sum[i] / lum_count[i];
            let var = (lum_sq_sum[i] / lum_count[i]) - mean * mean;
            brightness[i] = mean / 255.0;
            texture_variance[i] = (var.max(0.0) / (255.0 * 255.0)).sqrt();
            blue_score[i] = blue_sum[i] / lum_count[i];
        }
    }

    gaussian_blur_grid_in_place(&mut star_density, gw, gh, 1.0);
    gaussian_blur_grid_in_place(&mut edge_density, gw, gh, 1.0);
    gaussian_blur_grid_in_place(&mut texture_variance, gw, gh, 0.7);
    gaussian_blur_grid_in_place(&mut blue_score, gw, gh, 0.7);

    GridFeatures {
        star_density,
        edge_density,
        brightness,
        texture_variance,
        blue_score,
        gw,
        gh,
    }
}

fn score_from_features(
    star_density: &[f32],
    edge_density: &[f32],
    edge_temporal_std: Option<&[f32]>,
    star_consensus: Option<&[f32]>,
    brightness: &[f32],
    texture_variance: &[f32],
    blue_score: &[f32],
    gw: usize,
    gh: usize,
) -> Vec<f32> {
    let n = gw * gh;
    let star_n = normalize_robust(star_density, 0.05, 0.95);
    let edge_n = normalize_robust(edge_density, 0.05, 0.95);
    let tex_n = normalize_robust(texture_variance, 0.05, 0.95);
    let blue_n = normalize_robust(blue_score, 0.05, 0.95);

    let mut bright_penalty = vec![0.0_f32; n];
    for i in 0..n {
        bright_penalty[i] = ((brightness[i] - 0.82) / 0.18).clamp(0.0, 1.0);
    }

    let mut static_ground = vec![0.0_f32; n];
    if let Some(std_map) = edge_temporal_std {
        let std_n = normalize_robust(std_map, 0.05, 0.95);
        for i in 0..n {
            static_ground[i] = (edge_n[i] * (1.0 - std_n[i])).clamp(0.0, 1.0);
        }
    }

    let mut consensus_n = vec![0.0_f32; n];
    if let Some(consensus) = star_consensus {
        consensus_n = normalize_robust(consensus, 0.05, 0.95);
    }

    let mut score = vec![0.0_f32; n];
    for i in 0..n {
        score[i] = 1.25 * star_n[i]
            + 0.25 * blue_n[i]
            + 0.85 * consensus_n[i]
            - 1.05 * edge_n[i]
            - 0.40 * tex_n[i]
            - 0.25 * bright_penalty[i]
            - 0.45 * static_ground[i];
    }

    normalize_minmax(&score)
}

fn segment_from_score(score: &[f32], gw: usize, gh: usize) -> Vec<u8> {
    let mut mask = segment_sky_flood_fill(score, gw, gh);
    majority_filter_grid(&mut mask, gw, gh, 1);
    keep_largest_component(&mut mask, gw, gh);
    mask
}

fn refine_mask_from_grid_score(
    analysis_image: &DynamicImage,
    grid_score: &[f32],
    gw: usize,
    gh: usize,
    cell: u32,
) -> GrayImage {
    let base_mask = segment_from_score(grid_score, gw, gh);
    let w = analysis_image.width() as usize;
    let h = analysis_image.height() as usize;
    let mut out = GrayImage::new(w as u32, h as u32);
    if w == 0 || h == 0 {
        return out;
    }

    let rgb = analysis_image.to_rgb8();
    let luma = analysis_image.to_luma8();
    let rgb_raw = rgb.as_raw();
    let luma_raw = luma.as_raw();
    let cell_f = cell as f32;
    let mut score = vec![0.0_f32; w * h];

    for y in 0..h {
        for x in 0..w {
            let px_idx = y * w + x;
            let prior = interpolate_grid_value(grid_score, gw, gh, x as f32 / cell_f, y as f32 / cell_f);

            let l = luma_raw[px_idx] as f32 / 255.0;
            let base = px_idx * 3;
            let r = rgb_raw[base] as f32;
            let g = rgb_raw[base + 1] as f32;
            let b = rgb_raw[base + 2] as f32;
            let blue = ((b - r.max(g)) / 255.0).clamp(0.0, 1.0);

            let xr = (x + 1).min(w - 1);
            let yd = (y + 1).min(h - 1);
            let edge_x = (luma_raw[y * w + xr] as f32 - luma_raw[px_idx] as f32).abs() / 255.0;
            let edge_y = (luma_raw[yd * w + x] as f32 - luma_raw[px_idx] as f32).abs() / 255.0;
            let edge = (edge_x + edge_y).min(1.0);

            let bright_penalty = ((l - 0.86) / 0.14).clamp(0.0, 1.0);
            score[px_idx] = 0.72 * prior + 0.24 * blue - 0.30 * edge - 0.16 * bright_penalty;
        }
    }

    let score = normalize_minmax(&score);
    let border_idx = border_indices(w, h);
    let border_scores = border_idx.iter().map(|&i| score[i]).collect::<Vec<f32>>();
    let otsu = otsu_threshold01(&score).clamp(0.30, 0.80);
    let high = otsu.max(percentile_f32(&border_scores, 0.62) + 0.03).clamp(0.35, 0.90);
    let low = (otsu - 0.08).min(high - 0.02).max(0.20);

    let mut mask = vec![0_u8; w * h];
    let mut visited = vec![false; w * h];
    let mut q = VecDeque::<usize>::new();

    for &i in &border_idx {
        if score[i] >= high {
            visited[i] = true;
            q.push_back(i);
        }
    }

    if q.is_empty() {
        // Fallback to coarse mask when border seeds are weak.
        return render_grid_mask_to_image(&base_mask, gw, gh, w as u32, h as u32, cell);
    }

    while let Some(idx) = q.pop_front() {
        if score[idx] < low {
            continue;
        }

        mask[idx] = 1;
        let x = idx % w;
        let y = idx / w;

        if x > 0 {
            let nidx = idx - 1;
            if !visited[nidx] {
                visited[nidx] = true;
                q.push_back(nidx);
            }
        }
        if x + 1 < w {
            let nidx = idx + 1;
            if !visited[nidx] {
                visited[nidx] = true;
                q.push_back(nidx);
            }
        }
        if y > 0 {
            let nidx = idx - w;
            if !visited[nidx] {
                visited[nidx] = true;
                q.push_back(nidx);
            }
        }
        if y + 1 < h {
            let nidx = idx + w;
            if !visited[nidx] {
                visited[nidx] = true;
                q.push_back(nidx);
            }
        }
    }

    majority_filter_grid(&mut mask, w, h, 1);
    keep_largest_component(&mut mask, w, h);

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let v = if mask[idx] > 0 { 255 } else { 0 };
            out.put_pixel(x as u32, y as u32, Luma([v]));
        }
    }

    out
}

fn interpolate_grid_value(grid: &[f32], gw: usize, gh: usize, gx: f32, gy: f32) -> f32 {
    if gw == 0 || gh == 0 {
        return 0.0;
    }

    let x0 = gx.floor().clamp(0.0, (gw - 1) as f32) as usize;
    let y0 = gy.floor().clamp(0.0, (gh - 1) as f32) as usize;
    let x1 = (x0 + 1).min(gw - 1);
    let y1 = (y0 + 1).min(gh - 1);

    let fx = (gx - x0 as f32).clamp(0.0, 1.0);
    let fy = (gy - y0 as f32).clamp(0.0, 1.0);

    let v00 = grid[grid_index(gw, x0, y0)];
    let v10 = grid[grid_index(gw, x1, y0)];
    let v01 = grid[grid_index(gw, x0, y1)];
    let v11 = grid[grid_index(gw, x1, y1)];

    let v0 = v00 * (1.0 - fx) + v10 * fx;
    let v1 = v01 * (1.0 - fx) + v11 * fx;
    v0 * (1.0 - fy) + v1 * fy
}

fn otsu_threshold01(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.5;
    }

    let mut hist = [0_u32; 256];
    for &v in values {
        let idx = (v.clamp(0.0, 1.0) * 255.0).round() as usize;
        hist[idx.min(255)] += 1;
    }

    let total = values.len() as f32;
    let mut sum = 0.0_f32;
    for (i, &h) in hist.iter().enumerate() {
        sum += i as f32 * h as f32;
    }

    let mut sum_b = 0.0_f32;
    let mut w_b = 0.0_f32;
    let mut best_var = -1.0_f32;
    let mut best_t = 127_u8;

    for t in 0..=255_u8 {
        w_b += hist[t as usize] as f32;
        if w_b <= 0.0 {
            continue;
        }
        let w_f = total - w_b;
        if w_f <= 0.0 {
            break;
        }

        sum_b += t as f32 * hist[t as usize] as f32;
        let m_b = sum_b / w_b;
        let m_f = (sum - sum_b) / w_f;
        let between = w_b * w_f * (m_b - m_f) * (m_b - m_f);
        if between > best_var {
            best_var = between;
            best_t = t;
        }
    }

    best_t as f32 / 255.0
}

fn accumulate_star_density(star_density: &mut [f32], stars: &[StarPoint], w: u32, h: u32, cell: u32) {
    if stars.is_empty() {
        return;
    }

    let gw = w.div_ceil(cell) as usize;
    let gh = h.div_ceil(cell) as usize;

    let mut weights = stars
        .iter()
        .map(|s| s.intensity.max(0.0))
        .collect::<Vec<f32>>();
    let p95 = percentile_f32(&weights, 0.95).max(1e-6);

    for wv in &mut weights {
        *wv = (*wv / p95).clamp(0.0, 2.0);
    }

    for (star, wv) in stars.iter().zip(weights.iter()) {
        if star.x >= w || star.y >= h {
            continue;
        }
        let cx = (star.x / cell) as usize;
        let cy = (star.y / cell) as usize;
        let idx = grid_index(gw, cx.min(gw - 1), cy.min(gh - 1));
        star_density[idx] += 0.40 + 0.60 * *wv;
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_color_luma(
    rgb: &image::RgbImage,
    luma: &GrayImage,
    cell: usize,
    lum_sum: &mut [f32],
    lum_sq_sum: &mut [f32],
    lum_count: &mut [f32],
    blue_sum: &mut [f32],
) {
    let w = luma.width() as usize;
    let h = luma.height() as usize;
    let gw = w.div_ceil(cell);
    let gh = h.div_ceil(cell);
    let rgb_raw = rgb.as_raw();
    let lum_raw = luma.as_raw();

    for y in 0..h {
        let cy = (y / cell).min(gh.saturating_sub(1));
        for x in 0..w {
            let cx = (x / cell).min(gw.saturating_sub(1));
            let idx_grid = grid_index(gw, cx, cy);
            let idx_px = y * w + x;

            let v = lum_raw[idx_px] as f32;
            lum_sum[idx_grid] += v;
            lum_sq_sum[idx_grid] += v * v;
            lum_count[idx_grid] += 1.0;

            let base = idx_px * 3;
            let r = rgb_raw[base] as f32;
            let g = rgb_raw[base + 1] as f32;
            let b = rgb_raw[base + 2] as f32;
            let blue_excess = (b - r.max(g)).max(0.0) / 255.0;
            blue_sum[idx_grid] += blue_excess;
        }
    }
}

fn accumulate_edges(
    luma: &[u8],
    w: usize,
    h: usize,
    cell: usize,
    edge_sum: &mut [f32],
    edge_count: &mut [f32],
) {
    let gw = w.div_ceil(cell);

    if w < 3 || h < 3 {
        return;
    }

    let gh = h.div_ceil(cell);

    for y in 1..(h - 1) {
        let cy = (y / cell).min(gh.saturating_sub(1));
        for x in 1..(w - 1) {
            let cx = (x / cell).min(gw.saturating_sub(1));
            let idx_grid = grid_index(gw, cx, cy);

            let p = |xx: usize, yy: usize| luma[yy * w + xx] as i32;
            let gx = -p(x - 1, y - 1) + p(x + 1, y - 1) - 2 * p(x - 1, y) + 2 * p(x + 1, y)
                - p(x - 1, y + 1)
                + p(x + 1, y + 1);
            let gy = -p(x - 1, y - 1) - 2 * p(x, y - 1) - p(x + 1, y - 1)
                + p(x - 1, y + 1)
                + 2 * p(x, y + 1)
                + p(x + 1, y + 1);

            let mag = (gx.abs() + gy.abs()) as f32 / 2040.0;
            edge_sum[idx_grid] += mag;
            edge_count[idx_grid] += 1.0;
        }
    }
}

fn gaussian_blur_grid_in_place(data: &mut [f32], gw: usize, gh: usize, sigma: f32) {
    if sigma <= 0.0 || data.is_empty() {
        return;
    }

    let kernel = gaussian_kernel_1d(sigma);
    let r = (kernel.len() / 2) as isize;
    let mut temp = vec![0.0_f32; data.len()];

    for y in 0..gh {
        for x in 0..gw {
            let mut acc = 0.0_f32;
            for (k, kv) in kernel.iter().enumerate() {
                let dx = k as isize - r;
                let sx = (x as isize + dx).clamp(0, gw as isize - 1) as usize;
                acc += data[grid_index(gw, sx, y)] * kv;
            }
            temp[grid_index(gw, x, y)] = acc;
        }
    }

    for y in 0..gh {
        for x in 0..gw {
            let mut acc = 0.0_f32;
            for (k, kv) in kernel.iter().enumerate() {
                let dy = k as isize - r;
                let sy = (y as isize + dy).clamp(0, gh as isize - 1) as usize;
                acc += temp[grid_index(gw, x, sy)] * kv;
            }
            data[grid_index(gw, x, y)] = acc;
        }
    }
}

fn gaussian_kernel_1d(sigma: f32) -> Vec<f32> {
    let radius = (sigma * 2.5).ceil().max(1.0) as i32;
    let mut kernel = Vec::with_capacity((radius * 2 + 1) as usize);
    let mut norm = 0.0_f32;

    for i in -radius..=radius {
        let x = i as f32;
        let v = (-x * x / (2.0 * sigma * sigma)).exp();
        kernel.push(v);
        norm += v;
    }

    for k in &mut kernel {
        *k /= norm;
    }
    kernel
}

fn normalize_minmax(data: &[f32]) -> Vec<f32> {
    if data.is_empty() {
        return Vec::new();
    }

    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in data {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }

    let span = (max_v - min_v).max(1e-6);
    data.iter().map(|v| (*v - min_v) / span).collect()
}

fn normalize_robust(data: &[f32], p_lo: f32, p_hi: f32) -> Vec<f32> {
    if data.is_empty() {
        return Vec::new();
    }
    let lo = percentile_f32(data, p_lo);
    let hi = percentile_f32(data, p_hi).max(lo + 1e-6);
    data.iter().map(|v| ((*v - lo) / (hi - lo)).clamp(0.0, 1.0)).collect()
}

fn percentile_f32(data: &[f32], p: f32) -> f32 {
    if data.is_empty() {
        return 0.0;
    }
    let mut v = data.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((v.len() as f32 - 1.0) * p.clamp(0.0, 1.0)).round() as usize;
    v[idx]
}

fn border_indices(gw: usize, gh: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for x in 0..gw {
        out.push(grid_index(gw, x, 0));
        if gh > 1 {
            out.push(grid_index(gw, x, gh - 1));
        }
    }
    for y in 1..gh.saturating_sub(1) {
        out.push(grid_index(gw, 0, y));
        if gw > 1 {
            out.push(grid_index(gw, gw - 1, y));
        }
    }
    out
}

fn segment_sky_flood_fill(score: &[f32], gw: usize, gh: usize) -> Vec<u8> {
    let n = gw * gh;
    if n == 0 {
        return Vec::new();
    }

    let border = border_indices(gw, gh);
    let mut border_scores = border.iter().map(|&i| score[i]).collect::<Vec<f32>>();
    if border_scores.is_empty() {
        border_scores.push(0.0);
    }

    let high = percentile_f32(&border_scores, 0.72);
    let low = percentile_f32(score, 0.50).min(high - 0.02);

    let mut seed_indices = border
        .iter()
        .copied()
        .filter(|&i| score[i] >= high)
        .collect::<Vec<usize>>();

    if seed_indices.is_empty() {
        let mut best = border[0];
        for &i in &border {
            if score[i] > score[best] {
                best = i;
            }
        }
        seed_indices.push(best);
    }

    let mut out = vec![0_u8; n];
    let mut visited = vec![false; n];
    let mut q = VecDeque::<usize>::new();

    for &seed in &seed_indices {
        visited[seed] = true;
        q.push_back(seed);
    }

    while let Some(idx) = q.pop_front() {
        if score[idx] < low {
            continue;
        }
        out[idx] = 1;

        let x = idx % gw;
        let y = idx / gw;

        if x > 0 {
            let nidx = idx - 1;
            if !visited[nidx] {
                visited[nidx] = true;
                q.push_back(nidx);
            }
        }
        if x + 1 < gw {
            let nidx = idx + 1;
            if !visited[nidx] {
                visited[nidx] = true;
                q.push_back(nidx);
            }
        }
        if y > 0 {
            let nidx = idx - gw;
            if !visited[nidx] {
                visited[nidx] = true;
                q.push_back(nidx);
            }
        }
        if y + 1 < gh {
            let nidx = idx + gw;
            if !visited[nidx] {
                visited[nidx] = true;
                q.push_back(nidx);
            }
        }
    }

    out
}

fn majority_filter_grid(mask: &mut [u8], gw: usize, gh: usize, passes: u32) {
    if gw < 3 || gh < 3 {
        return;
    }
    let mut cur = mask.to_vec();
    let mut next = cur.clone();

    for _ in 0..passes {
        for y in 1..(gh - 1) {
            for x in 1..(gw - 1) {
                let mut on = 0_u32;
                for yy in (y - 1)..=(y + 1) {
                    for xx in (x - 1)..=(x + 1) {
                        on += cur[grid_index(gw, xx, yy)] as u32;
                    }
                }
                next[grid_index(gw, x, y)] = if on >= 5 { 1 } else { 0 };
            }
        }
        cur.copy_from_slice(&next);
    }
    mask.copy_from_slice(&cur);
}

fn keep_largest_component(mask: &mut [u8], gw: usize, gh: usize) {
    let mut visited = vec![false; mask.len()];
    let mut best_component = Vec::<usize>::new();

    for start in 0..mask.len() {
        if mask[start] == 0 || visited[start] {
            continue;
        }

        let mut component = Vec::<usize>::new();
        let mut q = VecDeque::<usize>::new();
        visited[start] = true;
        q.push_back(start);

        while let Some(idx) = q.pop_front() {
            component.push(idx);
            let x = idx % gw;
            let y = idx / gw;

            if x > 0 {
                let nidx = idx - 1;
                if mask[nidx] == 1 && !visited[nidx] {
                    visited[nidx] = true;
                    q.push_back(nidx);
                }
            }
            if x + 1 < gw {
                let nidx = idx + 1;
                if mask[nidx] == 1 && !visited[nidx] {
                    visited[nidx] = true;
                    q.push_back(nidx);
                }
            }
            if y > 0 {
                let nidx = idx - gw;
                if mask[nidx] == 1 && !visited[nidx] {
                    visited[nidx] = true;
                    q.push_back(nidx);
                }
            }
            if y + 1 < gh {
                let nidx = idx + gw;
                if mask[nidx] == 1 && !visited[nidx] {
                    visited[nidx] = true;
                    q.push_back(nidx);
                }
            }
        }

        if component.len() > best_component.len() {
            best_component = component;
        }
    }

    if best_component.is_empty() {
        return;
    }

    let mut keep = vec![0_u8; mask.len()];
    for idx in best_component {
        keep[idx] = 1;
    }
    mask.copy_from_slice(&keep);
}

fn render_grid_mask_to_image(
    grid_mask: &[u8],
    gw: usize,
    gh: usize,
    w: u32,
    h: u32,
    cell: u32,
) -> GrayImage {
    let mut out = GrayImage::new(w, h);
    let cell_usize = cell as usize;

    for y in 0..h as usize {
        let cy = (y / cell_usize).min(gh.saturating_sub(1));
        for x in 0..w as usize {
            let cx = (x / cell_usize).min(gw.saturating_sub(1));
            let v = if grid_mask[grid_index(gw, cx, cy)] > 0 { 255 } else { 0 };
            out.put_pixel(x as u32, y as u32, Luma([v]));
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgb};

    #[test]
    fn detects_sky_region_from_stars_and_edges() {
        let mut img = ImageBuffer::from_pixel(96, 96, Rgb([20, 20, 20]));

        for y in 0..48 {
            for x in 0..96 {
                img.put_pixel(x, y, Rgb([35, 35, 35]));
            }
        }

        // Add high-contrast structure on the lower half.
        for y in 48..96 {
            for x in (0..96).step_by(4) {
                img.put_pixel(x, y, Rgb([220, 220, 220]));
            }
        }

        let stars = vec![
            StarPoint {
                x: 10,
                y: 10,
                intensity: 1.0,
            },
            StarPoint {
                x: 20,
                y: 14,
                intensity: 0.8,
            },
            StarPoint {
                x: 60,
                y: 18,
                intensity: 1.2,
            },
            StarPoint {
                x: 80,
                y: 30,
                intensity: 1.0,
            },
        ];

        let mut opts = SkyMaskOptions::default();
        opts.analysis_max_dimension = 96;
        let sky = detect_sky_mask_with_stars_and_options(&DynamicImage::ImageRgb8(img), &stars, &opts);

        let mut top_on = 0usize;
        let mut bottom_on = 0usize;
        for y in 0..48 {
            for x in 0..96 {
                if sky.get_pixel(x, y)[0] > 0 {
                    top_on += 1;
                }
            }
        }
        for y in 48..96 {
            for x in 0..96 {
                if sky.get_pixel(x, y)[0] > 0 {
                    bottom_on += 1;
                }
            }
        }

        assert!(top_on > bottom_on);
    }

    #[test]
    fn multi_image_static_ground_improves_segmentation() {
        let mut images = Vec::<DynamicImage>::new();
        for k in 0..3 {
            let mut img = ImageBuffer::from_pixel(96, 96, Rgb([16, 16, 20]));
            for y in 48..96 {
                for x in 0..96 {
                    let v = if x % 6 == 0 { 220 } else { 60 };
                    img.put_pixel(x, y, Rgb([v, v, v]));
                }
            }

            // Simulate moving stars in the sky.
            for i in 0..12 {
                let x = 8 + i * 7 + k;
                let y = 8 + (i * 5) % 34;
                img.put_pixel((x % 95) as u32, y as u32, Rgb([255, 255, 255]));
            }

            images.push(DynamicImage::ImageRgb8(img));
        }

        let sky = detect_sky_mask_multi(&images);
        let mut top_on = 0usize;
        let mut bottom_on = 0usize;
        for y in 0..48 {
            for x in 0..96 {
                if sky.get_pixel(x, y)[0] > 0 {
                    top_on += 1;
                }
            }
        }
        for y in 48..96 {
            for x in 0..96 {
                if sky.get_pixel(x, y)[0] > 0 {
                    bottom_on += 1;
                }
            }
        }

        assert!(top_on > bottom_on);
    }
}
