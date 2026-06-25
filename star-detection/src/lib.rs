use image::{GrayImage, Rgb, RgbImage};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StarDetection {
    pub x: u32,
    pub y: u32,
    pub response: f32,
}

#[derive(Debug, Clone)]
pub struct GrayImageF32 {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
}

impl GrayImageF32 {
    pub fn from_luma8(img: &GrayImage) -> Self {
        let width = img.width();
        let height = img.height();
        let data = img
            .pixels()
            .map(|p| p[0] as f32 / 255.0)
            .collect::<Vec<f32>>();

        Self {
            width,
            height,
            data,
        }
    }

    fn index(&self, x: u32, y: u32) -> usize {
        (y * self.width + x) as usize
    }

    fn get_clamped(&self, x: i32, y: i32) -> f32 {
        let cx = x.clamp(0, self.width as i32 - 1) as u32;
        let cy = y.clamp(0, self.height as i32 - 1) as u32;
        self.data[self.index(cx, cy)]
    }
}

pub fn detect_stars_dog(
    img: &GrayImageF32,
    sigma_small: f32,
    sigma_large: f32,
    threshold: f32,
    min_distance: u32,
) -> Vec<StarDetection> {
    const EDGE_RATIO_MAX: f32 = 8.0;
    const PROMINENCE_FACTOR: f32 = 0.6;
    const LOCAL_STD_RADIUS: u32 = 3;
    const MIN_SNR: f32 = 2.8;

    let blurred_small = gaussian_blur(img, sigma_small);
    let blurred_large = gaussian_blur(img, sigma_large);

    let dog = blurred_small
        .iter()
        .zip(blurred_large.iter())
        .map(|(s, l)| s - l)
        .collect::<Vec<f32>>();
    let local_std = local_std_map(&dog, img.width, img.height, LOCAL_STD_RADIUS);

    let mut candidates = Vec::new();

    if img.width < 3 || img.height < 3 {
        return candidates;
    }

    for y in 1..(img.height - 1) {
        for x in 1..(img.width - 1) {
            let idx = (y * img.width + x) as usize;
            let value = dog[idx];

            if value < threshold {
                continue;
            }

            let idx = (y * img.width + x) as usize;
            let snr = value / (local_std[idx] + 1e-6);
            if snr < MIN_SNR {
                continue;
            }

            if !passes_edge_rejection(&dog, img.width, x, y, EDGE_RATIO_MAX) {
                continue;
            }

            if local_prominence(&dog, img.width, x, y) < threshold * PROMINENCE_FACTOR {
                continue;
            }

            let mut is_local_max = true;
            for ny in (y - 1)..=(y + 1) {
                for nx in (x - 1)..=(x + 1) {
                    if nx == x && ny == y {
                        continue;
                    }

                    let n_idx = (ny * img.width + nx) as usize;
                    if dog[n_idx] >= value {
                        is_local_max = false;
                        break;
                    }
                }
                if !is_local_max {
                    break;
                }
            }

            if is_local_max {
                candidates.push(StarDetection {
                    x,
                    y,
                    response: value,
                });
            }
        }
    }

    non_maximum_suppression(candidates, min_distance)
}

fn local_std_map(data: &[f32], width: u32, height: u32, radius: u32) -> Vec<f32> {
    let w = width as usize;
    let h = height as usize;
    let iw = w + 1;

    let mut integral = vec![0.0_f64; (h + 1) * (w + 1)];
    let mut integral_sq = vec![0.0_f64; (h + 1) * (w + 1)];

    for y in 0..h {
        let mut row_sum = 0.0_f64;
        let mut row_sum_sq = 0.0_f64;
        for x in 0..w {
            let v = data[y * w + x] as f64;
            row_sum += v;
            row_sum_sq += v * v;

            let above = integral[y * iw + (x + 1)];
            let above_sq = integral_sq[y * iw + (x + 1)];
            integral[(y + 1) * iw + (x + 1)] = above + row_sum;
            integral_sq[(y + 1) * iw + (x + 1)] = above_sq + row_sum_sq;
        }
    }

    let mut out = vec![0.0_f32; data.len()];
    let r = radius as usize;

    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);

        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);

            let area = ((x1 - x0 + 1) * (y1 - y0 + 1)) as f64;
            let sum = box_sum(&integral, iw, x0, y0, x1, y1);
            let sum_sq = box_sum(&integral_sq, iw, x0, y0, x1, y1);

            let mean = sum / area;
            let var = (sum_sq / area) - mean * mean;
            out[y * w + x] = var.max(0.0).sqrt() as f32;
        }
    }

    out
}

fn box_sum(integral: &[f64], stride: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> f64 {
    let a = integral[y0 * stride + x0];
    let b = integral[y0 * stride + (x1 + 1)];
    let c = integral[(y1 + 1) * stride + x0];
    let d = integral[(y1 + 1) * stride + (x1 + 1)];
    d - b - c + a
}

fn passes_edge_rejection(dog: &[f32], width: u32, x: u32, y: u32, ratio_max: f32) -> bool {
    let idx = |xx: u32, yy: u32| (yy * width + xx) as usize;

    let c = dog[idx(x, y)];
    let dxx = dog[idx(x + 1, y)] - 2.0 * c + dog[idx(x - 1, y)];
    let dyy = dog[idx(x, y + 1)] - 2.0 * c + dog[idx(x, y - 1)];
    let dxy = (dog[idx(x + 1, y + 1)]
        - dog[idx(x + 1, y - 1)]
        - dog[idx(x - 1, y + 1)]
        + dog[idx(x - 1, y - 1)])
        * 0.25;

    let tr = dxx + dyy;
    let det = dxx * dyy - dxy * dxy;
    if det <= 1e-12 {
        return false;
    }

    let score = (tr * tr) / det;
    let max_score = ((ratio_max + 1.0) * (ratio_max + 1.0)) / ratio_max;
    score <= max_score
}

fn local_prominence(dog: &[f32], width: u32, x: u32, y: u32) -> f32 {
    let idx = |xx: u32, yy: u32| (yy * width + xx) as usize;
    let center = dog[idx(x, y)];

    let mut sum = 0.0_f32;
    let mut n = 0.0_f32;
    for ny in (y - 1)..=(y + 1) {
        for nx in (x - 1)..=(x + 1) {
            if nx == x && ny == y {
                continue;
            }
            sum += dog[idx(nx, ny)];
            n += 1.0;
        }
    }

    center - (sum / n)
}

pub fn draw_star_points(base: &mut RgbImage, detections: &[StarDetection], radius: u32) {
    let w = base.width() as i32;
    let h = base.height() as i32;
    let color = Rgb([255, 255, 0]);

    for star in detections {
        let cx = star.x as i32;
        let cy = star.y as i32;
        let r = radius as i32;

        for d in -r..=r {
            let x = cx + d;
            if x >= 0 && x < w && cy >= 0 && cy < h {
                base.put_pixel(x as u32, cy as u32, color);
            }

            let y = cy + d;
            if cx >= 0 && cx < w && y >= 0 && y < h {
                base.put_pixel(cx as u32, y as u32, color);
            }
        }

        if cx >= 0 && cx < w && cy >= 0 && cy < h {
            base.put_pixel(cx as u32, cy as u32, Rgb([255, 220, 0]));
        }
    }
}

pub fn gray_image_from_vec(width: u32, height: u32, data: Vec<f32>) -> GrayImageF32 {
    assert_eq!(data.len(), (width * height) as usize);
    GrayImageF32 {
        width,
        height,
        data,
    }
}

fn gaussian_blur(img: &GrayImageF32, sigma: f32) -> Vec<f32> {
    if sigma <= 0.0 {
        return img.data.clone();
    }

    let kernel = gaussian_kernel_1d(sigma);
    let radius = (kernel.len() / 2) as i32;

    let mut temp = vec![0.0_f32; img.data.len()];
    let mut out = vec![0.0_f32; img.data.len()];

    for y in 0..img.height {
        for x in 0..img.width {
            let mut sum = 0.0_f32;
            for (k_idx, k) in kernel.iter().enumerate() {
                let dx = k_idx as i32 - radius;
                sum += img.get_clamped(x as i32 + dx, y as i32) * k;
            }
            temp[(y * img.width + x) as usize] = sum;
        }
    }

    for y in 0..img.height {
        for x in 0..img.width {
            let mut sum = 0.0_f32;
            for (k_idx, k) in kernel.iter().enumerate() {
                let dy = k_idx as i32 - radius;
                let sy = (y as i32 + dy).clamp(0, img.height as i32 - 1) as u32;
                sum += temp[(sy * img.width + x) as usize] * k;
            }
            out[(y * img.width + x) as usize] = sum;
        }
    }

    out
}

fn gaussian_kernel_1d(sigma: f32) -> Vec<f32> {
    let radius = (sigma * 3.0).ceil().max(1.0) as i32;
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

fn non_maximum_suppression(mut candidates: Vec<StarDetection>, min_distance: u32) -> Vec<StarDetection> {
    candidates.sort_by(|a, b| {
        b.response
            .partial_cmp(&a.response)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let min_d2 = (min_distance * min_distance) as i64;
    let mut selected: Vec<StarDetection> = Vec::new();

    'candidate_loop: for c in candidates {
        for s in &selected {
            let dx = c.x as i64 - s.x as i64;
            let dy = c.y as i64 - s.y as i64;
            if dx * dx + dy * dy <= min_d2 {
                continue 'candidate_loop;
            }
        }
        selected.push(c);
    }

    selected
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    #[test]
    fn detects_points_in_synthetic_image() {
        let width = 64;
        let height = 64;
        let mut data = vec![0.0_f32; (width * height) as usize];

        for &(x, y) in &[(10, 10), (30, 20), (50, 45)] {
            data[(y * width + x) as usize] = 1.0;
        }

        let img = gray_image_from_vec(width, height, data);
        let stars = detect_stars_dog(&img, 1.0, 2.2, 0.03, 3);

        assert!(stars.len() >= 3);
    }

    #[test]
    fn draw_points_keeps_dimensions() {
        let mut img = RgbImage::new(32, 32);
        let stars = vec![StarDetection {
            x: 16,
            y: 16,
            response: 1.0,
        }];

        draw_star_points(&mut img, &stars, 2);
        assert_eq!(img.width(), 32);
        assert_eq!(img.height(), 32);
    }

    #[test]
    fn converts_luma8() {
        let mut img = GrayImage::new(2, 1);
        img.put_pixel(0, 0, Luma([0]));
        img.put_pixel(1, 0, Luma([255]));

        let out = GrayImageF32::from_luma8(&img);
        assert_eq!(out.data.len(), 2);
        assert!((out.data[0] - 0.0).abs() < 1e-6);
        assert!((out.data[1] - 1.0).abs() < 1e-6);
    }
}
