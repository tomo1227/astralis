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

#[derive(Clone)]
struct CellFeatures {
	star_density: Vec<f32>,
	nearest_star_inv: Vec<f32>,
	edge: Vec<f32>,
	texture: Vec<f32>,
	gw: usize,
	gh: usize,
}

#[derive(Clone, Copy)]
struct Proto {
	star_density: f32,
	nearest_star_inv: f32,
	edge: f32,
	texture: f32,
}

pub fn detect_sky_mask(image: &GrayImage, stars: &[StarPoint]) -> GrayImage {
	detect_sky_mask_with_stars_and_options(image, stars, &SkyMaskOptions::default())
}

pub fn detect_sky_mask_with_max_dimension(
	image: &GrayImage,
	stars: &[StarPoint],
	max_dimension: u32,
) -> GrayImage {
	let opts = SkyMaskOptions {
		analysis_max_dimension: max_dimension,
		..SkyMaskOptions::default()
	};
	detect_sky_mask_with_stars_and_options(image, stars, &opts)
}

pub fn detect_sky_mask_auto(image: &GrayImage) -> GrayImage {
	detect_sky_mask_auto_with_options(image, &SkyMaskOptions::default())
}

pub fn detect_sky_mask_auto_with_max_dimension(image: &GrayImage, max_dimension: u32) -> GrayImage {
	let opts = SkyMaskOptions {
		analysis_max_dimension: max_dimension,
		..SkyMaskOptions::default()
	};
	detect_sky_mask_auto_with_options(image, &opts)
}

// Legacy compatibility: returns a ground mask (255 = ground, 0 = sky).
pub fn detect_ground_mask(image: &GrayImage) -> GrayImage {
	let sky = detect_sky_mask_auto(image);
	invert_mask(&sky)
}

pub fn detect_ground_mask_with_max_dimension(image: &GrayImage, max_dimension: u32) -> GrayImage {
	let sky = detect_sky_mask_auto_with_max_dimension(image, max_dimension);
	invert_mask(&sky)
}

fn invert_mask(sky: &GrayImage) -> GrayImage {
	let mut ground = GrayImage::new(sky.width(), sky.height());
	for (x, y, p) in sky.enumerate_pixels() {
		ground.put_pixel(x, y, Luma([255_u8.saturating_sub(p[0])]));
	}
	ground
}

fn detect_sky_mask_auto_with_options(
    image: &GrayImage,
    opts: &SkyMaskOptions,
) -> GrayImage {
    let analysis = resize_gray_for_analysis(image, opts.analysis_max_dimension);

    let gray_f32 = GrayImageF32::from_luma8(&analysis);

    let stars = detect_stars_dog(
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
    .collect::<Vec<_>>();

    let mask_small = detect_sky_mask_with_stars_and_options(
        &analysis,
        &stars,
        opts,
    );

    if mask_small.width() == image.width()
        && mask_small.height() == image.height()
    {
        mask_small
    } else {
        image::imageops::resize(
            &mask_small,
            image.width(),
            image.height(),
            FilterType::Nearest,
        )
    }
}
fn detect_sky_mask_with_stars_and_options(
	image: &GrayImage,
	stars: &[StarPoint],
	opts: &SkyMaskOptions,
) -> GrayImage {
	let analysis = resize_gray_for_analysis(image, opts.analysis_max_dimension);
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
	let f = compute_cell_features(&analysis, &scaled_stars, cell);
	let mut labels = classify_sky_cells(&f);

	morphology_open_close_grid(&mut labels, f.gw, f.gh, 1);
	remove_tiny_islands(&mut labels, f.gw, f.gh);

	let mask_small = render_grid_mask_to_image(&labels, f.gw, f.gh, aw, ah, cell);
	if image.width() == analysis.width() && image.height() == analysis.height() {
		mask_small
	} else {
		DynamicImage::ImageLuma8(mask_small)
			.resize_exact(image.width(), image.height(), FilterType::Nearest)
			.to_luma8()
	}
}

fn resize_gray_for_analysis(image: &GrayImage, max_dim: u32) -> GrayImage {
    if max_dim == 0
        || (image.width() <= max_dim && image.height() <= max_dim)
    {
        return image.clone();
    }

    let scale = max_dim as f32
        / image.width().max(image.height()) as f32;

    let width = (image.width() as f32 * scale) as u32;
    let height = (image.height() as f32 * scale) as u32;

    image::imageops::resize(
        image,
        width,
        height,
        FilterType::Triangle,
    )
}
fn choose_grid_cell_size(w: u32, h: u32) -> u32 {
	let longest = w.max(h);
	let target_cells = 56_u32;
	(longest / target_cells).clamp(20, 52)
}

fn grid_index(gw: usize, x: usize, y: usize) -> usize {
	y * gw + x
}

fn compute_cell_features(image: &GrayImage, stars: &[StarPoint], cell: u32) -> CellFeatures {
	let luma = image;
	let w = image.width() as usize;
	let h = image.height() as usize;
	let gw = w.div_ceil(cell as usize);
	let gh = h.div_ceil(cell as usize);
	let n = gw * gh;

	let mut star_density = vec![0.0_f32; n];
	let mut nearest_star_inv = vec![0.0_f32; n];
	let mut edge_sum = vec![0.0_f32; n];
	let mut edge_count = vec![0.0_f32; n];
	let mut lum_sum = vec![0.0_f32; n];
	let mut lum_sq = vec![0.0_f32; n];
	let mut lum_count = vec![0.0_f32; n];

	accumulate_star_density(&mut star_density, stars, image.width(), image.height(), cell);
	accumulate_nearest_star_inv(
		&mut nearest_star_inv,
		stars,
		image.width(),
		image.height(),
		cell,
	);
	accumulate_edges_sobel_laplacian(
		luma.as_raw(),
		w,
		h,
		cell as usize,
		&mut edge_sum,
		&mut edge_count,
	);
	accumulate_luma_stats(
		luma.as_raw(),
		w,
		h,
		cell as usize,
		&mut lum_sum,
		&mut lum_sq,
		&mut lum_count,
	);

	let mut edge = vec![0.0_f32; n];
	let mut texture = vec![0.0_f32; n];
	for i in 0..n {
		edge[i] = if edge_count[i] > 0.0 {
			edge_sum[i] / edge_count[i]
		} else {
			0.0
		};
		if lum_count[i] > 0.0 {
			let mean = lum_sum[i] / lum_count[i];
			let var = (lum_sq[i] / lum_count[i]) - mean * mean;
			texture[i] = (var.max(0.0) / (255.0 * 255.0)).sqrt();
		}
	}

	gaussian_blur_grid_in_place(&mut star_density, gw, gh, 1.1);
	gaussian_blur_grid_in_place(&mut nearest_star_inv, gw, gh, 0.9);
	gaussian_blur_grid_in_place(&mut edge, gw, gh, 0.9);
	gaussian_blur_grid_in_place(&mut texture, gw, gh, 0.7);

	CellFeatures {
		star_density: normalize_robust(&star_density, 0.03, 0.97),
		nearest_star_inv: normalize_robust(&nearest_star_inv, 0.03, 0.97),
		edge: normalize_robust(&edge, 0.03, 0.97),
		texture: normalize_robust(&texture, 0.03, 0.97),
		gw,
		gh,
	}
}

fn classify_sky_cells(f: &CellFeatures) -> Vec<u8> {
	let n = f.gw * f.gh;
	if n == 0 {
		return Vec::new();
	}

	let mut score = vec![0.0_f32; n];
	for i in 0..n {
		score[i] = 1.35 * f.star_density[i]
			+ 0.90 * f.nearest_star_inv[i]
			- 1.05 * f.edge[i]
			- 0.75 * f.texture[i];
	}
	let score_n = normalize_minmax(&score);

	let star_p70 = percentile_f32(&f.star_density, 0.70);
	let near_p65 = percentile_f32(&f.nearest_star_inv, 0.65);
	let edge_p65 = percentile_f32(&f.edge, 0.65);
	let tex_p65 = percentile_f32(&f.texture, 0.65);
	let score_p75 = percentile_f32(&score_n, 0.75);
	let score_p25 = percentile_f32(&score_n, 0.25);

	let mut sky_seed = vec![false; n];
	let mut ground_seed = vec![false; n];
	for i in 0..n {
		if score_n[i] >= score_p75
			&& f.star_density[i] >= star_p70
			&& f.nearest_star_inv[i] >= near_p65
			&& f.edge[i] <= edge_p65
		{
			sky_seed[i] = true;
		}

		if score_n[i] <= score_p25 && (f.edge[i] >= edge_p65 || f.texture[i] >= tex_p65) {
			ground_seed[i] = true;
		}
	}

	// Seed不足時のフォールバック
	if sky_seed.iter().filter(|v| **v).count() < (n / 40).max(4) {
		for i in 0..n {
			if score_n[i] > percentile_f32(&score_n, 0.88) {
				sky_seed[i] = true;
			}
		}
	}
	if ground_seed.iter().filter(|v| **v).count() < (n / 40).max(4) {
		for i in 0..n {
			if score_n[i] < percentile_f32(&score_n, 0.12) {
				ground_seed[i] = true;
			}
		}
	}

	let sky_proto = estimate_proto(f, &sky_seed);
	let ground_proto = estimate_proto(f, &ground_seed);

	let mut labels = vec![0_u8; n];
	for i in 0..n {
		let es = unary_energy(f, i, sky_proto);
		let eg = unary_energy(f, i, ground_proto);
		labels[i] = if es <= eg { 1 } else { 0 };
	}
	for i in 0..n {
		if sky_seed[i] {
			labels[i] = 1;
		}
		if ground_seed[i] {
			labels[i] = 0;
		}
	}

	// Potts-like ICM refinement (position-invariant)
	let lambda = 0.35_f32;
	for _ in 0..6 {
		for y in 0..f.gh {
			for x in 0..f.gw {
				let i = grid_index(f.gw, x, y);
				if sky_seed[i] || ground_seed[i] {
					continue;
				}

				let es = unary_energy(f, i, sky_proto)
					+ lambda * neighbor_disagreement_cost(&labels, f.gw, f.gh, x, y, 1);
				let eg = unary_energy(f, i, ground_proto)
					+ lambda * neighbor_disagreement_cost(&labels, f.gw, f.gh, x, y, 0);
				labels[i] = if es <= eg { 1 } else { 0 };
			}
		}
	}

	labels
}

fn estimate_proto(f: &CellFeatures, seed: &[bool]) -> Proto {
	let mut n = 0.0_f32;
	let mut p = Proto {
		star_density: 0.0,
		nearest_star_inv: 0.0,
		edge: 0.0,
		texture: 0.0,
	};
	for (i, &on) in seed.iter().enumerate() {
		if !on {
			continue;
		}
		p.star_density += f.star_density[i];
		p.nearest_star_inv += f.nearest_star_inv[i];
		p.edge += f.edge[i];
		p.texture += f.texture[i];
		n += 1.0;
	}
	if n <= 0.0 {
		return Proto {
			star_density: percentile_f32(&f.star_density, 0.5),
			nearest_star_inv: percentile_f32(&f.nearest_star_inv, 0.5),
			edge: percentile_f32(&f.edge, 0.5),
			texture: percentile_f32(&f.texture, 0.5),
		};
	}
	p.star_density /= n;
	p.nearest_star_inv /= n;
	p.edge /= n;
	p.texture /= n;
	p
}

fn unary_energy(f: &CellFeatures, i: usize, p: Proto) -> f32 {
	let ds = f.star_density[i] - p.star_density;
	let dn = f.nearest_star_inv[i] - p.nearest_star_inv;
	let de = f.edge[i] - p.edge;
	let dt = f.texture[i] - p.texture;
	1.2 * ds * ds + 0.9 * dn * dn + 1.1 * de * de + 0.9 * dt * dt
}

fn neighbor_disagreement_cost(labels: &[u8], gw: usize, gh: usize, x: usize, y: usize, cls: u8) -> f32 {
	let mut c = 0.0_f32;
	if x > 0 && labels[grid_index(gw, x - 1, y)] != cls {
		c += 1.0;
	}
	if x + 1 < gw && labels[grid_index(gw, x + 1, y)] != cls {
		c += 1.0;
	}
	if y > 0 && labels[grid_index(gw, x, y - 1)] != cls {
		c += 1.0;
	}
	if y + 1 < gh && labels[grid_index(gw, x, y + 1)] != cls {
		c += 1.0;
	}
	c
}

fn morphology_open_close_grid(mask: &mut [u8], gw: usize, gh: usize, radius: usize) {
	if mask.is_empty() || gw == 0 || gh == 0 {
		return;
	}
	let opened = dilate_grid(&erode_grid(mask, gw, gh, radius), gw, gh, radius);
	let closed = erode_grid(&dilate_grid(&opened, gw, gh, radius), gw, gh, radius);
	mask.copy_from_slice(&closed);
}

fn erode_grid(mask: &[u8], gw: usize, gh: usize, radius: usize) -> Vec<u8> {
	let mut out = vec![0_u8; mask.len()];
	let r = radius as isize;
	for y in 0..gh {
		for x in 0..gw {
			let mut all_on = true;
			for dy in -r..=r {
				for dx in -r..=r {
					let xx = (x as isize + dx).clamp(0, gw as isize - 1) as usize;
					let yy = (y as isize + dy).clamp(0, gh as isize - 1) as usize;
					if mask[grid_index(gw, xx, yy)] == 0 {
						all_on = false;
						break;
					}
				}
				if !all_on {
					break;
				}
			}
			out[grid_index(gw, x, y)] = if all_on { 1 } else { 0 };
		}
	}
	out
}

fn dilate_grid(mask: &[u8], gw: usize, gh: usize, radius: usize) -> Vec<u8> {
	let mut out = vec![0_u8; mask.len()];
	let r = radius as isize;
	for y in 0..gh {
		for x in 0..gw {
			let mut any_on = false;
			for dy in -r..=r {
				for dx in -r..=r {
					let xx = (x as isize + dx).clamp(0, gw as isize - 1) as usize;
					let yy = (y as isize + dy).clamp(0, gh as isize - 1) as usize;
					if mask[grid_index(gw, xx, yy)] > 0 {
						any_on = true;
						break;
					}
				}
				if any_on {
					break;
				}
			}
			out[grid_index(gw, x, y)] = if any_on { 1 } else { 0 };
		}
	}
	out
}

fn remove_tiny_islands(mask: &mut [u8], gw: usize, gh: usize) {
	if mask.is_empty() || gw == 0 || gh == 0 {
		return;
	}
	let min_keep = (mask.len() / 900).max(3);
	remove_tiny_components_for_label(mask, gw, gh, 1, min_keep);
	remove_tiny_components_for_label(mask, gw, gh, 0, min_keep);
}

fn remove_tiny_components_for_label(mask: &mut [u8], gw: usize, gh: usize, label: u8, min_keep: usize) {
	let mut visited = vec![false; mask.len()];
	let mut q = VecDeque::<usize>::new();
	for start in 0..mask.len() {
		if visited[start] || mask[start] != label {
			continue;
		}

		visited[start] = true;
		q.push_back(start);
		let mut comp = Vec::<usize>::new();

		while let Some(idx) = q.pop_front() {
			comp.push(idx);
			let x = idx % gw;
			let y = idx / gw;

			if x > 0 {
				let nidx = idx - 1;
				if !visited[nidx] && mask[nidx] == label {
					visited[nidx] = true;
					q.push_back(nidx);
				}
			}
			if x + 1 < gw {
				let nidx = idx + 1;
				if !visited[nidx] && mask[nidx] == label {
					visited[nidx] = true;
					q.push_back(nidx);
				}
			}
			if y > 0 {
				let nidx = idx - gw;
				if !visited[nidx] && mask[nidx] == label {
					visited[nidx] = true;
					q.push_back(nidx);
				}
			}
			if y + 1 < gh {
				let nidx = idx + gw;
				if !visited[nidx] && mask[nidx] == label {
					visited[nidx] = true;
					q.push_back(nidx);
				}
			}
		}

		if comp.len() < min_keep {
			for idx in comp {
				mask[idx] = 1_u8.saturating_sub(label);
			}
		}
	}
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
		let x0 = cx.saturating_sub(1);
		let x1 = (cx + 1).min(gw - 1);
		let y0 = cy.saturating_sub(1);
		let y1 = (cy + 1).min(gh - 1);
		for yy in y0..=y1 {
			for xx in x0..=x1 {
				let dx = xx as isize - cx as isize;
				let dy = yy as isize - cy as isize;
				let k = (-(dx * dx + dy * dy) as f32 / 1.4).exp();
				star_density[grid_index(gw, xx, yy)] += (0.35 + 0.65 * *wv) * k;
			}
		}
	}
}

fn accumulate_nearest_star_inv(
	nearest_star_inv: &mut [f32],
	stars: &[StarPoint],
	w: u32,
	h: u32,
	cell: u32,
) {
	if nearest_star_inv.is_empty() {
		return;
	}
	let gw = w.div_ceil(cell) as usize;
	let gh = h.div_ceil(cell) as usize;
	if stars.is_empty() {
		return;
	}

	let cell_f = cell as f32;
	for y in 0..gh {
		let py = ((y as f32 + 0.5) * cell_f).min(h.saturating_sub(1) as f32);
		for x in 0..gw {
			let px = ((x as f32 + 0.5) * cell_f).min(w.saturating_sub(1) as f32);
			let mut best_d2 = f32::INFINITY;
			for s in stars {
				let dx = s.x as f32 - px;
				let dy = s.y as f32 - py;
				let d2 = dx * dx + dy * dy;
				if d2 < best_d2 {
					best_d2 = d2;
				}
			}
			let d = best_d2.sqrt();
			nearest_star_inv[grid_index(gw, x, y)] = 1.0 / (d + cell_f.max(1.0));
		}
	}
}

fn accumulate_luma_stats(
	luma: &[u8],
	w: usize,
	h: usize,
	cell: usize,
	lum_sum: &mut [f32],
	lum_sq: &mut [f32],
	lum_count: &mut [f32],
) {
	let gw = w.div_ceil(cell);
	let gh = h.div_ceil(cell);
	for y in 0..h {
		let cy = (y / cell).min(gh.saturating_sub(1));
		for x in 0..w {
			let cx = (x / cell).min(gw.saturating_sub(1));
			let idxg = grid_index(gw, cx, cy);
			let v = luma[y * w + x] as f32;
			lum_sum[idxg] += v;
			lum_sq[idxg] += v * v;
			lum_count[idxg] += 1.0;
		}
	}
}

fn accumulate_edges_sobel_laplacian(
	luma: &[u8],
	w: usize,
	h: usize,
	cell: usize,
	edge_sum: &mut [f32],
	edge_count: &mut [f32],
) {
	let gw = w.div_ceil(cell);
	let gh = h.div_ceil(cell);

	if w < 3 || h < 3 {
		return;
	}

	for y in 1..(h - 1) {
		let cy = (y / cell).min(gh.saturating_sub(1));
		for x in 1..(w - 1) {
			let cx = (x / cell).min(gw.saturating_sub(1));
			let idxg = grid_index(gw, cx, cy);

			let p = |xx: usize, yy: usize| luma[yy * w + xx] as i32;
			let gx = -p(x - 1, y - 1) + p(x + 1, y - 1) - 2 * p(x - 1, y) + 2 * p(x + 1, y)
				- p(x - 1, y + 1)
				+ p(x + 1, y + 1);
			let gy = -p(x - 1, y - 1) - 2 * p(x, y - 1) - p(x + 1, y - 1)
				+ p(x - 1, y + 1)
				+ 2 * p(x, y + 1)
				+ p(x + 1, y + 1);

			let c = p(x, y);
			let lap = (p(x - 1, y) + p(x + 1, y) + p(x, y - 1) + p(x, y + 1) - 4 * c).abs();

			let sobel = (gx.abs() + gy.abs()) as f32 / 2040.0;
			let lap_n = lap as f32 / 1020.0;
			let e = (0.72 * sobel + 0.28 * lap_n).min(1.0);
			edge_sum[idxg] += e;
			edge_count[idxg] += 1.0;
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

#[cfg(test)]
mod tests {
	use super::*;
	use image::{ImageBuffer, Rgb};

	#[test]
	fn detects_sky_region_from_stars_and_edges() {
		let mut img = ImageBuffer::from_pixel(96, 96, Luma([20]));

		for y in 0..48 {
			for x in 0..96 {
				img.put_pixel(x, y, Luma([35]));
			}
		}

		for y in 48..96 {
			for x in (0..96).step_by(4) {
				img.put_pixel(x, y, Luma([220]));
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

		let opts = SkyMaskOptions {
			analysis_max_dimension: 96,
			..SkyMaskOptions::default()
		};
		let sky = detect_sky_mask_with_stars_and_options(&img, &stars, &opts);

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
