use anyhow::{bail, Context, Result};
use image::imageops::FilterType;
use image::{Rgb, RgbImage};
use indicatif::{ParallelProgressIterator, ProgressBar, ProgressStyle};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

// Pipeline overview (Julia reference):
// - `import_images(sx)` loads, grayscales, and resizes input images.
// - `ssim_reduce(X, th, q)` selects frames that differ enough (SSIM quantile).
// - `ssim_clusters(X, Y, q, ϵ, min_n)` finds low-SSIM pixel clusters per pair.
// - `ssim_cluster_centers(ci)` computes cluster centers for JSON output.
// - `make_video(dX, ssim_i, ssim_c, sname)` renders the 3-panel MP4.
//
// Data flow:
// - Input: `ssim.json` + source images in `import.image_dir`.
// - Cache: `import.save_dir/images.bin` (binary cache of resized grayscale images).
// - Output: `import.save_dir/ssid_result.json` + `import.save_dir/ssid_result.mp4`.

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ImportSettings {
    name_prefix: String,
    image_size: [u32; 2],
    image_dir: String,
    save_dir: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SsimSettings {
    threshold: f32,
    quantile: f32,
    epsilon: f32,
    min_neighbors: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Settings {
    import: ImportSettings,
    ssim: SsimSettings,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ImageData {
    width: u32,
    height: u32,
    data: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CacheData {
    images: Vec<ImageData>,
    filenames: Vec<String>,
    settings: ImportSettings,
}

#[derive(Debug, Serialize)]
struct OutputData {
    #[serde(skip_serializing_if = "Option::is_none")]
    comment: Option<String>,
    filenames: Vec<String>,
    cluster_centers: Vec<Vec<[i32; 2]>>,
    image_index: Vec<usize>,
}

fn main() -> Result<()> {
    let settings_path = find_settings_path()?;
    let settings = load_settings(&settings_path)?;
    reduce(settings)
}

/// Locate ssim.json in the working dir or its parent.
fn find_settings_path() -> Result<PathBuf> {
    let local = PathBuf::from("ssim.json");
    if local.exists() {
        return Ok(local);
    }
    let parent = PathBuf::from("..").join("ssim.json");
    if parent.exists() {
        return Ok(parent);
    }
    bail!("ssim.json not found in current or parent directory");
}

/// Read settings from JSON and resolve relative paths.
/// Julia reference: `sx = JSON.parsefile("ssim.json")`.
fn load_settings<P: AsRef<Path>>(path: P) -> Result<Settings> {
    let data = fs::read_to_string(path.as_ref())
        .with_context(|| format!("failed to read {}", path.as_ref().display()))?;
    let mut settings: Settings = serde_json::from_str(&data)
        .with_context(|| format!("failed to parse {}", path.as_ref().display()))?;
    let base_dir = path
        .as_ref()
        .parent()
        .unwrap_or_else(|| Path::new("."));
    settings.import.image_dir = resolve_path(base_dir, &settings.import.image_dir);
    settings.import.save_dir = resolve_path(base_dir, &settings.import.save_dir);
    Ok(settings)
}

/// Resolve `image_dir` and `save_dir` relative to the JSON file location.
fn resolve_path(base_dir: &Path, raw: &str) -> String {
    let path = Path::new(raw);
    if path.is_absolute() {
        raw.to_string()
    } else {
        base_dir.join(path).to_string_lossy().to_string()
    }
}

/// Run the full pipeline: import (or load cache), SSIM reduce, cluster, JSON + MP4 output.
/// Julia reference: `reduce(sx)`.
fn reduce(settings: Settings) -> Result<()> {
    let save_dir = Path::new(&settings.import.save_dir);
    fs::create_dir_all(save_dir)
        .with_context(|| format!("failed to create {}", save_dir.display()))?;
    let cache_path = save_dir.join("images.bin");

    println!("\nImporting images...");
    println!("\n  Settings:");
    println!("    name_prefix => {}", settings.import.name_prefix);
    println!("    image_size => {:?}", settings.import.image_size);
    println!("    image_dir => {}", settings.import.image_dir);
    println!("    save_dir => {}", settings.import.save_dir);

    let data = if cache_path.exists() {
        println!("  Loading cached images from {}", cache_path.display());
        load_cache(&cache_path)?
    } else {
        let data = import_images(&settings.import)?;
        save_cache(&cache_path, &data)?;
        data
    };

    let ssim = settings.ssim;
    println!("\nSSIM analysis...");
    println!("\n  Settings:");
    println!("    threshold => {}", ssim.threshold);
    println!("    quantile => {}", ssim.quantile);
    println!("    epsilon => {}", ssim.epsilon);
    println!("    min_neighbors => {}", ssim.min_neighbors);

    let images = data.images;
    if images.len() < 2 {
        bail!("need at least two images to run SSIM analysis");
    }

    println!("\nSearching for SSIM changes...");
    let (_score, ssim_i) = ssim_reduce(&images, ssim.threshold, ssim.quantile)?;
    let n = ssim_i.len();
    let pct = (n as f32) * 100.0 / (images.len() as f32);
    println!("Found {} images ({:.2}%).", n, pct);

    let mut reduced_images = Vec::new();
    let mut reduced_filenames = Vec::new();
    for &idx in &ssim_i {
        reduced_images.push(images[idx].clone());
        reduced_filenames.push(data.filenames[idx].clone());
    }

    println!("\nFinding SSIM clusters...");
    let mut ssim_clusters_all: Vec<Vec<Vec<(usize, usize)>>> = Vec::new();
    let mut ssim_centers_all: Vec<Vec<[i32; 2]>> = Vec::new();
    if reduced_images.len() >= 2 {
        let pair_count = reduced_images.len() - 1;
        let pb = progress_bar(pair_count);
        let results: Vec<Result<(Vec<Vec<(usize, usize)>>, Vec<[i32; 2]>)>> =
            (0..pair_count)
                .into_par_iter()
                .progress_with(pb)
                .map(|i| {
                    let clusters = ssim_clusters(
                        &reduced_images[i],
                        &reduced_images[i + 1],
                        ssim.quantile,
                        ssim.epsilon,
                        ssim.min_neighbors,
                    )?;
                    let centers = ssim_cluster_centers(&clusters);
                    Ok((clusters, centers))
                })
                .collect();
        for res in results {
            let (clusters, centers) = res?;
            ssim_clusters_all.push(clusters);
            ssim_centers_all.push(centers);
        }
    }

    let output_path = save_dir.join("ssid_result.json");
    let output = OutputData {
        comment: Some(
            "filenames: selected image paths; image_index: 1-based indices into the original image list; cluster_centers: per consecutive pair, list of [row, col] centers for low-SSIM clusters (1-based pixel coords).".to_string(),
        ),
        filenames: reduced_filenames,
        cluster_centers: ssim_centers_all
            .iter()
            .map(|centers| {
                centers
                    .iter()
                    .map(|c| [c[0] + 1, c[1] + 1])
                    .collect()
            })
            .collect(),
        image_index: ssim_i.iter().map(|i| i + 1).collect(),
    };
    let json = serde_json::to_string_pretty(&output)
        .context("failed to serialize ssid_result.json")?;
    fs::write(&output_path, json)
        .with_context(|| format!("failed to write {}", output_path.display()))?;
    println!("Saved results to {}", output_path.display());

    if reduced_images.len() >= 2 {
        let video_path = save_dir.join("ssid_result.mp4");
        println!("Saving video to {}", video_path.display());
        make_video(&reduced_images, &ssim_i, &ssim_clusters_all, &video_path)?;
    } else {
        println!("Skipping video: need at least two reduced images.");
    }

    println!("Done.");
    Ok(())
}

/// Load images from disk, resize to target size, and build the cache structure.
/// Julia reference: `import_images(sx)`.
fn import_images(settings: &ImportSettings) -> Result<CacheData> {
    let image_dir = Path::new(&settings.image_dir);
    let mut filenames: Vec<PathBuf> = fs::read_dir(image_dir)
        .with_context(|| format!("failed to read {}", image_dir.display()))?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| path.extension().map(|e| e == "jpg").unwrap_or(false))
        .collect();
    filenames.sort();

    let pb = progress_bar(filenames.len());
    let results: Vec<Result<ImageData>> = filenames
        .par_iter()
        .progress_with(pb)
        .map(|path| load_grayscale_resize(path, settings.image_size))
        .collect();
    let mut images = Vec::with_capacity(results.len());
    for res in results {
        images.push(res?);
    }
    let filenames_out = filenames
        .iter()
        .map(|path| path.to_string_lossy().to_string())
        .collect();

    Ok(CacheData {
        images,
        filenames: filenames_out,
        settings: settings.clone(),
    })
}

/// Decode image, convert to grayscale, resize, and return normalized f32 pixels.
/// Julia reference: `imresize(Gray.(load(fp)), sz)`.
fn load_grayscale_resize(path: &Path, size: [u32; 2]) -> Result<ImageData> {
    let img = image::open(path)
        .with_context(|| format!("failed to open image {}", path.display()))?;
    let gray = img.to_luma8();
    let resized = image::imageops::resize(&gray, size[1], size[0], FilterType::Triangle);

    let (width, height) = resized.dimensions();
    let mut data = Vec::with_capacity((width * height) as usize);
    for p in resized.pixels() {
        data.push(p[0] as f32 / 255.0);
    }

    Ok(ImageData {
        width,
        height,
        data,
    })
}

/// Persist the cache to disk (Rust bincode).
fn save_cache(path: &Path, data: &CacheData) -> Result<()> {
    let bytes = bincode::serialize(data).context("failed to serialize cache")?;
    fs::write(path, bytes).with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
}

/// Load the cache from disk (Rust bincode).
fn load_cache(path: &Path) -> Result<CacheData> {
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    let data: CacheData = bincode::deserialize(&bytes).context("failed to decode cache")?;
    Ok(data)
}

/// Sequentially compare images with SSIM and keep indices where similarity drops.
/// Julia reference: `ssim_reduce(X, th, q)`.
fn ssim_reduce(
    images: &[ImageData],
    threshold: f32,
    quantile_q: f32,
) -> Result<(Vec<f32>, Vec<usize>)> {
    let mut score = vec![0.0f32];
    let mut indices = Vec::new();
    let mut j = 0usize;

    let pb = progress_bar(images.len().saturating_sub(1));
    for i in 1..images.len() {
        let sm = ssim_map(&images[j], &images[i])?;
        let mut values = sm.clone();
        let q = quantile(&mut values, quantile_q);
        let s0 = 1.0 - q;
        if s0 > threshold {
            indices.push(j);
            j = i;
        }
        score.push(s0);
        pb.inc(1);
    }
    pb.finish_and_clear();

    Ok((score, indices))
}

/// Compute per-pixel SSIM map between two grayscale images.
/// Julia reference: `ssim_map(x, y)`.
fn ssim_map(x: &ImageData, y: &ImageData) -> Result<Vec<f32>> {
    if x.width != y.width || x.height != y.height {
        bail!("SSIM input images must have identical dimensions");
    }

    let ksize = 11usize;
    let kernel = gaussian_kernel(1.5, ksize);

    let mu_x = convolve(x, &kernel, ksize);
    let mu_y = convolve(y, &kernel, ksize);

    let mu_x2: Vec<f32> = mu_x.iter().map(|v| v * v).collect();
    let mu_y2: Vec<f32> = mu_y.iter().map(|v| v * v).collect();
    let mu_xy: Vec<f32> = mu_x
        .iter()
        .zip(mu_y.iter())
        .map(|(a, b)| a * b)
        .collect();

    let x_sq: Vec<f32> = x.data.iter().map(|v| v * v).collect();
    let y_sq: Vec<f32> = y.data.iter().map(|v| v * v).collect();
    let xy: Vec<f32> = x
        .data
        .iter()
        .zip(y.data.iter())
        .map(|(a, b)| a * b)
        .collect();

    let sigma_x2 = convolve_vec(&x_sq, x.width, x.height, &kernel, ksize)
        .iter()
        .zip(mu_x2.iter())
        .map(|(a, b)| a - b)
        .collect::<Vec<f32>>();
    let sigma_y2 = convolve_vec(&y_sq, y.width, y.height, &kernel, ksize)
        .iter()
        .zip(mu_y2.iter())
        .map(|(a, b)| a - b)
        .collect::<Vec<f32>>();
    let sigma_xy = convolve_vec(&xy, x.width, x.height, &kernel, ksize)
        .iter()
        .zip(mu_xy.iter())
        .map(|(a, b)| a - b)
        .collect::<Vec<f32>>();

    let c1 = (0.01f32).powi(2);
    let c2 = (0.03f32).powi(2);

    let mut out = Vec::with_capacity((x.width * x.height) as usize);
    for idx in 0..out.capacity() {
        let num = (2.0 * mu_xy[idx] + c1) * (2.0 * sigma_xy[idx] + c2);
        let den = (mu_x2[idx] + mu_y2[idx] + c1) * (sigma_x2[idx] + sigma_y2[idx] + c2);
        if den == 0.0 {
            out.push(0.0);
        } else {
            out.push(num / den);
        }
    }
    Ok(out)
}

/// Build a normalized 2D Gaussian kernel (size x size).
fn gaussian_kernel(sigma: f32, size: usize) -> Vec<f32> {
    let mut kernel = Vec::with_capacity(size * size);
    let r = (size / 2) as i32;
    let mut sum = 0.0f32;
    for y in -r..=r {
        for x in -r..=r {
            let exponent = -((x * x + y * y) as f32) / (2.0 * sigma * sigma);
            let v = exponent.exp();
            kernel.push(v);
            sum += v;
        }
    }
    for v in &mut kernel {
        *v /= sum;
    }
    kernel
}

/// Convolve an ImageData buffer with the given kernel.
fn convolve(input: &ImageData, kernel: &[f32], ksize: usize) -> Vec<f32> {
    convolve_vec(&input.data, input.width, input.height, kernel, ksize)
}

/// Generic 2D convolution for flattened buffers (clamped borders).
fn convolve_vec(
    input: &[f32],
    width: u32,
    height: u32,
    kernel: &[f32],
    ksize: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; (width * height) as usize];
    let r = (ksize / 2) as i32;
    let w = width as i32;
    let h = height as i32;
    let row_len = width as usize;
    out.par_chunks_mut(row_len)
        .enumerate()
        .for_each(|(y, row)| {
            let y = y as i32;
            for x in 0..w {
                let mut acc = 0.0f32;
                for ky in -r..=r {
                    for kx in -r..=r {
                        let iy = (y + ky).clamp(0, h - 1);
                        let ix = (x + kx).clamp(0, w - 1);
                        let input_idx = (iy * w + ix) as usize;
                        let kidx = ((ky + r) as usize) * ksize + (kx + r) as usize;
                        acc += input[input_idx] * kernel[kidx];
                    }
                }
                row[x as usize] = acc;
            }
        });
    out
}

/// Compute a quantile (0..1) using a full sort.
/// Julia reference: `quantile(vec(sm), q)`.
fn quantile(values: &mut [f32], q: f32) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = values.len() as f32;
    let pos = q.clamp(0.0, 1.0) * (n - 1.0);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        values[lo]
    } else {
        let frac = pos - (lo as f32);
        values[lo] * (1.0 - frac) + values[hi] * frac
    }
}

/// Find low-SSIM pixel clusters between two images using DBSCAN.
/// Julia reference: `ssim_clusters(X, Y, q, ϵ, min_n)`.
fn ssim_clusters(
    x: &ImageData,
    y: &ImageData,
    quantile_q: f32,
    eps: f32,
    min_neighbors: usize,
) -> Result<Vec<Vec<(usize, usize)>>> {
    let sm = ssim_map(x, y)?;
    let mut values = sm.clone();
    let qv = quantile(&mut values, quantile_q);

    let mut points = Vec::new();
    for row in 0..x.height as usize {
        for col in 0..x.width as usize {
            let idx = row * x.width as usize + col;
            if sm[idx] < qv {
                points.push((row, col));
            }
        }
    }

    if points.is_empty() {
        return Ok(Vec::new());
    }

    let clusters = dbscan(&points, eps, min_neighbors);
    Ok(clusters)
}

/// Minimal DBSCAN on 2D points; returns clusters of core points.
fn dbscan(points: &[(usize, usize)], eps: f32, min_neighbors: usize) -> Vec<Vec<(usize, usize)>> {
    let eps2 = eps * eps;
    let n = points.len();
    let mut labels = vec![0i32; n];
    let mut core = vec![false; n];
    let mut cluster_id = 0i32;

    for i in 0..n {
        if labels[i] != 0 {
            continue;
        }
        let neighbors = region_query(points, i, eps2);
        if neighbors.len() < min_neighbors {
            labels[i] = -1;
            continue;
        }
        cluster_id += 1;
        labels[i] = cluster_id;
        core[i] = true;
        let mut queue = VecDeque::from(neighbors);
        let mut seen: HashSet<usize> = queue.iter().copied().collect();
        while let Some(p) = queue.pop_front() {
            if labels[p] == -1 {
                labels[p] = cluster_id;
            }
            if labels[p] != 0 {
                continue;
            }
            labels[p] = cluster_id;
            let neighbors_p = region_query(points, p, eps2);
            if neighbors_p.len() >= min_neighbors {
                core[p] = true;
                for n_idx in neighbors_p {
                    if seen.insert(n_idx) {
                        queue.push_back(n_idx);
                    }
                }
            }
        }
    }

    let mut clusters: Vec<Vec<(usize, usize)>> = Vec::new();
    for cid in 1..=cluster_id {
        let mut cluster = Vec::new();
        for i in 0..n {
            if labels[i] == cid && core[i] {
                cluster.push(points[i]);
            }
        }
        if !cluster.is_empty() {
            clusters.push(cluster);
        }
    }
    clusters
}

/// Gather neighbor indices within `eps` distance.
fn region_query(points: &[(usize, usize)], idx: usize, eps2: f32) -> Vec<usize> {
    let (y0, x0) = points[idx];
    let mut neighbors = Vec::new();
    for (i, &(y, x)) in points.iter().enumerate() {
        let dy = y as f32 - y0 as f32;
        let dx = x as f32 - x0 as f32;
        if dy * dy + dx * dx <= eps2 {
            neighbors.push(i);
        }
    }
    neighbors
}

/// Compute cluster centers (rounded mean of pixel coordinates).
/// Julia reference: `ssim_cluster_centers(ci)`.
fn ssim_cluster_centers(clusters: &[Vec<(usize, usize)>]) -> Vec<[i32; 2]> {
    let mut centers = Vec::new();
    for cluster in clusters {
        if cluster.is_empty() {
            continue;
        }
        let mut sum_y = 0f32;
        let mut sum_x = 0f32;
        for &(y, x) in cluster {
            sum_y += y as f32;
            sum_x += x as f32;
        }
        let n = cluster.len() as f32;
        let cy = (sum_y / n).round() as i32;
        let cx = (sum_x / n).round() as i32;
        centers.push([cy, cx]);
    }
    centers
}

/// Build a binary mask for clusters (true = in cluster).
/// Julia reference: `q_image(ci)`.
fn q_image(
    clusters: &[Vec<(usize, usize)>],
    width: u32,
    height: u32,
) -> Vec<bool> {
    let mut mask = vec![false; (width * height) as usize];
    for cluster in clusters {
        for &(row, col) in cluster {
            if row < height as usize && col < width as usize {
                mask[row * width as usize + col] = true;
            }
        }
    }
    mask
}

/// Create a 3-panel video (prev image, cluster mask, next image) using ffmpeg.
/// Julia reference: `make_video(dX, ssim_i, ssim_c, sname)`.
fn make_video(
    images: &[ImageData],
    indices: &[usize],
    clusters: &[Vec<Vec<(usize, usize)>>],
    output_path: &Path,
) -> Result<()> {
    let save_dir = output_path
        .parent()
        .context("missing output directory")?;
    let frames_dir = unique_frames_dir(save_dir)?;
    fs::create_dir_all(&frames_dir)
        .with_context(|| format!("failed to create {}", frames_dir.display()))?;

    let width = images[0].width;
    let height = images[0].height;
    let total_width = width * 3;
    let pb = progress_bar(images.len().saturating_sub(1));

    for i in 0..(images.len() - 1) {
        let mut frame = RgbImage::new(total_width, height);
        let q_mask = q_image(&clusters[i], width, height);

        blit_grayscale(&images[i], &mut frame, 0);
        blit_mask(&q_mask, width, height, &mut frame, width);
        blit_grayscale(&images[i + 1], &mut frame, width * 2);

        let frame_name = format!("frame_{:04}.png", i + 1);
        let frame_path = frames_dir.join(frame_name);
        frame
            .save(&frame_path)
            .with_context(|| format!("failed to save {}", frame_path.display()))?;
        pb.inc(1);
    }
    pb.finish_and_clear();

    let status = Command::new("ffmpeg")
        .arg("-y")
        .arg("-loglevel")
        .arg("error")
        .arg("-framerate")
        .arg("5")
        .arg("-i")
        .arg(frames_dir.join("frame_%04d.png"))
        .arg("-c:v")
        .arg("libx264")
        .arg("-pix_fmt")
        .arg("yuv420p")
        .arg(output_path)
        .status();

    match status {
        Ok(status) if status.success() => {}
        Ok(status) => bail!("ffmpeg failed with status {}", status),
        Err(err) => bail!("failed to run ffmpeg: {}", err),
    }

    let _ = fs::remove_dir_all(&frames_dir);
    println!("Rendered video for indices {:?}", indices.iter().map(|i| i + 1).collect::<Vec<_>>());
    Ok(())
}

/// Create a temporary frames directory inside save_dir.
fn unique_frames_dir(base: &Path) -> Result<PathBuf> {
    let pid = std::process::id();
    for i in 0..100 {
        let name = format!("frames_tmp_{}_{}", pid, i);
        let candidate = base.join(name);
        if !candidate.exists() {
            return Ok(candidate);
        }
    }
    bail!("failed to create a unique frames directory in {}", base.display());
}

/// Render a grayscale image into the RGB frame at x_offset.
fn blit_grayscale(source: &ImageData, target: &mut RgbImage, x_offset: u32) {
    for y in 0..source.height {
        for x in 0..source.width {
            let idx = (y * source.width + x) as usize;
            let v = (source.data[idx].clamp(0.0, 1.0) * 255.0) as u8;
            target.put_pixel(x + x_offset, y, Rgb([v, v, v]));
        }
    }
}

/// Render a boolean mask as black/white into the RGB frame at x_offset.
fn blit_mask(mask: &[bool], width: u32, height: u32, target: &mut RgbImage, x_offset: u32) {
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) as usize;
            let v = if mask[idx] { 255 } else { 0 };
            target.put_pixel(x + x_offset, y, Rgb([v, v, v]));
        }
    }
}

/// Configure a standard progress bar for long loops.
fn progress_bar(len: usize) -> ProgressBar {
    let pb = ProgressBar::new(len as u64);
    pb.set_style(
        ProgressStyle::with_template("[{elapsed_precise}] {bar:40.cyan/blue} {pos}/{len}")
            .unwrap()
            .progress_chars("##-"),
    );
    pb
}
