//! Tone mapping that looks at the whole picture, used by the `tone map` node.
//!
//! The simple operators turn each value into another by a fixed curve. These
//! three first look at the image: two treat a pixel according to its
//! surroundings (local), one builds its curve from the histogram (global). All
//! work on the logarithm of the luminance, where equal steps are equal ratios
//! of light, and put the original colours back at the end.
//!
//! Written from the papers:
//!
//! - Paris, Hasinoff, Kautz: "Local Laplacian Filters", SIGGRAPH 2011, computed
//!   the fast way of Aubry et al., "Fast Local Laplacian Filters", 2014.
//! - Gastal, Oliveira: "Domain Transform for Edge-Aware Image and Video
//!   Processing", SIGGRAPH 2011, as the smoothing step of Durand, Dorsey: "Fast
//!   Bilateral Filtering for the Display of High-Dynamic-Range Images", 2002.
//! - Ward Larson, Rushmeier, Piatko: "A Visibility Matching Tone Reproduction
//!   Operator for High Dynamic Range Scenes", 1997 (the histogram adjustment
//!   with a linear ceiling).

use rayon::prelude::*;

use crate::float_image::FloatImage;
use crate::luma;
use crate::math::smoothstep;
use crate::operations::scale_to_resolution;

/// Ratio of brightness above which a difference counts as an edge of the scene
/// and not as detail on a surface: 2.5 to 1, the paper's choice.
const EDGE_RATIO: f32 = 2.5;
/// Darkest light considered, relative to the brightest. Below it there is only
/// noise, whose logarithm would stretch the range without end.
const DARKEST: f32 = 1.0 / 65536.0;

/// The three operators.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Method {
    LocalLaplacian,
    DomainTransform,
    Histogram,
}

#[derive(Debug, Clone, Copy)]
pub struct Settings {
    pub method: Method,
    /// Strength of fine contrast; 1 leaves it as it is.
    pub detail: f32,
    /// How much of the large differences to remove, 0-1.
    pub compression: f32,
    /// Stops between the darkest and the brightest part of the result.
    pub range: f32,
    /// Applied to the result, whose brightness no longer depends on the input.
    pub gain: f32,
}

/// One number per pixel.
#[derive(Clone)]
struct Grid {
    width: usize,
    height: usize,
    data: Vec<f32>,
}

/// Compresses linear light into 0-1, still linear. Alpha is untouched.
pub fn apply(image: &mut FloatImage, settings: &Settings) {
    let channels = image.channels() as usize;
    let colours = if channels == 2 || channels == 4 { channels - 1 } else { channels };
    let (width, height) = (image.width() as usize, image.height() as usize);
    if width == 0 || height == 0 {
        return;
    }
    let light: Vec<f32> = image.par_pixels().map(|px| luma::rec709_px(&px[..colours]).max(0.0)).collect();
    let brightest = light.par_iter().copied().reduce(|| 0.0, f32::max);
    if brightest <= 0.0 || !brightest.is_finite() {
        return;
    }
    let floor = brightest * DARKEST;
    let grid = Grid { width, height, data: light.par_iter().map(|l| l.max(floor).ln()).collect() };

    let target = settings.range.max(0.1) * std::f32::consts::LN_2;
    let mapped = match settings.method {
        Method::LocalLaplacian => {
            fit(local_laplacian(&grid, settings.detail, 1.0 - settings.compression), width, target)
        }
        Method::DomainTransform => {
            fit(domain_transform(&grid, settings.detail, 1.0 - settings.compression), width, target)
        }
        Method::Histogram => histogram(&grid, target),
    };
    image.par_pixels_mut().zip(mapped).zip(light).for_each(|((px, log), light)| {
        // Scaling all colours alike keeps hue and saturation. Dividing by the
        // floored light keeps near-black noise from being pulled up.
        let scale = log.exp() * settings.gain / light.max(floor);
        for v in &mut px[..colours] {
            *v = (v.max(0.0) * scale).clamp(0.0, 1.0);
        }
    });
}

/// Moves the brightest part to 1 (0 as a logarithm) and squeezes the rest until
/// the darkest is `target` below it. A picture with less contrast than that is
/// not stretched.
fn fit(mut log: Vec<f32>, width: usize, target: f32) -> Vec<f32> {
    let (low, high) = ends(&log, width);
    let scale = (target / (high - low).max(1e-6)).min(1.0);
    log.par_iter_mut().for_each(|v| *v = (*v - high) * scale);
    log
}

/// The darkest and brightest values, ignoring extremes. Small blocks are
/// averaged so that single noisy pixels do not count.
///
/// The paper ignores half a percent on both sides. On the bright side that
/// would burn out a Moon, which can cover less of the photo than that.
fn ends(log: &[f32], width: usize) -> (f32, f32) {
    const BLOCK: usize = 4;
    let height = log.len() / width;
    let block = if width.min(height) >= 64 { BLOCK } else { 1 };
    // Every block of a small picture, a spread-out selection of a large one.
    let skip = ((log.len() / (block * block)) as f64 / 200_000.0).sqrt().ceil().max(1.0) as usize;
    let mut means: Vec<f32> = (0..height / block)
        .into_par_iter()
        .step_by(skip)
        .flat_map_iter(|by| {
            (0..width / block).step_by(skip).map(move |bx| {
                let mut sum = 0.0;
                for y in by * block..(by + 1) * block {
                    sum += log[y * width + bx * block..][..block].iter().sum::<f32>();
                }
                sum / (block * block) as f32
            })
        })
        .collect();
    means.sort_by(f32::total_cmp);
    let at = |share: f64| means[((means.len() - 1) as f64 * share).round() as usize];
    (at(0.005), at(0.9995))
}

// --- Local Laplacian filter -------------------------------------------------

/// Treats differences up to [`EDGE_RATIO`] around each pixel as detail and
/// larger ones as edges, which are multiplied by `edges`.
///
/// Every coefficient of the result's Laplacian pyramid is taken from the
/// pyramid of an image remapped around that pixel's own brightness. Halos do
/// not appear because an edge is never smoothed. The exact method builds one
/// pyramid per pixel. Here they are built for evenly spaced brightnesses, and
/// each coefficient is interpolated between the two nearest.
fn local_laplacian(image: &Grid, detail: f32, edges: f32) -> Vec<f32> {
    let sigma = EDGE_RATIO.ln();
    let low = image.data.par_iter().copied().reduce(|| f32::INFINITY, f32::min);
    let high = image.data.par_iter().copied().reduce(|| f32::NEG_INFINITY, f32::max);
    let steps = (((high - low) / (sigma * 0.5)).ceil() as usize).max(1);
    let step = (high - low).max(1e-6) / steps as f32;

    let gaussian = gaussian_pyramid(image.clone());
    let coarsest = gaussian.len() - 1;
    let mut result: Vec<Grid> =
        gaussian.iter().map(|g| Grid { data: vec![0.0; g.data.len()], ..*g }).collect();
    // The coarsest level has no neighbourhood left; only its overall contrast
    // is compressed, around the middle of the range.
    let middle = (low + high) / 2.0;
    result[coarsest].data =
        gaussian[coarsest].data.iter().map(|v| middle + (v - middle) * edges.max(0.0)).collect();

    // exponent < 1 strengthens small differences, > 1 weakens them
    let exponent = 1.0 / detail.max(0.05);
    // Differences this small are noise and stay as they are.
    let noise = (0.01 * (high - low), 0.02 * (high - low));
    for k in 0..=steps {
        let centre = low + step * k as f32;
        let remap = |v: f32| {
            let d = v - centre;
            let size = d.abs();
            let new = if size > sigma {
                (size - sigma) * edges + sigma
            } else if exponent == 1.0 {
                size
            } else {
                let changed = sigma * (size / sigma).powf(exponent);
                if exponent < 1.0 {
                    let t = smoothstep(noise.0, noise.1, size);
                    t * changed + (1.0 - t) * size
                } else {
                    changed
                }
            };
            centre + new.copysign(d)
        };
        let remapped = Grid { data: image.data.par_iter().map(|v| remap(*v)).collect(), ..*image };
        let levels = gaussian_pyramid(remapped);
        for l in 0..coarsest {
            let up = enlarged(&levels[l + 1], levels[l].width, levels[l].height);
            result[l]
                .data
                .par_iter_mut()
                .zip(&gaussian[l].data)
                .zip(levels[l].data.par_iter().zip(&up.data))
                .for_each(|((out, g), (fine, coarse))| {
                    let weight = 1.0 - ((g - centre) / step).abs();
                    if weight > 0.0 {
                        *out += weight * (fine - coarse);
                    }
                });
        }
    }
    // Put the pyramid back together.
    let mut sum = result.pop().expect("a pyramid has at least one level");
    while let Some(level) = result.pop() {
        let mut up = enlarged(&sum, level.width, level.height);
        up.data.par_iter_mut().zip(level.data).for_each(|(v, l)| *v += l);
        sum = up;
    }
    sum.data
}

/// Binomial weights of Burt and Adelson's pyramid.
const KERNEL: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];

fn gaussian_pyramid(image: Grid) -> Vec<Grid> {
    let mut levels = vec![image];
    while let Some(last) = levels.last().filter(|g| g.width > 1 || g.height > 1) {
        let next = reduced(last);
        levels.push(next);
    }
    levels
}

/// Index `i + offset - 2`, kept inside `0..len`.
fn neighbour(i: usize, offset: usize, len: usize) -> usize {
    (i + offset).saturating_sub(2).min(len - 1)
}

/// Blurs and drops every second row and column.
fn reduced(image: &Grid) -> Grid {
    let (w, h) = (image.width, image.height);
    let (width, height) = (w.div_ceil(2), h.div_ceil(2));
    let mut data = vec![0.0f32; width * height];
    data.par_chunks_mut(width).enumerate().for_each(|(y, out)| {
        let mut line = vec![0.0f32; w];
        for (k, weight) in KERNEL.iter().enumerate() {
            let from = &image.data[neighbour(2 * y, k, h) * w..][..w];
            line.iter_mut().zip(from).for_each(|(a, b)| *a += weight * b);
        }
        for (x, v) in out.iter_mut().enumerate() {
            let centre = 2 * x;
            *v = if centre >= 2 && centre + 2 < w {
                let p = &line[centre - 2..centre + 3];
                KERNEL[0] * (p[0] + p[4]) + KERNEL[1] * (p[1] + p[3]) + KERNEL[2] * p[2]
            } else {
                KERNEL.iter().enumerate().map(|(k, weight)| weight * line[neighbour(centre, k, w)]).sum()
            };
        }
    });
    Grid { width, height, data }
}

/// Brings a level back to the size of the one above it.
///
/// The same kernel, applied to the known pixels with zeros between them: an
/// even position sees weights 1-6-1, an odd one 4-4.
fn enlarged(image: &Grid, width: usize, height: usize) -> Grid {
    let (w, h) = (image.width, image.height);
    let taps = |i: usize, len: usize| {
        let j = i / 2;
        if i % 2 == 0 {
            [(j.saturating_sub(1), 0.125), (j, 0.75), ((j + 1).min(len - 1), 0.125)]
        } else {
            [(j, 0.5), ((j + 1).min(len - 1), 0.5), (j, 0.0)]
        }
    };
    let mut data = vec![0.0f32; width * height];
    data.par_chunks_mut(width).enumerate().for_each(|(y, out)| {
        let mut line = vec![0.0f32; w];
        for (row, weight) in taps(y, h) {
            let from = &image.data[row * w..][..w];
            line.iter_mut().zip(from).for_each(|(a, b)| *a += weight * b);
        }
        for (x, v) in out.iter_mut().enumerate() {
            *v = taps(x, w).iter().map(|(i, weight)| weight * line[*i]).sum();
        }
    });
    Grid { width, height, data }
}

// --- Domain transform -------------------------------------------------------

/// Splits the image into a smooth base with sharp edges and the detail on top,
/// and multiplies the base by `edges` and the rest by `detail`.
fn domain_transform(image: &Grid, detail: f32, edges: f32) -> Vec<f32> {
    // The coarsest layer of the paper's tone mapping example.
    const SMOOTHING: f32 = 100.0;
    const EDGE: f32 = 1.34;
    let smoothing = scale_to_resolution(SMOOTHING, image.width as u32, image.height as u32).max(1.0);
    let base = smoothed(image, smoothing, EDGE);
    let mean = (base.par_iter().map(|v| f64::from(*v)).sum::<f64>() / base.len() as f64) as f32;
    base.par_iter()
        .zip(&image.data)
        .map(|(base, v)| mean + (base - mean) * edges + (v - base) * detail)
        .collect()
}

/// The paper's recursive edge-preserving filter.
///
/// Walking along a row, each pixel mixes with the result so far. The mixing
/// drops with the distance between neighbours, where a step in brightness
/// counts as extra distance; so smoothing stops at edges. Rows and columns are
/// done alternately, each time with a smaller reach, to hide the direction.
fn smoothed(image: &Grid, smoothing: f32, edge: f32) -> Vec<f32> {
    const ROUNDS: i32 = 3;
    let (w, h) = (image.width, image.height);
    let distance = |line: &[f32], out: &mut [f32]| {
        out[0] = 0.0;
        for x in 1..line.len() {
            out[x] = 1.0 + smoothing / edge * (line[x] - line[x - 1]).abs();
        }
    };
    let mut across = vec![0.0f32; w * h];
    across.par_chunks_mut(w).zip(image.data.par_chunks(w)).for_each(|(d, line)| distance(line, d));
    let mut down = vec![0.0f32; w * h];
    down.par_chunks_mut(h).zip(transposed(&image.data, w).par_chunks(h)).for_each(|(d, line)| distance(line, d));

    let mut data = image.data.clone();
    for round in 0..ROUNDS {
        // Reaches that add up to the requested one (equation 14).
        let reach = smoothing * 3f32.sqrt() * 2f32.powi(ROUNDS - round - 1) / (4f32.powi(ROUNDS) - 1.0).sqrt();
        // `a^d` with a = exp(-sqrt(2) / reach)
        let rate = -std::f32::consts::SQRT_2 / reach;
        walk(&mut data, &across, w, rate);
        let mut turned = transposed(&data, w);
        walk(&mut turned, &down, h, rate);
        data = transposed(&turned, h);
    }
    data
}

/// Runs the filter along every row, forwards and back.
fn walk(data: &mut [f32], distance: &[f32], width: usize, rate: f32) {
    data.par_chunks_mut(width).zip(distance.par_chunks(width)).for_each(|(line, distance)| {
        let mix: Vec<f32> = distance.iter().map(|d| (d * rate).exp()).collect();
        for x in 1..width {
            line[x] += mix[x] * (line[x - 1] - line[x]);
        }
        for x in (1..width).rev() {
            line[x - 1] += mix[x] * (line[x] - line[x - 1]);
        }
    });
}

/// Swaps rows and columns. Works in blocks of rows to stay in the cache.
fn transposed(data: &[f32], width: usize) -> Vec<f32> {
    const BLOCK: usize = 32;
    let height = data.len() / width;
    let mut out = vec![0.0f32; data.len()];
    out.par_chunks_mut(height * BLOCK).enumerate().for_each(|(block, out)| {
        let first = block * BLOCK;
        for y0 in (0..height).step_by(BLOCK) {
            for (i, column) in out.chunks_mut(height).enumerate() {
                for y in y0..(y0 + BLOCK).min(height) {
                    column[y] = data[y * width + first + i];
                }
            }
        }
    });
    out
}

// --- Histogram adjustment ---------------------------------------------------

/// Gives brightnesses that fill much of the picture more of the display's
/// range, without ever raising contrast above that of the scene.
///
/// Returns logarithms from `-target` to 0.
fn histogram(image: &Grid, target: f32) -> Vec<f32> {
    const BINS: usize = 100;
    let (low, high) = ends(&image.data, image.width);
    if high - low <= target {
        // It fits as it is.
        return image.data.par_iter().map(|v| v - high).collect();
    }
    let width = (high - low) / BINS as f32;
    let mut bins = vec![0.0f64; BINS];
    // Averages of a small region stand for what the eye adapts to; the paper
    // uses about one degree of view.
    let mut adapted = image.clone();
    while adapted.width.max(adapted.height) > 256 {
        adapted = reduced(&adapted);
    }
    for v in &adapted.data {
        bins[(((v - low) / width).max(0.0) as usize).min(BINS - 1)] += 1.0;
    }
    // The slope of the curve is proportional to the count, so a limit on the
    // count is a limit on contrast. Cutting lowers the total and with it the
    // limit, hence the repetition.
    let tolerance = 0.025 * adapted.data.len() as f64;
    let mut total: f64 = bins.iter().sum();
    loop {
        let ceiling = total * f64::from(width / target);
        let mut cut = 0.0;
        for bin in &mut bins {
            if *bin > ceiling {
                cut += *bin - ceiling;
                *bin = ceiling;
            }
        }
        total = bins.iter().sum();
        if cut <= tolerance || total < tolerance {
            break;
        }
    }
    let mut below = Vec::with_capacity(BINS + 1);
    let mut sum = 0.0;
    below.push(0.0f32);
    for (i, bin) in bins.iter().enumerate() {
        sum += bin;
        // With next to nothing left after cutting, fall back to a straight line.
        below.push(if total < tolerance { (i + 1) as f32 / BINS as f32 } else { (sum / total) as f32 });
    }
    image
        .data
        .par_iter()
        .map(|v| {
            let at = ((v - low) / width).clamp(0.0, BINS as f32);
            let i = (at as usize).min(BINS - 1);
            let share = below[i] + (below[i + 1] - below[i]) * (at - i as f32);
            (share - 1.0) * target
        })
        .collect()
}

#[cfg(test)]
#[path = "local_tone_tests.rs"]
mod tests;
