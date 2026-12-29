//! The camera's tone curve, measured from photos of different exposure.
//!
//! A JPEG's numbers are not proportional to light: the camera applies a curve
//! that nobody publishes. Robertson, Borman and Stevenson ("Dynamic range
//! improvement through multiple exposures", 1999) recover it from the photos
//! themselves by alternating two steps:
//!
//! 1. With the current curve, work out the light at each point from all photos.
//! 2. With that light, work out which light each level stands for: the mean of
//!    exposure time x light over all pixels that have this level.
//!
//! Applied to single pixels, step 2 goes wrong in the shadows. Among pixels
//! that read 10 there are more brighter ones darkened by noise than the other
//! way around, and the curve comes out up to twice too high there. So photos of
//! equal exposure are averaged first, and small blocks are used, not pixels.

use rayon::prelude::*;

use super::{exposure_groups, SAME_EXPOSURE};
use crate::color::color_spaces::rgb_linear::{linear_to_nonlinear_srgb as linear_to_srgb, nonlinear_to_linear_rgb as srgb_to_linear};
use crate::photos::{Photo, Tone};

/// Edge of the averaged blocks, in pixels.
const BLOCK: u32 = 4;
/// Blocks used for each step of four levels, so that a black sky does not
/// outvote everything else.
const PER_STEP: usize = 400;
const MAX_ROUNDS: usize = 500;
/// Photos exposed this many times more or less than the reference are not used
/// for the curve if others remain. Little of them is neither black nor white.
const MAX_RATIO: f64 = 10.0;

/// Relates a photo's values (0-1) to light.
#[derive(Debug, Clone)]
pub enum Curve {
    Srgb,
    /// Light for each of the levels 0-255; rises throughout.
    Measured(Vec<f32>),
}

impl Curve {
    pub fn light(&self, value: f32) -> f32 {
        match self {
            Curve::Srgb => srgb_to_linear(value),
            Curve::Measured(levels) => read(levels, value * 255.0),
        }
    }

    /// The value at which the photo would have recorded `light`.
    pub fn value(&self, light: f32) -> f32 {
        match self {
            Curve::Srgb => linear_to_srgb(light.clamp(0.0, 1.0)),
            Curve::Measured(levels) => {
                let above = levels.partition_point(|l| *l < light);
                if above == 0 {
                    return 0.0;
                }
                if above >= levels.len() {
                    return 1.0;
                }
                let (low, high) = (levels[above - 1], levels[above]);
                (above as f32 - 1.0 + (light - low) / (high - low).max(1e-12)) / 255.0
            }
        }
    }
}

fn read(levels: &[f32], level: f32) -> f32 {
    let level = level.clamp(0.0, 255.0);
    let low = (level as usize).min(254);
    levels[low] + (levels[low + 1] - levels[low]) * (level - low as f32)
}

/// Values above this may already be cut off: JPEG compression spreads a white
/// area's 255 over the levels just below it.
const NEARLY_WHITE: f32 = 0.96;

/// How far a value (0-1) can be trusted: most in the middle, not at all at
/// black and near white, where light may have been cut off.
///
/// This is Robertson's Gaussian, lowered so that it ends at zero.
pub fn trust(value: f32) -> f32 {
    let middle = NEARLY_WHITE / 2.0;
    let from_middle = (value - middle) / middle;
    let end = (-4.0f32).exp();
    (((-4.0 * from_middle * from_middle).exp() - end) / (1.0 - end)).max(0.0)
}

/// Mean levels of the same blocks in every group of equally exposed photos.
pub struct Observations {
    pub exposures: Vec<f64>,
    /// How many photos each group has, counting those in a stacked one.
    pub photos: Vec<f64>,
    /// One entry per block and colour, holding its level (0-255) in each
    /// group. NaN where a photo was cut off at black or white.
    pub levels: Vec<Vec<f32>>,
}

/// The curve that all `photos` share, and where it came from, for the report.
///
/// `exposures` are relative to the reference photo. `solve` works the curve out
/// from what the photos show, or gives up if that is too little.
///
/// One curve serves all colours, because cameras apply it after white balance.
/// Three separate ones would each carry their own error and tint the greys.
pub fn camera_curve(
    photos: &[Photo],
    exposures: &[f64],
    solve: impl Fn(&Observations) -> Option<Vec<f32>>,
) -> (Curve, &'static str) {
    if photos.iter().all(|p| p.tone == Tone::Srgb) {
        return (Curve::Srgb, "sRGB, as the raw files were developed");
    }
    if exposure_groups((0..photos.len()).collect(), exposures).len() < 2 {
        return (Curve::Srgb, "sRGB assumed, measuring it takes photos of different exposure");
    }
    match observe(photos, exposures).and_then(|seen| solve(&seen)) {
        Some(levels) => (Curve::Measured(levels), "measured from the photos"),
        None => (Curve::Srgb, "sRGB assumed, the photos show too little of it to measure"),
    }
}

pub fn observe(photos: &[Photo], exposures: &[f64]) -> Option<Observations> {
    let mut order: Vec<usize> = (0..photos.len()).collect();
    let near: Vec<usize> =
        order.iter().copied().filter(|i| exposures[*i] < MAX_RATIO && exposures[*i] > 1.0 / MAX_RATIO).collect();
    let spread = |set: &[usize]| {
        let of = |pick: fn(f64, f64) -> f64, start: f64| set.iter().map(|i| exposures[*i]).fold(start, pick);
        of(f64::max, 0.0) / of(f64::min, f64::INFINITY)
    };
    if !near.is_empty() && spread(&near) >= SAME_EXPOSURE {
        order = near;
    }
    let groups = exposure_groups(order, exposures);
    if groups.len() < 2 {
        return None;
    }
    let (width, height) = photos[0].dimensions();
    let (columns, rows) = ((width / BLOCK) as usize, height / BLOCK);
    let colours = if photos[0].channels() < 3 { 1 } else { 3 };

    // blocks[group][row][column * colours + colour]
    let blocks: Vec<Vec<Vec<f32>>> = groups
        .iter()
        .map(|group| {
            (0..rows).into_par_iter().map(|row| block_row(photos, group, row, columns, colours)).collect()
        })
        .collect();

    // Sort the blocks by brightness and keep the same number of each step.
    let mut steps: Vec<Vec<(usize, usize)>> = vec![vec![]; 64];
    for row in 0..rows as usize {
        for i in 0..columns * colours {
            let seen: Vec<f32> = blocks.iter().map(|g| g[row][i]).filter(|v| !v.is_nan()).collect();
            // One exposure alone says nothing about the curve.
            if seen.len() >= 2 {
                let mean = seen.iter().sum::<f32>() / seen.len() as f32;
                steps[(mean / 4.0) as usize % 64].push((row, i));
            }
        }
    }
    let levels: Vec<Vec<f32>> = steps
        .iter()
        .flat_map(|step| step.iter().step_by((step.len() / PER_STEP).max(1)).take(PER_STEP))
        .map(|&(row, i)| blocks.iter().map(|g| g[row][i]).collect())
        .collect();
    Some(Observations {
        exposures: groups.iter().map(|g| g.iter().map(|i| exposures[*i]).sum::<f64>() / g.len() as f64).collect(),
        photos: groups.iter().map(|g| g.iter().map(|i| f64::from(photos[*i].frames)).sum()).collect(),
        levels,
    })
}

/// Mean level of each block of one row, over the photos in `group`. NaN if a
/// pixel is nearly white, or if the whole block is black.
///
/// Blocks across an edge are kept. A small bright subject on black has its dark
/// tones nowhere else.
fn block_row(photos: &[Photo], group: &[usize], row: u32, columns: usize, colours: usize) -> Vec<f32> {
    let mut sums = vec![0.0f32; columns * colours];
    for &p in group {
        let mut high = vec![0.0f32; columns * colours];
        let photo = &photos[p];
        let channels = photo.channels() as usize;
        for y in row * BLOCK..(row + 1) * BLOCK {
            let line = photo.row(y);
            for x in 0..columns * BLOCK as usize {
                for c in 0..colours {
                    let v = line.unit(x * channels + if channels < 3 { 0 } else { c }).clamp(0.0, 1.0);
                    let i = x / BLOCK as usize * colours + c;
                    sums[i] += v;
                    high[i] = high[i].max(v);
                }
            }
        }
        for (sum, high) in sums.iter_mut().zip(&high) {
            if *high <= 0.0 || *high >= NEARLY_WHITE {
                // Stays NaN through every later addition.
                *sum = f32::NAN;
            }
        }
    }
    let n = (group.len() as u32 * BLOCK * BLOCK) as f32;
    sums.iter().map(|s| s / n * 255.0).collect()
}

/// Robertson's two alternating steps.
pub fn solve(seen: &Observations) -> Option<Vec<f32>> {
    // The paper starts from a straight line. But photos one stop apart only
    // tell how the curve continues from one stop to the next, and within a stop
    // the shape of the start remains, as a ripple of up to 10 %. Every camera's
    // curve resembles sRGB, so starting there leaves next to nothing.
    let middle = srgb_to_linear(128.0 / 255.0);
    let mut curve: Vec<f32> = (0..256).map(|m| srgb_to_linear(m as f32 / 255.0) / middle).collect();
    let mut known: Vec<bool> = vec![];
    for _ in 0..MAX_ROUNDS {
        let mut moved = vec![0.0f64; 256];
        let mut count = vec![0.0f64; 256];
        for block in &seen.levels {
            let (mut top, mut bottom) = (0.0f64, 0.0f64);
            for ((level, t), n) in block.iter().zip(&seen.exposures).zip(&seen.photos) {
                if !level.is_nan() {
                    let w = f64::from(trust(level / 255.0)) * n;
                    top += w * t * f64::from(read(&curve, *level));
                    bottom += w * t * t;
                }
            }
            if bottom <= 0.0 {
                continue;
            }
            let light = top / bottom;
            for ((level, t), n) in block.iter().zip(&seen.exposures).zip(&seen.photos) {
                if !level.is_nan() {
                    // A block's level lies between two whole ones; both learn
                    // from it, the nearer one more.
                    let low = (*level as usize).min(254);
                    let part = f64::from(*level) - low as f64;
                    let error = t * light - f64::from(read(&curve, *level));
                    for (m, share) in [(low, 1.0 - part), (low + 1, part)] {
                        moved[m] += share * n * error;
                        count[m] += share * n;
                    }
                }
            }
        }
        known = count.iter().map(|c| *c >= 2.0).collect();
        let next: Vec<f32> = (0..256)
            .map(|m| if known[m] { curve[m] + (moved[m] / count[m]) as f32 } else { curve[m] })
            .collect();
        let next = complete(&next, &known)?;
        let change = next.iter().zip(&curve).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        curve = next;
        if change < 1e-5 {
            break;
        }
    }
    complete(&smooth(&curve), &known)
}

/// Fills in the levels that no block showed, makes the curve rise throughout
/// and scales it to 1 at the middle.
pub fn complete(curve: &[f32], known: &[bool]) -> Option<Vec<f32>> {
    let seen: Vec<usize> = (1..255).filter(|m| known[*m]).collect();
    let (first, last) = (*seen.first()?, *seen.last()?);
    // Too little of the range to call it a curve.
    if last - first < 48 {
        return None;
    }
    let srgb = |m: usize| srgb_to_linear(m as f32 / 255.0);
    let mut out = vec![0.0f32; 256];
    let mut highest = 0.0f32;
    for &m in &seen {
        highest = highest.max(curve[m]).max(1e-6);
        out[m] = highest;
    }
    for pair in seen.windows(2) {
        for m in pair[0] + 1..pair[1] {
            let part = (m - pair[0]) as f32 / (pair[1] - pair[0]) as f32;
            out[m] = out[pair[0]] + (out[pair[1]] - out[pair[0]]) * part;
        }
    }
    // Beyond what was seen, continue in the shape of the sRGB curve.
    for m in 0..first {
        out[m] = out[first] * srgb(m) / srgb(first);
    }
    for m in last + 1..256 {
        out[m] = out[last] * srgb(m) / srgb(last);
    }
    let middle = out[128];
    (middle > 0.0).then(|| out.iter().map(|v| v / middle).collect())
}

/// Evens out the random differences between neighbouring levels. Done on a
/// cube root, where the curve is nearly straight and so keeps its shape.
fn smooth(curve: &[f32]) -> Vec<f32> {
    let roots: Vec<f32> = curve.iter().map(|v| v.cbrt()).collect();
    (0..256usize)
        .map(|m| {
            // Fewer neighbours near the ends, so black and white stay put.
            let reach = 4.min(m).min(255 - m);
            let (mut sum, mut total) = (0.0, 0.0);
            for i in m - reach..=m + reach {
                let w = (reach + 1 - i.abs_diff(m)) as f32;
                sum += w * roots[i];
                total += w;
            }
            (sum / total).powi(3)
        })
        .collect()
}

#[cfg(test)]
#[path = "response_tests.rs"]
pub(super) mod tests;
