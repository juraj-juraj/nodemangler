//! Merges differently exposed photos into light, after Debevec and Malik,
//! "Recovering High Dynamic Range Radiance Maps from Photographs" (1997).

use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::merge::{exposures_of, for_colours, Reader, LINEAR};
use super::response::{camera_curve, complete, Curve, Observations};
use super::{photos_input, report_output, same_size_photos};
use crate::convert_inputs;
use crate::float_image::FloatImage;
use crate::get_id;
use crate::input::{Input, InputSettings};
use crate::node_settings::NodeSettings;
use crate::operations::{image_output, OperationError, OperationResponse, OutputResponse};
use crate::output::Output;
use crate::photos::Photo;
use crate::value::Value;

pub const PHOTOS: usize = 0;
pub const SMOOTHNESS: usize = 1;

/// Operation that merges a list of aligned photos into one image of light.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpImagePhotosMergeDebevec {}

impl OpImagePhotosMergeDebevec {
    pub fn settings() -> NodeSettings {
        NodeSettings {
            name: "merge debevec".to_string(),
            description: "Merges aligned photos of different exposure into one HDR image (Debevec and Malik).".to_string(),
            help: "Recovers the light that reached the camera from photos of different exposure, after Debevec and Malik (1997). Align the photos first.\n\nThe camera's tone curve is found by solving one system of equations: every spot must stand for the same light in all photos, and the curve must be smooth. `smoothness` sets how much the second part counts. Then the logarithm of the light is averaged over the photos, where a value counts most in the middle of the range and not at all at black and white. For camera raw files the curve is known and not measured.\n\nCompared with the \"hdr\" method of 'merge robertson': every photo has the same say here, so noise from short exposures and glare from long ones show more, and nothing is ignored when photos contradict each other. The curve is one for all colours, while the paper solves each colour on its own, because three curves with separate errors would tint the greys.\n\nThe result is linear light: 1.0 is what a photo of medium exposure shows as white. Put 'tone map' behind it, with its `linear light` option switched on. With only one exposure there is no more range to gain, and the photos are just averaged. If there are several photos of each exposure, 'sigma stack' in front cleans them up first.".to_string(),
        }
    }

    pub fn create_inputs() -> Vec<Input> {
        vec![
            photos_input().with_description("Aligned photos of different exposure, all the same size."),
            Input::new(
                "smoothness".to_string(),
                Value::Decimal(10.0),
                Some(InputSettings::Slider { range: (1.0, 100.0), step_by: Some(1.0), clamp_to_range: true }),
                None,
            )
            .with_description("How smooth the camera's tone curve has to be (lambda in the paper). Raise it if the report or the picture suggests a bumpy curve, lower it if the curve has a real bend."),
        ]
    }

    pub fn create_outputs() -> Vec<Output> {
        vec![
            image_output("output").with_description("The merged image, as linear light."),
            report_output("The exposures that were merged and where the tone curve came from."),
        ]
    }

    pub async fn run(inputs: &mut [Input]) -> Result<OperationResponse, OperationError> {
        let start = Instant::now();
        convert_inputs! { inputs;
            Photos(list) = PHOTOS,
            Decimal(smoothness) = SMOOTHNESS,
        }
        let photos = same_size_photos(&list, PHOTOS)?;
        let (exposures, mut report) = exposures_of(photos);
        let lambda = f64::from(smoothness).clamp(1.0, 100.0);
        let (curve, origin) = camera_curve(photos, &exposures, |seen| solve(seen, lambda));
        let mut image = light(photos, &exposures, &curve);
        let white = curve.light(1.0);
        for_colours(&mut image, |v| v / white);
        report += &format!("\ntone curve: {origin}{LINEAR}");
        Ok(OperationResponse {
            time: start.elapsed(),
            responses: vec![
                OutputResponse { value: Value::Image { data: Arc::new(image), change_id: get_id() } },
                OutputResponse { value: Value::Text(report) },
            ],
        })
    }
}

/// The paper's weight of a value (0-1): a triangle, 1 in the middle and 0 at
/// both ends.
fn hat(value: f32) -> f32 {
    1.0 - (2.0 * value - 1.0).abs()
}

/// Light at every pixel: `ln E = sum(w (g(Z) - ln t)) / sum(w)`, with `g` the
/// logarithm of the light a value stands for and `t` the exposure.
fn light(photos: &[Photo], exposures: &[f64], curve: &Curve) -> FloatImage {
    let reader = Reader::new(photos, exposures, curve, hat);
    let (width, height) = photos[0].dimensions();
    let mut out = FloatImage::new(width, height, reader.channels as u32);
    let stride = width as usize * reader.channels;
    out.as_raw_mut().par_chunks_mut(stride).enumerate().for_each(|(y, row)| {
        let mut top = vec![0.0f32; stride];
        let mut bottom = vec![0.0f32; stride];
        for (p, t) in exposures.iter().enumerate() {
            let log_t = t.ln() as f32;
            reader.row(p, y, |i, _, light, weight| {
                // Black has no weight, and no logarithm either.
                if weight > 0.0 && light > 0.0 {
                    top[i] += weight * (light.ln() - log_t);
                    bottom[i] += weight;
                }
            });
        }
        reader.finish(y, row, |i| (bottom[i] > 0.0).then(|| (top[i] / bottom[i]).exp()));
    });
    out
}

const LEVELS: usize = 256;
/// The paper's `smoothness` depends on how many spots are used. As many spots
/// as there are count together like this many, so that it does not.
const SPOTS: f64 = 100.0;

/// Finds `g`, the logarithm of the light each level stands for, by minimising
///
/// `sum (w(Z) (g(Z) - ln E - ln t))^2 + lambda^2 sum (w(z) g''(z))^2`
///
/// over `g` and the light `E` of every spot, with `g(128) = 0`. The paper
/// solves for all of them at once and can afford only some 50 spots. But for a
/// given `g` the best `ln E` of a spot is a weighted mean. Putting that in
/// leaves 256 unknowns, however many spots there are.
fn solve(seen: &Observations, lambda: f64) -> Option<Vec<f32>> {
    let mut a = vec![0.0f64; LEVELS * LEVELS];
    let mut b = vec![0.0f64; LEVELS];
    let share = SPOTS / seen.levels.len().max(1) as f64;
    let mut known = vec![false; LEVELS];
    for spot in &seen.levels {
        // The mean level of a spot lies between two whole ones:
        // g(level) = (1 - part) g(low) + part g(low + 1).
        let mut total = 0.0;
        let mut mean_t = 0.0;
        let mut mean_g: Vec<(usize, f64)> = Vec::with_capacity(2 * spot.len());
        for ((level, t), n) in spot.iter().zip(&seen.exposures).zip(&seen.photos) {
            if level.is_nan() {
                continue;
            }
            let w = share * n * f64::from(hat(level / 255.0)).powi(2);
            let low = (*level as usize).min(LEVELS - 2);
            let part = f64::from(*level) - low as f64;
            let row = [(low, 1.0 - part), (low + 1, part)];
            for (i, x) in row {
                known[i] |= x > 0.0;
                b[i] += w * x * t.ln();
                for (j, y) in row {
                    a[i * LEVELS + j] += w * x * y;
                }
                mean_g.push((i, w * x));
            }
            total += w;
            mean_t += w * t.ln();
        }
        if total <= 0.0 {
            continue;
        }
        for &(i, x) in &mean_g {
            b[i] -= x * mean_t / total;
            for &(j, y) in &mean_g {
                a[i * LEVELS + j] -= x * y / total;
            }
        }
    }
    for z in 1..LEVELS - 1 {
        let w = (lambda * f64::from(hat(z as f32 / 255.0))).powi(2);
        let row = [(z - 1, 1.0), (z, -2.0), (z + 1, 1.0)];
        for (i, x) in row {
            for (j, y) in row {
                a[i * LEVELS + j] += w * x * y;
            }
        }
    }
    // g(128) = 0. Only differences of g count above, so this costs nothing.
    a[128 * LEVELS + 128] += SPOTS;

    let g = solve_symmetric(a, b)?;
    let (first, last) = (known.iter().position(|k| *k)?, known.iter().rposition(|k| *k)?);
    let known: Vec<bool> = (0..LEVELS).map(|z| (first..=last).contains(&z)).collect();
    // The paper hopes that the curve rises; `complete` sees to it.
    complete(&g.iter().map(|v| v.exp() as f32).collect::<Vec<_>>(), &known)
}

/// Solves `a x = b` for a symmetric positive definite `a` (Cholesky). `None` if
/// it is not, which means that the photos leave the curve open.
fn solve_symmetric(mut a: Vec<f64>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    // a = l * transposed l, with l written over the lower half of a.
    for j in 0..n {
        for i in j..n {
            let sum: f64 = (0..j).map(|k| a[i * n + k] * a[j * n + k]).sum();
            let rest = a[i * n + j] - sum;
            if i == j {
                if !(rest > 1e-12) {
                    return None;
                }
                a[j * n + j] = rest.sqrt();
            } else {
                a[i * n + j] = rest / a[j * n + j];
            }
        }
    }
    for i in 0..n {
        let sum: f64 = (0..i).map(|k| a[i * n + k] * b[k]).sum();
        b[i] = (b[i] - sum) / a[i * n + i];
    }
    for i in (0..n).rev() {
        let sum: f64 = (i + 1..n).map(|k| a[k * n + i] * b[k]).sum();
        b[i] = (b[i] - sum) / a[i * n + i];
    }
    Some(b)
}

#[cfg(test)]
#[path = "debevec_tests.rs"]
mod tests;
