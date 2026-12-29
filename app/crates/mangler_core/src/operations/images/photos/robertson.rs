//! Merges aligned photos into one image, after Robertson, Borman and Stevenson,
//! "Dynamic range improvement through multiple exposures" (1999).

use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::merge::{exposures_of, for_colours, Reader, LINEAR};
use super::response::{camera_curve, solve, trust, Curve};
use super::{channel_count, dropdown, exposure_groups, photos_input, report_output, same_size_photos, source_channel};
use crate::convert_inputs;
use crate::float_image::FloatImage;
use crate::get_id;
use crate::input::Input;
use crate::node_settings::NodeSettings;
use crate::operations::{image_output, OperationError, OperationResponse, OutputResponse};
use crate::output::Output;
use crate::photos::Photo;
use crate::value::Value;

pub const PHOTOS: usize = 0;
pub const METHOD: usize = 1;

const HDR: &str = "hdr";
const AVERAGE: &str = "average";

/// Operation that merges a list of aligned photos into one float image.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpImagePhotosMergeRobertson {}

impl OpImagePhotosMergeRobertson {
    pub fn settings() -> NodeSettings {
        NodeSettings {
            name: "merge robertson".to_string(),
            description: "Merges aligned photos into one image, HDR (Robertson) or average.".to_string(),
            help: "Combines photos of the same scene into one 32-bit image with less noise and, if they were exposed differently, more range between dark and bright. Align the photos first.\n\n\"hdr\" recovers the light that reached the camera (Robertson, Borman and Stevenson 1999). The camera's tone curve is measured from the photos when they have at least two different exposures (best are three or more, one or two stops apart); otherwise, and for camera raw files, sRGB is assumed. The result is linear light: 1.0 is what a photo of medium exposure shows as white, and brighter parts go above it. It looks dark until you put 'tone map' behind it, with its `linear light` option switched on.\n\n\"average\" gives a picture that looks like the photos, only cleaner, and needs no tone mapping. With equal exposures it is the plain average. With different ones, the light is recovered as above and put back through the camera's own curve at medium exposure.\n\nExposure comes from the shutter time, ISO and aperture in the files. Where a much longer or shorter exposure contradicts the ones of medium exposure, it is ignored. Apart from that, anything that moved between the photos will look like a ghost; 'sigma stack' in front removes it if there are several photos of each exposure. 'merge debevec' does the same job with another method.".to_string(),
        }
    }

    pub fn create_inputs() -> Vec<Input> {
        vec![
            photos_input().with_description("Aligned photos, all the same size."),
            dropdown("method", &[HDR, AVERAGE], HDR)
                .with_description("\"hdr\" outputs linear light for tone mapping. \"average\" outputs a finished picture that looks like the photos."),
        ]
    }

    pub fn create_outputs() -> Vec<Output> {
        vec![
            image_output("output").with_description("The merged image."),
            report_output("The exposures that were merged and where the tone curve came from."),
        ]
    }

    pub async fn run(inputs: &mut [Input]) -> Result<OperationResponse, OperationError> {
        let start = Instant::now();
        convert_inputs! { inputs;
            Photos(list) = PHOTOS,
            Text(method) = METHOD,
        }
        let photos = same_size_photos(&list, PHOTOS)?;
        let (image, report) = merge(photos, method == AVERAGE);
        Ok(OperationResponse {
            time: start.elapsed(),
            responses: vec![
                OutputResponse { value: Value::Image { data: Arc::new(image), change_id: get_id() } },
                OutputResponse { value: Value::Text(report) },
            ],
        })
    }
}

fn merge(photos: &[Photo], average: bool) -> (FloatImage, String) {
    let (exposures, mut report) = exposures_of(photos);
    let equal = exposure_groups((0..photos.len()).collect(), &exposures).len() == 1;
    if average && equal {
        return (mean(photos), report);
    }
    let (curve, origin) = camera_curve(photos, &exposures, solve);
    report += &format!("\ntone curve: {origin}");
    let mut image = light(photos, &exposures, &curve);
    if average {
        for_colours(&mut image, |v| curve.value(v));
    } else {
        let white = curve.light(1.0);
        for_colours(&mut image, |v| v / white);
        report += LINEAR;
    }
    (image, report)
}

/// Plain average of the photos' values.
fn mean(photos: &[Photo]) -> FloatImage {
    let (width, height) = photos[0].dimensions();
    let channels = channel_count(photos);
    let mut out = FloatImage::new(width, height, channels as u32);
    let total: u32 = photos.iter().map(|p| p.frames).sum();
    out.as_raw_mut().par_chunks_mut(width as usize * channels).enumerate().for_each(|(y, row)| {
        for photo in photos {
            let line = photo.row(y as u32);
            let own = photo.channels() as usize;
            let share = photo.frames as f32 / total as f32;
            for c in 0..channels {
                let from = source_channel(photo, c, channels);
                for x in 0..width as usize {
                    row[x * channels + c] += share * from.map_or(1.0, |f| line.unit(x * own + f));
                }
            }
        }
    });
    out
}

/// Photos exposed up to this many times more or less than the reference are
/// the ones the others have to agree with.
const NEAR_REFERENCE: f64 = 2.5;
/// Error allowed in a value (0-1) before two photos count as contradicting.
const TOLERANCE: f32 = 0.03;

/// The light at every pixel, in units of the reference photo's exposure:
/// `sum(w t I) / sum(w t^2)`, with `I` the light its value stands for, `t` the
/// exposure and `w` the weight of the value.
///
/// Because of `t^2`, one badly fitting pixel of a photo exposed 100 times
/// longer would outweigh all others. So the light is first worked out from the
/// photos near the reference, and then again from all that agree with it.
fn light(photos: &[Photo], exposures: &[f64], curve: &Curve) -> FloatImage {
    // Where the curve is steep, one level more means much more light, and the
    // light read from it is that much less certain. This is what the authors'
    // later paper (2003) derives the weights from.
    let slope = |v: f32| (curve.light(v + 0.02) - curve.light(v - 0.02)).max(1e-9);
    let middle = slope(0.5);
    let reader = Reader::new(photos, exposures, curve, |v| trust(v) * (middle / slope(v)).min(1.0).powi(2));
    let (near, far): (Vec<usize>, Vec<usize>) =
        (0..photos.len()).partition(|p| (1.0 / NEAR_REFERENCE..=NEAR_REFERENCE).contains(&exposures[*p]));

    let (width, height) = photos[0].dimensions();
    let mut out = FloatImage::new(width, height, reader.channels as u32);
    let stride = width as usize * reader.channels;
    out.as_raw_mut().par_chunks_mut(stride).enumerate().for_each(|(y, row)| {
        let mut top = vec![0.0f32; stride];
        let mut bottom = vec![0.0f32; stride];
        for &p in &near {
            let t = exposures[p] as f32;
            reader.row(p, y, |i, _, light, weight| {
                top[i] += weight * t * light;
                bottom[i] += weight * t * t;
            });
        }
        if !far.is_empty() {
            // What the reference would show for this light, give or take.
            // `None` if the near photos could not tell.
            let expected: Vec<Option<(f32, f32)>> = top
                .iter()
                .zip(&bottom)
                .map(|(top, bottom)| {
                    (*bottom > 0.0).then(|| {
                        let value = curve.value(top / bottom);
                        (curve.light((value - TOLERANCE).max(0.0)), curve.light((value + TOLERANCE).min(1.0)))
                    })
                })
                .collect();
            for &p in &far {
                let t = exposures[p] as f32;
                reader.row(p, y, |i, value, light, weight| {
                    if weight <= 0.0 {
                        return;
                    }
                    let agreement = expected[i].map_or(1.0, |(low, high)| {
                        let below = curve.value(low * t) - value;
                        let above = value - curve.value(high * t);
                        (2.0 - below.max(above) / TOLERANCE).clamp(0.0, 1.0)
                    });
                    top[i] += agreement * weight * t * light;
                    bottom[i] += agreement * weight * t * t;
                });
            }
        }
        reader.finish(y, row, |i| (bottom[i] > 0.0).then(|| top[i] / bottom[i]));
    });
    out
}

#[cfg(test)]
#[path = "robertson_tests.rs"]
mod tests;
