//! Stacks photos of equal exposure and drops values that do not belong.

use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{
    channel_count, dropdown, exposure_groups, medium_exposures, photos_input, photos_output, report_output, same_size_photos,
    source_channel, times,
};
use crate::convert_inputs;
use crate::input::{Input, InputSettings};
use crate::node_settings::NodeSettings;
use crate::operations::{OperationError, OperationResponse, OutputResponse};
use crate::output::Output;
use crate::photos::exposure::relative_exposures;
use crate::photos::{Depth, Photo, PhotoList, Samples, Tone};
use crate::value::Value;

pub const PHOTOS: usize = 0;
pub const METHOD: usize = 1;
pub const SIGMA: usize = 2;
pub const SPREAD: usize = 3;
pub const ROUNDS: usize = 4;

const METHODS: [&str; 3] = ["sigma clipped mean", "sigma clipped median", "median"];
const SPREADS: [&str; 2] = ["standard deviation", "median deviation"];

/// Operation that turns the photos of each exposure into one cleaner photo.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpImagePhotosSigmaStack {}

impl OpImagePhotosSigmaStack {
    pub fn settings() -> NodeSettings {
        NodeSettings {
            name: "sigma stack".to_string(),
            description: "Stacks aligned photos of equal exposure into one, without outliers.".to_string(),
            help: "Removes noise by averaging, and leaves out whatever is in only a few of the photos: satellites, planes, hot pixels, people walking by. Align the photos first.\n\nMeant for many photos of the same exposure in which the noise is the problem, such as stars: the stack is not brighter, but it can be brightened much further before noise shows. For a series of different exposures with one or two photos each there is little to stack, and 'merge robertson' alone does as well.\n\nFor each pixel and colour, the values of all photos are compared with their median. Those further away than `sigma` times the usual spread are dropped, and the rest is averaged. \"sigma clipped median\" takes the median of the rest instead, and \"median\" that of all values; both remove less noise than the mean.\n\n`spread` decides what is usual. The \"standard deviation\" is the classic choice, but an outlier raises it and so protects itself: with 5 photos or fewer, a single outlier stays within about 2.5 of them, and hardly anything is dropped. The \"median deviation\" hardly notices outliers and works from 3 photos on. `rounds` repeats the clipping with what is left.\n\nPhotos of different exposure cannot be averaged, so each exposure gives one photo. For a single exposure the result is a list with one photo, which any image node accepts. For several, connect 'merge robertson' or 'merge debevec' behind it. The stacked photos have 16 bits, because an average is finer than the 8 bits it was made from.".to_string(),
        }
    }

    pub fn create_inputs() -> Vec<Input> {
        vec![
            photos_input().with_description("Aligned photos, all the same size."),
            dropdown("method", &METHODS, METHODS[0]).with_description("How the photos' values become one."),
            Input::new(
                "sigma".to_string(),
                Value::Decimal(2.5),
                Some(InputSettings::Slider { range: (0.5, 6.0), step_by: Some(0.1), clamp_to_range: true }),
                None,
            )
            .with_description("How far a value may be from the median, in multiples of the spread. Lower drops more. Not used by \"median\"."),
            dropdown("spread", &SPREADS, SPREADS[0])
                .with_description("What `sigma` multiplies. Choose \"median deviation\" when there are only a few photos of an exposure."),
            Input::new(
                "rounds".to_string(),
                Value::Integer(1),
                Some(InputSettings::Slider { range: (1.0, 10.0), step_by: Some(1.0), clamp_to_range: true }),
                None,
            )
            .with_description("How often the clipping is repeated with the values that are left. Stops early when nothing more is dropped."),
        ]
    }

    pub fn create_outputs() -> Vec<Output> {
        vec![
            photos_output().with_description("One 16-bit photo per exposure, shortest exposure first."),
            report_output("How many photos each exposure had and how much of them was dropped."),
        ]
    }

    pub async fn run(inputs: &mut [Input]) -> Result<OperationResponse, OperationError> {
        let start = Instant::now();
        convert_inputs! { inputs;
            Photos(list) = PHOTOS,
            Text(method) = METHOD,
            Decimal(sigma) = SIGMA,
            Text(spread) = SPREAD,
            Integer(rounds) = ROUNDS,
        }
        let photos = same_size_photos(&list, PHOTOS)?;
        let clip = Clip {
            sigma: sigma.max(0.0),
            by_median: spread == SPREADS[1],
            rounds: if method == METHODS[2] { 0 } else { rounds.clamp(1, 10) as usize },
            mean: method != METHODS[1] && method != METHODS[2],
        };
        let (stacked, report) = stack_all(photos, &clip);
        Ok(OperationResponse {
            time: start.elapsed(),
            responses: vec![
                OutputResponse { value: Value::Photos(Arc::new(PhotoList::new(stacked))) },
                OutputResponse { value: Value::Text(report) },
            ],
        })
    }
}

struct Clip {
    sigma: f32,
    /// Measure the spread by the median deviation, not the standard deviation.
    by_median: bool,
    /// 0 keeps every value.
    rounds: usize,
    /// Result is the mean of what is left, not its median.
    mean: bool,
}

/// The median deviation of normally distributed noise is this much smaller than
/// its standard deviation.
const TO_SIGMA: f32 = 1.4826;

impl Clip {
    /// Combines the values of one pixel, which must be sorted. `step` is the
    /// distance between two levels. Also returns how many values were dropped.
    ///
    /// What is kept lies around the median, so it is always one piece of the
    /// sorted values.
    fn combine(&self, values: &[f32], step: f32) -> (f32, usize) {
        let mut kept = values;
        for _ in 0..self.rounds {
            let middle = median(kept);
            let reach = self.sigma * if self.by_median { median_deviation(kept, middle).max(step / 2.0) } else { deviation(kept) };
            let from = kept.partition_point(|v| *v < middle - reach);
            let to = kept.partition_point(|v| *v <= middle + reach);
            if from >= to {
                // The median lies between two values, and both are too far.
                return (middle, values.len() - kept.len());
            }
            if to - from == kept.len() {
                break;
            }
            kept = &kept[from..to];
        }
        let value = if self.mean { mean(kept) } else { median(kept) };
        (value, values.len() - kept.len())
    }

    /// Whether one outlier among `n` otherwise equal values would be dropped.
    fn can_drop(&self, n: usize) -> bool {
        let n = n as f32;
        if self.by_median { n >= 3.0 } else { n / (n - 1.0).max(1e-3).sqrt() > self.sigma && n >= 3.0 }
    }
}

fn mean(values: &[f32]) -> f32 {
    values.iter().sum::<f32>() / values.len() as f32
}

/// Median of sorted values.
fn median(sorted: &[f32]) -> f32 {
    let n = sorted.len();
    if n % 2 == 1 { sorted[n / 2] } else { (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0 }
}

fn deviation(values: &[f32]) -> f32 {
    let mean = mean(values);
    (values.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / values.len() as f32).sqrt()
}

/// Median distance of sorted values from `middle`, their median, scaled to
/// compare with a standard deviation.
///
/// The distances fall towards the middle and rise after it, so the smaller half
/// of them is found by walking outwards.
fn median_deviation(sorted: &[f32], middle: f32) -> f32 {
    let n = sorted.len();
    let mut right = sorted.partition_point(|v| *v < middle);
    let mut left = right;
    let (mut before, mut last) = (0.0, 0.0);
    for _ in 0..=n / 2 {
        before = last;
        let below = if left > 0 { middle - sorted[left - 1] } else { f32::INFINITY };
        let above = if right < n { sorted[right] - middle } else { f32::INFINITY };
        if below <= above {
            last = below;
            left -= 1;
        } else {
            last = above;
            right += 1;
        }
    }
    TO_SIGMA * if n % 2 == 1 { last } else { (before + last) / 2.0 }
}

fn stack_all(photos: &[Photo], clip: &Clip) -> (Vec<Photo>, String) {
    let known = relative_exposures(&photos.iter().map(|p| p.exposure).collect::<Vec<_>>(), 0);
    let exposures = known.clone().unwrap_or_else(|| vec![1.0; photos.len()]);
    let groups = exposure_groups((0..photos.len()).collect(), &exposures);
    let reference = exposures[medium_exposures(photos)[0]];
    let plural = |n: usize| if n == 1 { "" } else { "s" };
    let mut report = format!("{} photo{} stacked into {}", photos.len(), plural(photos.len()), groups.len());
    if known.is_none() {
        report += "\nexposures unknown, treated as equal";
    }
    let mut stacked = Vec::with_capacity(groups.len());
    for group in &groups {
        let members: Vec<&Photo> = group.iter().map(|i| &photos[*i]).collect();
        let n = members.len();
        report += &format!("\n{}: {n} photo{}", times(exposures[group[0]] / reference), plural(n));
        if n == 1 {
            report += ", nothing to stack";
            stacked.push(members[0].clone());
            continue;
        }
        let (photo, dropped) = stack(&members, clip);
        stacked.push(photo);
        if clip.rounds > 0 {
            report += &format!(", {:.2} % of the values dropped", dropped * 100.0);
            if !clip.can_drop(n) {
                report += if n < 3 {
                    " (two values cannot tell which one is wrong)"
                } else {
                    " (too few for this `sigma` to drop a single outlier, use \"median deviation\")"
                };
            }
        }
    }
    (stacked, report)
}

/// Stacks photos of equal exposure. Also returns the share of values dropped.
fn stack(photos: &[&Photo], clip: &Clip) -> (Photo, f64) {
    let first = photos[0];
    let (width, height) = first.dimensions();
    let owned: Vec<Photo> = photos.iter().map(|p| (*p).clone()).collect();
    let channels = channel_count(&owned);
    let step = if photos.iter().any(|p| p.depth() == Depth::Eight) { 1.0 / 255.0 } else { 1.0 / 65535.0 };
    let stride = width as usize * channels;
    let mut samples = vec![0u16; stride * height as usize];
    let dropped: usize = samples
        .par_chunks_mut(stride)
        .enumerate()
        .map(|(y, out)| {
            let rows: Vec<_> = photos.iter().map(|p| (p.row(y as u32), p.channels() as usize)).collect();
            let mut values = vec![0.0f32; photos.len()];
            let mut dropped = 0;
            for c in 0..channels {
                let from: Vec<Option<usize>> = photos.iter().map(|p| source_channel(p, c, channels)).collect();
                for x in 0..width as usize {
                    for ((v, (row, own)), from) in values.iter_mut().zip(&rows).zip(&from) {
                        *v = from.map_or(1.0, |f| row.unit(x * own + f));
                    }
                    values.sort_unstable_by(f32::total_cmp);
                    let (value, without) = clip.combine(&values, step);
                    out[x * channels + c] = (value * 65535.0).round() as u16;
                    dropped += without;
                }
            }
            dropped
        })
        .sum();
    let total = stride * height as usize * photos.len();
    let mut photo = Photo::from_samples(first.name.clone(), width, height, channels as u32, Samples::U16(samples))
        .expect("the buffer was made for this size");
    photo.exposure = first.exposure;
    photo.frames = photos.iter().map(|p| p.frames).sum();
    photo.tone = if photos.iter().all(|p| p.tone == first.tone) { first.tone } else { Tone::Camera };
    (photo, dropped as f64 / total.max(1) as f64)
}

#[cfg(test)]
#[path = "sigma_stack_tests.rs"]
mod tests;
