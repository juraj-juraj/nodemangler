//! Operations on a list of photos of the same scene.
//!
//! The usual chain is `load photos` -> `align slide` or `align rotation` ->
//! `merge robertson` -> `tone map`. `sigma stack` can go in front of the merge, and
//! `merge debevec` in place of it. Between loading and merging the photos stay
//! 8 or 16 bit; ordinary image operations can sit anywhere in the chain and run
//! once per photo (see [`crate::operations::photo_map`]).

/// Loads every photo of a folder.
pub mod load;
/// Outputs one photo of a list as an image.
pub mod pick;
/// Aligns by sliding whole photos over each other.
pub mod align_slide;
/// Aligns by sliding and rotating.
pub mod align_rotation;
/// Stacks photos of equal exposure and drops outliers.
pub mod sigma_stack;
/// Merges aligned photos into HDR after Robertson and others, or averages them.
pub mod robertson;
/// Merges aligned photos into HDR after Debevec and Malik.
pub mod debevec;

/// How well two photos match at a given position.
mod matching;
/// The search for the best rotation.
mod rotation;
/// Measures the camera's tone curve from photos of different exposure.
mod response;
/// What the merging nodes have in common.
mod merge;

use std::sync::Arc;

use rayon::prelude::*;

use matching::{best_slide, Measure, Plane};

use crate::color::color_spaces::rgb_linear::{linear_to_nonlinear_srgb, nonlinear_to_linear_rgb};
use crate::input::{Input, InputSettings};
use crate::operations::OperationError;
use crate::output::Output;
use crate::photos::exposure::relative_exposures;
use crate::photos::{Photo, PhotoList};
use crate::value::Value;

pub(crate) fn photos_input() -> Input {
    Input::new("photos".to_string(), Value::Photos(Arc::new(PhotoList::new(vec![]))), None, None)
}

pub(crate) fn photos_output() -> Output {
    Output::new("photos".to_string(), Value::Photos(Arc::new(PhotoList::new(vec![]))), None)
}

fn report_output(description: &str) -> Output {
    Output::new("report".to_string(), Value::Text(String::new()), None).with_description(description)
}

fn dropdown(name: &str, options: &[&str], default: &str) -> Input {
    Input::new(
        name.to_string(),
        Value::Text(default.to_string()),
        Some(InputSettings::Dropdown { options: options.iter().map(|o| o.to_string()).collect() }),
        None,
    )
}

fn input_error(input: usize, message: String) -> OperationError {
    OperationError { input_errors: vec![(input, message.clone())], node_error: Some(message) }
}

/// The photos of a list that is to be combined pixel by pixel: at least one,
/// and all of one size.
fn same_size_photos(list: &PhotoList, input: usize) -> Result<&[Photo], OperationError> {
    let photos = list.photos();
    let Some(first) = photos.first() else {
        return Err(input_error(input, "Connect a list of photos, for example from 'load photos'.".to_string()));
    };
    if let Some(other) = photos.iter().find(|p| p.dimensions() != first.dimensions()) {
        let ((w, h), (ow, oh)) = (first.dimensions(), other.dimensions());
        return Err(input_error(
            input,
            format!("The photos have different sizes ({w} x {h} and {ow} x {oh}). Align them first."),
        ));
    }
    Ok(photos)
}

/// Exposures closer than this count as equal.
const SAME_EXPOSURE: f64 = 1.05;

/// Sorts the photos `which` into groups of equal exposure, shortest first.
/// Within a group they keep their order.
fn exposure_groups(mut which: Vec<usize>, exposures: &[f64]) -> Vec<Vec<usize>> {
    which.sort_by(|a, b| exposures[*a].total_cmp(&exposures[*b]));
    let mut groups: Vec<Vec<usize>> = vec![];
    for i in which {
        match groups.last_mut() {
            Some(group) if exposures[i] / exposures[group[0]] < SAME_EXPOSURE => group.push(i),
            _ => groups.push(vec![i]),
        }
    }
    for group in &mut groups {
        group.sort_unstable();
    }
    groups
}

/// `0.31x`, `2x`: an exposure relative to the reference, for reports.
fn times(exposure: f64) -> String {
    let text = format!("{exposure:.2}");
    format!("{}x", text.trim_end_matches('0').trim_end_matches('.'))
}

/// Channels of an image that can hold every photo.
fn channel_count(photos: &[Photo]) -> usize {
    photos.iter().map(|p| p.channels()).max().unwrap_or(1) as usize
}

/// Where output channel `c` of `total` is found in a photo that may have fewer:
/// grey stands in for each colour. `None` is a missing, fully opaque alpha.
fn source_channel(photo: &Photo, c: usize, total: usize) -> Option<usize> {
    let own = photo.channels() as usize;
    if matches!(total, 2 | 4) && c == total - 1 {
        photo.has_alpha().then_some(own - 1)
    } else {
        Some(if own < 3 { 0 } else { c })
    }
}

/// Everything both alignment nodes ask for besides their search ranges.
const CROP_MINIMAL: &str = "minimal";
const CROP_FIXED: &str = "fixed";

fn crop_input(limit_name: &str) -> Input {
    dropdown("crop", &[CROP_MINIMAL, CROP_FIXED], CROP_MINIMAL).with_description(format!(
        "\"minimal\" cuts only the edges that are not in every photo. \"fixed\" always cuts `{limit_name}` percent from each edge, needed or not, so every set ends up the same size."
    ))
}

fn reference_input() -> Input {
    Input::new(
        "reference".to_string(),
        Value::Integer(0),
        Some(InputSettings::DragValue { clamp: Some((0.0, 10000.0)), speed: None }),
        None,
    )
    .with_description("Number of the photo that stays in place while the others move, counted from 1. 0 picks one of medium exposure that as many others as possible can be lined up with.")
}

fn min_match_input() -> Input {
    Input::new(
        "min match".to_string(),
        Value::Decimal(70.0),
        Some(InputSettings::Slider { range: (0.0, 100.0), step_by: Some(1.0), clamp_to_range: true }),
        None,
    )
    .with_description("Leave out photos that are less alike the reference than this, in percent, even at their best position. Catches photos of something else or taken at another zoom. 0 keeps everything.")
}

/// Why a photo that looks `alike` (0-1) the reference is not used, if it is not.
fn too_different(alike: f64, min_match: f64) -> Option<String> {
    let percent = alike.max(0.0) * 100.0;
    (percent < min_match).then(|| format!("only {percent:.0} % alike, `min match` is {min_match:.0} %"))
}

/// How much longer each photo was exposed than the reference, 1 if unknown.
fn exposure_ratios(photos: &[Photo], reference: usize) -> Vec<f64> {
    let exposures: Vec<_> = photos.iter().map(|p| p.exposure).collect();
    relative_exposures(&exposures, reference).unwrap_or_else(|| vec![1.0; photos.len()])
}

/// Brightness of a photo's pixels as if it had been exposed `gain` times
/// longer, cut off at white like a real photo.
///
/// Before two photos are compared, the darker one is brightened to match. Its
/// bright areas then grow and burn out the way they did in the other photo,
/// which no measure could make up for afterwards. The camera's true curve is
/// not known yet; sRGB is close enough for this.
fn brightened(photo: &Photo, gain: f64) -> Vec<f32> {
    let mut luma = photo.luma();
    if gain > 1.0 {
        luma.par_iter_mut().for_each(|v| {
            *v = linear_to_nonlinear_srgb((nonlinear_to_linear_rgb(*v) * gain as f32).min(1.0));
        });
    }
    luma
}

/// Photos of medium exposure, those nearest the middle of the list first.
///
/// A photo that is far too dark or bright shows little to compare with.
fn medium_exposures(photos: &[Photo]) -> Vec<usize> {
    let brightness = exposure_ratios(photos, 0);
    // A stacked photo counts as all the photos it was made of. Otherwise
    // stacking would change which exposure is the medium one.
    let mut sorted: Vec<f64> =
        photos.iter().zip(&brightness).flat_map(|(p, b)| std::iter::repeat_n(*b, p.frames as usize)).collect();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    let distance = |i: usize| ((brightness[i] / median).ln().abs() * 4.0).round();
    let least = (0..photos.len()).map(distance).fold(f64::INFINITY, f64::min);
    let mut medium: Vec<usize> = (0..photos.len()).filter(|i| distance(*i) == least).collect();
    medium.sort_by_key(|i| i.abs_diff(photos.len() / 2));
    medium
}

/// Longest edge of the copies on which references are tried.
const TRIAL_SIZE: usize = 200;

/// Index of the photo to align to: `wanted` counts from 1, 0 means automatic.
///
/// A handheld camera drifts, so a badly chosen reference puts photos out of
/// reach that would fit another one. The automatic choice tries every photo of
/// medium exposure on small copies and takes the one that most others match
/// within `max_slide` (a fraction of the size). Among equals it takes the one
/// with the shortest way to the farthest photo.
fn pick_reference(photos: &[Photo], wanted: i32, max_slide: f64, min_match: f64) -> usize {
    if wanted > 0 {
        return (wanted as usize).min(photos.len()) - 1;
    }
    let candidates = medium_exposures(photos);
    if candidates.len() < 2 || photos.len() < 3 {
        return candidates.first().copied().unwrap_or(0);
    }
    // The last level is the smallest.
    let small: Vec<Plane> = photos.par_iter().filter_map(|p| Plane::of(p, 1.0).pyramid(TRIAL_SIZE).pop()).collect();
    let brightness = exposure_ratios(photos, 0);
    let judge = |candidate: usize| {
        let a = &small[candidate];
        let max = ((a.width as f64 * max_slide).ceil() as i32, (a.height as f64 * max_slide).ceil() as i32);
        let (mut reached, mut farthest) = (0usize, 0i32);
        for (i, b) in small.iter().enumerate() {
            if i == candidate || photos[i].dimensions() != photos[candidate].dimensions() {
                continue;
            }
            let ratio = brightness[i] / brightness[candidate];
            let (a, b) = (a.brightened(ratio), b.brightened(1.0 / ratio));
            let slide = best_slide(&[a], &[b], max, Measure::Correlation);
            let at_limit = |d: i32, m: i32| m > 0 && d.abs() >= m;
            let stopped = at_limit(slide.dx, max.0) || at_limit(slide.dy, max.1);
            if !stopped && too_different(1.0 - slide.score, min_match).is_none() {
                reached += 1;
                farthest = farthest.max(slide.dx.abs()).max(slide.dy.abs());
            }
        }
        (std::cmp::Reverse(reached), farthest)
    };
    let judged: Vec<_> = candidates.par_iter().map(|c| judge(*c)).collect();
    // `min_by_key` keeps the first of equals, the one nearest the middle.
    (0..candidates.len()).min_by_key(|i| judged[*i]).map_or(0, |i| candidates[i])
}

#[cfg(test)]
#[path = "photos_tests.rs"]
mod tests;
