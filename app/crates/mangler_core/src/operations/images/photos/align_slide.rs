//! Aligns photos by sliding them over each other.

use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::matching::{best_slide, score, slide_pyramid, Measure, Slide, MEASURES};
use super::{crop_input, dropdown, exposure_ratios, input_error, min_match_input, photos_input, photos_output, pick_reference, reference_input, report_output, too_different, CROP_FIXED};
use crate::convert_inputs;
use crate::input::{Input, InputSettings};
use crate::node_settings::NodeSettings;
use crate::operations::{OperationError, OperationResponse, OutputResponse};
use crate::output::Output;
use crate::photos::{Area, Photo, PhotoList};
use crate::value::Value;

pub const PHOTOS: usize = 0;
pub const MAX_SLIDE: usize = 1;
pub const CROP: usize = 2;
pub const MEASURE: usize = 3;
pub const REFERENCE: usize = 4;
pub const MIN_MATCH: usize = 5;

/// Operation that aligns a list of photos by whole-pixel shifts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpImagePhotosAlignSlide {}

impl OpImagePhotosAlignSlide {
    pub fn settings() -> NodeSettings {
        NodeSettings {
            name: "align slide".to_string(),
            description: "Aligns photos by sliding them over each other.".to_string(),
            help: "Slides every photo over the reference photo, compares the overlapping pixels at each position, and keeps the position where they match best. The photos are then cut to the part they share. This is template matching with the whole photo as the template. Photos move by whole pixels, so their values are not changed.\n\n`max slide` limits the movement in each direction, in percent of the photo's width and height, and so also how much can be cut away. A photo whose best position lies at that limit probably belongs further out; it is left out of the result and named in `report`. So is one that does not reach `min match`, which catches photos of something else and photos taken at another zoom.\n\n`measure`: SAD averages how much the pixels differ. SSD punishes large differences more. NCC ignores overall brightness and contrast, which helps when the light changed between the photos. Different exposures are no problem for any of them: the darker photo is brightened by the known difference before comparing.\n\nIf the camera also tilted between the photos, use 'align rotation' instead.".to_string(),
        }
    }

    pub fn create_inputs() -> Vec<Input> {
        vec![
            photos_input().with_description("Photos of the same scene, all the same size."),
            Input::new(
                "max slide".to_string(),
                Value::Decimal(10.0),
                Some(InputSettings::Slider { range: (0.0, 45.0), step_by: Some(0.5), clamp_to_range: true }),
                None,
            )
            .with_description("How far a photo may move in each direction, in percent of its width and height."),
            crop_input("max slide"),
            dropdown("measure", &MEASURES, MEASURES[0]).with_description("How the overlapping pixels are compared."),
            reference_input(),
            min_match_input(),
        ]
    }

    pub fn create_outputs() -> Vec<Output> {
        vec![
            photos_output().with_description("The aligned photos, all cut to the same size."),
            report_output("How far each photo moved, and which ones were left out."),
        ]
    }

    pub async fn run(inputs: &mut [Input]) -> Result<OperationResponse, OperationError> {
        let start = Instant::now();
        convert_inputs! { inputs;
            Photos(list) = PHOTOS,
            Decimal(max_slide) = MAX_SLIDE,
            Text(crop) = CROP,
            Text(measure) = MEASURE,
            Integer(reference) = REFERENCE,
            Decimal(min_match) = MIN_MATCH,
        }
        let photos = list.photos();
        if photos.is_empty() {
            return Err(input_error(PHOTOS, "Connect a list of photos, for example from 'load photos'.".to_string()));
        }
        let options = Options {
            max_slide: f64::from(max_slide).clamp(0.0, 45.0) / 100.0,
            fixed_crop: crop == CROP_FIXED,
            measure: Measure::from_label(&measure),
            reference: pick_reference(photos, reference, f64::from(max_slide).clamp(0.0, 45.0) / 100.0, f64::from(min_match)),
            min_match: f64::from(min_match),
        };
        let (aligned, report) = align(photos, &options);
        Ok(OperationResponse {
            time: start.elapsed(),
            responses: vec![
                OutputResponse { value: Value::Photos(Arc::new(PhotoList::new(aligned))) },
                OutputResponse { value: Value::Text(report) },
            ],
        })
    }
}

struct Options {
    /// Fraction of the photo's width and height.
    max_slide: f64,
    fixed_crop: bool,
    measure: Measure,
    reference: usize,
    /// Percent.
    min_match: f64,
}

enum Found {
    At(Slide),
    LeftOut(String),
}

fn align(photos: &[Photo], options: &Options) -> (Vec<Photo>, String) {
    let reference = &photos[options.reference];
    let (width, height) = reference.dimensions();
    let limit = |size: u32| (f64::from(size) * options.max_slide).round() as i32;
    let max = (limit(width), limit(height));
    let target = slide_pyramid(reference, 1.0);
    let ratios = exposure_ratios(photos, options.reference);

    let found: Vec<(Found, f64)> = photos
        .par_iter()
        .enumerate()
        .map(|(i, photo)| {
            if i == options.reference {
                return (Found::At(Slide { dx: 0, dy: 0, score: 0.0 }), 1.0);
            }
            if photo.dimensions() != (width, height) {
                let (w, h) = photo.dimensions();
                return (Found::LeftOut(format!("its size is {w} x {h}, not {width} x {height}")), 0.0);
            }
            let planes = slide_pyramid(photo, 1.0 / ratios[i]);
            let brighter;
            let target = if ratios[i] > 1.0 {
                brighter = slide_pyramid(reference, ratios[i]);
                &brighter
            } else {
                &target
            };
            let slide = best_slide(target, &planes, max, options.measure);
            // Told to the user as a plain percentage whatever measure was used.
            let level = target.len() - 1;
            let scaled = |v: i32| (f64::from(v) / f64::from(1u32 << level)).round() as i32;
            let correlation = 1.0 - score(&target[level], &planes[level], scaled(slide.dx), scaled(slide.dy), Measure::Correlation);
            let at_limit = |d: i32, m: i32| m > 0 && d.abs() >= m;
            if at_limit(slide.dx, max.0) || at_limit(slide.dy, max.1) {
                return (Found::LeftOut("no good position within `max slide`".to_string()), correlation);
            }
            match too_different(correlation, options.min_match) {
                Some(reason) => (Found::LeftOut(reason), correlation),
                None => (Found::At(slide), correlation),
            }
        })
        .collect();

    let slides: Vec<(usize, Slide)> = found
        .iter()
        .enumerate()
        .filter_map(|(i, (f, _))| match f {
            Found::At(slide) => Some((i, *slide)),
            Found::LeftOut(_) => None,
        })
        .collect();
    let area = if options.fixed_crop { fixed_area((width, height), max) } else { shared_area((width, height), &slides) };
    let aligned = slides
        .iter()
        .map(|(i, slide)| {
            photos[*i].cropped(Area {
                x: (area.x as i32 + slide.dx) as u32,
                y: (area.y as i32 + slide.dy) as u32,
                ..area
            })
        })
        .collect();

    let mut report = format!(
        "{} of {} photos aligned to {}, cut from {width} x {height} to {} x {}",
        slides.len(),
        photos.len(),
        reference.name,
        area.width,
        area.height
    );
    for (photo, (found, correlation)) in photos.iter().zip(&found) {
        report += &match found {
            Found::At(slide) => {
                format!("\n{}: moved {} across, {} down, {:.0} % alike", photo.name, -slide.dx, -slide.dy, correlation.max(0.0) * 100.0)
            }
            Found::LeftOut(reason) => format!("\n{}: LEFT OUT, {reason}", photo.name),
        };
    }
    (aligned, report)
}

/// The part of the reference that every photo covers.
fn shared_area((width, height): (u32, u32), slides: &[(usize, Slide)]) -> Area {
    let span = |size: u32, shifts: Vec<i32>| {
        let start = shifts.iter().map(|d| -d).max().unwrap_or(0).max(0);
        let end = shifts.iter().map(|d| size as i32 - d).min().unwrap_or(0).min(size as i32);
        (start as u32, (end - start).max(1) as u32)
    };
    let (x, width) = span(width, slides.iter().map(|(_, s)| s.dx).collect());
    let (y, height) = span(height, slides.iter().map(|(_, s)| s.dy).collect());
    Area { x, y, width, height }
}

/// The reference with the full slide range cut from every edge, which any
/// allowed position still covers.
fn fixed_area((width, height): (u32, u32), max: (i32, i32)) -> Area {
    let (x, y) = (max.0 as u32, max.1 as u32);
    Area { x, y, width: (width - 2 * x).max(1), height: (height - 2 * y).max(1) }
}

#[cfg(test)]
#[path = "align_slide_tests.rs"]
mod tests;
