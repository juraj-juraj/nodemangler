//! Aligns photos by sliding and rotating them.

use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::matching::{Measure, MEASURES};
use super::rotation::{best_motion, find_detail, pyramid, Limits, Match, Motion};
use super::{crop_input, dropdown, exposure_ratios, input_error, min_match_input, photos_input, photos_output, pick_reference, reference_input, report_output, too_different, CROP_FIXED};
use crate::convert_inputs;
use crate::input::{Input, InputSettings};
use crate::node_settings::NodeSettings;
use crate::operations::{OperationError, OperationResponse, OutputResponse};
use crate::output::Output;
use crate::photos::{map_limited, Area, Photo, PhotoList, Row, Samples};
use crate::value::Value;

pub const PHOTOS: usize = 0;
pub const MAX_ANGLE: usize = 1;
pub const MAX_SLIDE: usize = 2;
pub const CROP: usize = 3;
pub const MEASURE: usize = 4;
pub const REFERENCE: usize = 5;
pub const MIN_MATCH: usize = 6;

/// Photos compared at once. Each needs its grey copies as floats.
const PARALLEL_PHOTOS: usize = 4;

/// Operation that aligns a list of photos by turning and shifting them.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpImagePhotosAlignRotation {}

impl OpImagePhotosAlignRotation {
    pub fn settings() -> NodeSettings {
        NodeSettings {
            name: "align rotation".to_string(),
            description: "Aligns photos by rotating and sliding them.".to_string(),
            help: "Like 'align slide', but every position is also tried at different angles, which corrects a camera that tilted between the photos. The search starts on small copies and ends at full size with fractions of a pixel. It concentrates on the part of the scene that has detail, so a small subject in an empty sky works too.\n\nIt slides as well, so 'align slide' is not needed in front of it. Because the photos are turned, their pixels are recalculated once (Catmull-Rom interpolation), which softens them very slightly. When the camera did not tilt, 'align slide' is the better choice.\n\n`max angle` limits the rotation either way. `max slide` limits the movement in percent of the photo's width and height. A photo whose best position lies at a limit, or that does not reach `min match`, is left out of the result and named in `report`. A photo in which no angle fits clearly better than the others, such as a burnt-out Moon, is only slid.\n\nWith a \"fixed\" crop, a photo that was turned too far to fill the cropped frame is left out as well.\n\nLens distortion, zoom and a change of viewpoint are not corrected.".to_string(),
        }
    }

    pub fn create_inputs() -> Vec<Input> {
        vec![
            photos_input().with_description("Photos of the same scene, all the same size."),
            Input::new(
                "max angle".to_string(),
                Value::Decimal(3.0),
                Some(InputSettings::Slider { range: (0.0, 15.0), step_by: Some(0.1), clamp_to_range: true }),
                None,
            )
            .with_description("How far a photo may be turned either way, in degrees."),
            Input::new(
                "max slide".to_string(),
                Value::Decimal(10.0),
                Some(InputSettings::Slider { range: (0.0, 45.0), step_by: Some(0.5), clamp_to_range: true }),
                None,
            )
            .with_description("How far a photo may move in each direction, in percent of its width and height."),
            crop_input("max slide"),
            dropdown("measure", &MEASURES, MEASURES[2])
                .with_description("How the overlapping pixels are compared. \"correlation\" ignores overall brightness and contrast."),
            reference_input(),
            min_match_input(),
        ]
    }

    pub fn create_outputs() -> Vec<Output> {
        vec![
            photos_output().with_description("The aligned photos, all cut to the same size."),
            report_output("How far each photo turned and moved, and which ones were left out."),
        ]
    }

    pub async fn run(inputs: &mut [Input]) -> Result<OperationResponse, OperationError> {
        let start = Instant::now();
        convert_inputs! { inputs;
            Photos(list) = PHOTOS,
            Decimal(max_angle) = MAX_ANGLE,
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
            max_angle: f64::from(max_angle).clamp(0.0, 15.0).to_radians(),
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
    /// Radians.
    max_angle: f64,
    /// Fraction of the photo's width and height.
    max_slide: f64,
    fixed_crop: bool,
    measure: Measure,
    reference: usize,
    /// Percent.
    min_match: f64,
}

fn align(photos: &[Photo], options: &Options) -> (Vec<Photo>, String) {
    let reference = &photos[options.reference];
    let (width, height) = reference.dimensions();
    let limits = Limits {
        angle: options.max_angle,
        dx: f64::from(width) * options.max_slide,
        dy: f64::from(height) * options.max_slide,
    };
    let target = pyramid(reference, 1.0);
    let ratios = exposure_ratios(photos, options.reference);
    let detail = find_detail(&target);

    let mut outcome: Vec<Result<Match, String>> = map_limited(photos.len(), PARALLEL_PHOTOS, |i| {
        if i == options.reference {
            return Ok::<_, ()>(Ok(Match { motion: Motion::none(detail.centre()), angle_unclear: false, alike: 1.0 }));
        }
        if photos[i].dimensions() != (width, height) {
            let (w, h) = photos[i].dimensions();
            return Ok(Err(format!("its size is {w} x {h}, not {width} x {height}")));
        }
        let brighter;
        let target = if ratios[i] > 1.0 {
            brighter = pyramid(reference, ratios[i]);
            &brighter
        } else {
            &target
        };
        let found = best_motion(target, &pyramid(&photos[i], 1.0 / ratios[i]), detail, &limits, options.measure);
        Ok(if limits.stopped(&found.motion) {
            Err("no good position within `max angle` and `max slide`".to_string())
        } else {
            too_different(found.alike, options.min_match).map_or(Ok(found), Err)
        })
    })
    .unwrap_or_default();

    let area = if options.fixed_crop {
        let (x, y) = (limits.dx.round() as u32, limits.dy.round() as u32);
        let area = Area { x, y, width: (width - 2 * x).max(1), height: (height - 2 * y).max(1) };
        for result in &mut outcome {
            if result.as_ref().is_ok_and(|m| !covers(&m.motion, (width, height), &area)) {
                *result = Err("turned too far to fill the fixed crop".to_string());
            }
        }
        area
    } else {
        let motions: Vec<Motion> = outcome.iter().filter_map(|r| r.as_ref().ok().map(|m| m.motion)).collect();
        shared_area((width, height), &motions)
    };

    let kept: Vec<(&Photo, Motion)> =
        photos.iter().zip(&outcome).filter_map(|(p, r)| r.as_ref().ok().map(|m| (p, m.motion))).collect();
    let aligned: Vec<Photo> = kept.iter().map(|(photo, motion)| turned(photo, motion, area)).collect();

    let mut report = format!(
        "{} of {} photos aligned to {}, cut from {width} x {height} to {} x {}",
        aligned.len(),
        photos.len(),
        reference.name,
        area.width,
        area.height
    );
    for (photo, result) in photos.iter().zip(&outcome) {
        report += &match result {
            Ok(Match { motion: m, angle_unclear, alike }) => format!(
                "\n{}: turned {:.2} degrees, moved {:.1} across, {:.1} down, {:.0} % alike{}",
                photo.name,
                // `+ 0.0` turns a negative zero into a plain one.
                -m.angle.to_degrees() + 0.0,
                -m.dx + 0.0,
                -m.dy + 0.0,
                alike.max(0.0) * 100.0,
                if *angle_unclear { " (no angle fits clearly better)" } else { "" }
            ),
            Err(reason) => format!("\n{}: LEFT OUT, {reason}", photo.name),
        };
    }
    (aligned, report)
}

/// Whether the photo has pixels for all of `area`.
fn covers(motion: &Motion, (width, height): (u32, u32), area: &Area) -> bool {
    corners(area).iter().all(|&(x, y)| {
        let (px, py) = motion.apply(x, y);
        // Pixel centres must stay between the first and last pixel's centre.
        px >= 0.5 && py >= 0.5 && px <= f64::from(width) - 0.5 && py <= f64::from(height) - 0.5
    })
}

/// Centres of the four corner pixels.
fn corners(area: &Area) -> [(f64, f64); 4] {
    let (x0, y0) = (f64::from(area.x) + 0.5, f64::from(area.y) + 0.5);
    let (x1, y1) = (x0 + f64::from(area.width - 1), y0 + f64::from(area.height - 1));
    [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
}

/// A large rectangle of the reference that every photo covers.
///
/// Each edge is first pulled in as far as the worst corner on it demands. For
/// the few degrees allowed here that is close to the best possible; pushing
/// the edges back out one by one then recovers what was cut too much.
fn shared_area((width, height): (u32, u32), motions: &[Motion]) -> Area {
    let fits = |a: &Area| motions.iter().all(|m| covers(m, (width, height), a));
    let mut edges = [0i64, 0, i64::from(width), i64::from(height)];
    let to_area = |e: &[i64; 4]| Area {
        x: e[0] as u32,
        y: e[1] as u32,
        width: (e[2] - e[0]) as u32,
        height: (e[3] - e[1]) as u32,
    };
    while !fits(&to_area(&edges)) {
        let mut pull = [0.0f64; 4];
        for m in motions {
            for (i, (x, y)) in corners(&to_area(&edges)).into_iter().enumerate() {
                let (px, py) = m.apply(x, y);
                let outside = |v: f64, size: u32| (0.5 - v).max(v - (f64::from(size) - 0.5)).max(0.0);
                let across = if i % 2 == 0 { 0 } else { 2 };
                let down = if i < 2 { 1 } else { 3 };
                pull[across] = pull[across].max(outside(px, width));
                pull[down] = pull[down].max(outside(py, height));
            }
        }
        let inward = [1, 1, -1, -1];
        for (i, p) in pull.iter().enumerate() {
            edges[i] += inward[i] * p.ceil() as i64;
        }
        if edges[2] - edges[0] < 2 || edges[3] - edges[1] < 2 {
            // Nothing in common; the smallest valid area around the middle.
            let (cx, cy) = (i64::from(width / 2), i64::from(height / 2));
            return to_area(&[cx, cy, cx + 1, cy + 1]);
        }
    }
    for step in [64i64, 16, 4, 1] {
        loop {
            let before = edges;
            for (i, direction) in [(0, -1), (1, -1), (2, 1), (3, 1)] {
                let mut wider = edges;
                wider[i] += direction * step;
                let inside = wider[0] >= 0 && wider[1] >= 0 && wider[2] <= i64::from(width) && wider[3] <= i64::from(height);
                if inside && fits(&to_area(&wider)) {
                    edges = wider;
                }
            }
            if edges == before {
                break;
            }
        }
    }
    to_area(&edges)
}

/// The photo as the reference camera would have seen `area`, at the photo's
/// own bit depth.
fn turned(photo: &Photo, motion: &Motion, area: Area) -> Photo {
    let whole = |v: f64| (v - v.round()).abs() < 1e-9;
    if motion.angle == 0.0 && whole(motion.dx) && whole(motion.dy) {
        // Nothing to interpolate: keep sharing the original pixels.
        return photo.cropped(Area {
            x: (f64::from(area.x) + motion.dx).round() as u32,
            y: (f64::from(area.y) + motion.dy).round() as u32,
            ..area
        });
    }
    let channels = photo.channels() as usize;
    let stride = area.width as usize * channels;
    let len = stride * area.height as usize;
    let samples = match photo.row(0) {
        Row::U8(_) => {
            let mut out = vec![0u8; len];
            out.par_chunks_mut(stride).enumerate().for_each(|(y, row)| {
                interpolate_row(photo, motion, area, y as u32, |i, v| row[i] = (v * 255.0).round() as u8);
            });
            Samples::U8(out)
        }
        Row::U16(_) => {
            let mut out = vec![0u16; len];
            out.par_chunks_mut(stride).enumerate().for_each(|(y, row)| {
                interpolate_row(photo, motion, area, y as u32, |i, v| row[i] = (v * 65535.0).round() as u16);
            });
            Samples::U16(out)
        }
        Row::Fitted(fit, _) => {
            let mut out = vec![0u16; len];
            out.par_chunks_mut(stride).enumerate().for_each(|(y, row)| {
                interpolate_row(photo, motion, area, y as u32, |i, v| row[i] = fit.store(v));
            });
            Samples::Fitted(fit, out)
        }
    };
    let mut result = Photo::from_samples(photo.name.clone(), area.width, area.height, photo.channels(), samples)
        .expect("the buffer was made for this size");
    result.exposure = photo.exposure;
    result.frames = photo.frames;
    result.tone = photo.tone;
    result
}

/// Catmull-Rom weights of the four pixels around a position `t` past the
/// second one.
fn weights(t: f32) -> [f32; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [
        0.5 * (-t + 2.0 * t2 - t3),
        0.5 * (2.0 - 5.0 * t2 + 3.0 * t3),
        0.5 * (t + 4.0 * t2 - 3.0 * t3),
        0.5 * (-t2 + t3),
    ]
}

/// Computes output row `y`, handing each sample to `store`. Sharp edges can
/// overshoot 0-1 a little.
fn interpolate_row(photo: &Photo, motion: &Motion, area: Area, y: u32, mut store: impl FnMut(usize, f32)) {
    let channels = photo.channels() as usize;
    let alpha = photo.has_alpha().then_some(channels - 1);
    let (w, h) = (i64::from(photo.width()), i64::from(photo.height()));
    let (sin, cos) = motion.angle.sin_cos();
    let (left, top) = motion.apply(f64::from(area.x) + 0.5, f64::from(area.y + y) + 0.5);
    for x in 0..area.width {
        let (px, py) = (left - 0.5 + cos * f64::from(x), top - 0.5 + sin * f64::from(x));
        let (x0, y0) = (px.floor(), py.floor());
        let (wx, wy) = (weights((px - x0) as f32), weights((py - y0) as f32));
        let mut sum = [0.0f32; 4];
        for (j, wy) in wy.iter().enumerate() {
            let row = photo.row((y0 as i64 + j as i64 - 1).clamp(0, h - 1) as u32);
            for (i, wx) in wx.iter().enumerate() {
                let at = (x0 as i64 + i as i64 - 1).clamp(0, w - 1) as usize * channels;
                // Transparent pixels must not lend their hidden colour.
                let opacity = alpha.map_or(1.0, |a| row.unit(at + a));
                for (c, sum) in sum[..channels].iter_mut().enumerate() {
                    let v = row.unit(at + c);
                    *sum += wx * wy * if alpha == Some(c) { v } else { v * opacity };
                }
            }
        }
        let opacity = alpha.map_or(1.0, |a| sum[a].max(1e-6));
        for (c, v) in sum[..channels].iter().enumerate() {
            let v = if alpha == Some(c) { *v } else { v / opacity };
            store(x as usize * channels + c, v);
        }
    }
}

#[cfg(test)]
#[path = "align_rotation_tests.rs"]
mod tests;
