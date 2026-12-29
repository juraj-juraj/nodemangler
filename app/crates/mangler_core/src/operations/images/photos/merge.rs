//! What the nodes that merge photos into light have in common.

use rayon::prelude::*;

use super::response::Curve;
use super::{channel_count, exposure_groups, medium_exposures, source_channel, times};
use crate::float_image::FloatImage;
use crate::photos::exposure::relative_exposures;
use crate::photos::{Photo, Row};

/// Last line of the report of every node that outputs light.
pub(super) const LINEAR: &str = "\nresult: linear light, switch on `linear light` in 'tone map'";

/// The photos' exposures relative to one of medium exposure (equal if the files
/// do not tell), and the first lines of the report.
pub(super) fn exposures_of(photos: &[Photo]) -> (Vec<f64>, String) {
    let reference = medium_exposures(photos)[0];
    let known = relative_exposures(&photos.iter().map(|p| p.exposure).collect::<Vec<_>>(), reference);
    let told = known.as_deref().map_or("unknown, treated as equal".to_string(), describe);
    let plural = if photos.len() == 1 { "" } else { "s" };
    let report = format!("{} photo{plural} merged\nexposures: {told}", photos.len());
    (known.unwrap_or_else(|| vec![1.0; photos.len()]), report)
}

/// `2 at 1x, 1 at 12.5x`: how many photos had which relative exposure.
fn describe(exposures: &[f64]) -> String {
    let groups = exposure_groups((0..exposures.len()).collect(), exposures);
    groups.iter().map(|g| format!("{} at {}", g.len(), times(exposures[g[0]]))).collect::<Vec<_>>().join(", ")
}

/// Changes every colour value and leaves transparency alone.
pub(super) fn for_colours(image: &mut FloatImage, change: impl Fn(f32) -> f32 + Sync) {
    let alpha = usize::from(image.has_alpha());
    image.par_pixels_mut().for_each(|px| {
        let colours = px.len() - alpha;
        for v in &mut px[..colours] {
            *v = change(*v);
        }
    });
}

/// Light and weight for every value a photo of this depth can hold.
struct Lookup {
    light: Vec<f32>,
    weight: Vec<f32>,
}

impl Lookup {
    fn new(curve: &Curve, levels: usize, weight: &(impl Fn(f32) -> f32 + Sync)) -> Lookup {
        let unit = |i: usize| i as f32 / (levels - 1) as f32;
        Lookup {
            light: (0..levels).into_par_iter().map(|i| curve.light(unit(i))).collect(),
            weight: (0..levels).into_par_iter().map(|i| weight(unit(i))).collect(),
        }
    }
}

/// Reads photos of any depth and number of channels as light, as if they all
/// had the same `channels`.
pub(super) struct Reader<'a> {
    photos: &'a [Photo],
    exposures: &'a [f64],
    curve: &'a Curve,
    pub channels: usize,
    colours: usize,
    eight: Lookup,
    sixteen: Option<Lookup>,
}

impl<'a> Reader<'a> {
    /// `weight` says how much a value (0-1) counts.
    pub fn new(photos: &'a [Photo], exposures: &'a [f64], curve: &'a Curve, weight: impl Fn(f32) -> f32 + Sync) -> Self {
        let channels = channel_count(photos);
        let deep = photos.iter().any(|p| !matches!(p.row(0), Row::U8(_)));
        Reader {
            photos,
            exposures,
            curve,
            channels,
            colours: channels - usize::from(matches!(channels, 2 | 4)),
            eight: Lookup::new(curve, 256, &weight),
            sixteen: deep.then(|| Lookup::new(curve, 65536, &weight)),
        }
    }

    /// Calls `visit(position in the output row, value, light, weight)` for each
    /// colour sample in row `y` of photo `p`. A stacked photo weighs as much as
    /// the photos it was made of.
    pub fn row(&self, p: usize, y: usize, mut visit: impl FnMut(usize, f32, f32, f32)) {
        let photo = &self.photos[p];
        let own = photo.channels() as usize;
        let line = photo.row(y as u32);
        let frames = photo.frames as f32;
        for c in 0..self.colours {
            let from = source_channel(photo, c, self.channels).unwrap_or(0);
            for x in 0..photo.width() as usize {
                let at = x * own + from;
                // Beyond white is still just white.
                let value = line.unit(at).clamp(0.0, 1.0);
                let (table, level) = match (&line, &self.sixteen) {
                    (Row::U16(v), Some(table)) => (table, usize::from(v[at])),
                    (Row::U8(v), _) => (&self.eight, usize::from(v[at])),
                    (Row::Fitted(..), Some(table)) => (table, (value * 65535.0).round() as usize),
                    (Row::U16(_) | Row::Fitted(..), None) => unreachable!("the table is made when a photo needs it"),
                };
                visit(x * self.channels + c, value, table.light[level], frames * table.weight[level]);
            }
        }
    }

    /// Writes row `y` of the result: `found` where it is known, the average of
    /// the photos for transparency, and the only bound there is where every
    /// photo was black or white.
    pub fn finish(&self, y: usize, row: &mut [f32], found: impl Fn(usize) -> Option<f32>) {
        let by_exposure = |a: &usize, b: &usize| self.exposures[*a].total_cmp(&self.exposures[*b]);
        let shortest = (0..self.photos.len()).min_by(by_exposure).unwrap_or(0);
        let longest = (0..self.photos.len()).max_by(by_exposure).unwrap_or(0);
        for (i, v) in row.iter_mut().enumerate() {
            let c = i % self.channels;
            let value = |p: usize| {
                let photo = &self.photos[p];
                source_channel(photo, c, self.channels)
                    .map_or(1.0, |from| photo.row(y as u32).unit(i / self.channels * photo.channels() as usize + from))
            };
            *v = if c >= self.colours {
                (0..self.photos.len()).map(value).sum::<f32>() / self.photos.len() as f32
            } else {
                found(i).unwrap_or_else(|| {
                    // The photo that came closest to showing something.
                    let nearest = if value(shortest) > 0.5 { shortest } else { longest };
                    self.curve.light(value(nearest)) / self.exposures[nearest] as f32
                })
            };
        }
    }
}

#[cfg(test)]
#[path = "merge_tests.rs"]
mod tests;
