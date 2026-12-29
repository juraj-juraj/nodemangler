//! Normalizing the histogram of a picture, and undoing it again, with the same
//! picture's parameters or with another's.
//!
//! Undoing it with another's gives the picture that one's look. That is how
//! colour transfer is usually written down: "simple moments" (Reinhard,
//! Ashikhmin, Gooch, Shirley 2001: subtract the mean, scale the deviation, add
//! the other mean) and histogram matching (two equalizations, one of them
//! inverted). Here each half is a step of its own.
//!
//! A normalized picture is still an ordinary picture with values from 0 to 1,
//! so it can be looked at, edited and stored.

use std::sync::Arc;

use rayon::prelude::*;

use crate::color::Color;
use crate::float_image::FloatImage;
use crate::luma;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Every brightness becomes equally common.
    Equalize,
    /// Mean and standard deviation become the same for every picture.
    MeanDeviation,
}

/// What is normalized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Space {
    /// Brightness alone. R, G and B move by the same amount, so colours stay.
    Luma,
    Rgb,
    /// CIELAB, whose lightness and colour axes hardly depend on each other.
    /// Reinhard's paper uses a similar space, but with a logarithm that has no
    /// value for black.
    Lab,
}

/// Finest histogram bins: sixteen per level of an 8-bit photo, with a bin's
/// middle on every level.
const BIN: f32 = 1.0 / (255.0 * 16.0);
/// Bins get wider rather than more numerous when values go far above 1.
const MOST_BINS: f32 = 65536.0;
/// Share of the equalized range that is spread evenly over all values between
/// the darkest and the brightest. Without it, values that few pixels have
/// would end up so close together that 16 bits cannot tell them apart.
const EVEN_SHARE: f64 = 0.001;

/// How one channel is normalized. Always increasing, so it can be undone.
#[derive(Debug, Clone)]
enum Scale {
    Moments {
        mean: f32,
        deviation: f32,
        /// Mean and deviation of every normalized picture.
        standard: (f32, f32),
    },
    Equalize {
        /// Middle of the first bin.
        low: f32,
        bin: f32,
        /// Share of pixels below each bin edge, from 0 to 1.
        cumulative: Vec<f32>,
    },
}

impl Scale {
    fn moments(values: impl IndexedParallelIterator<Item = Option<f32>>, standard: (f32, f32)) -> Scale {
        // Added up in fixed portions, because the order in which floats are
        // added shows in the last digits.
        let portions: Vec<(u64, f64, f64)> = values
            .fold_chunks(
                1 << 14,
                || (0, 0.0, 0.0),
                |(n, sum, squares), v| match v.map(f64::from) {
                    Some(v) => (n + 1, sum + v, squares + v * v),
                    None => (n, sum, squares),
                },
            )
            .collect();
        let (n, sum, squares) =
            portions.into_iter().fold((0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
        if n == 0 {
            return Scale::Moments { mean: standard.0, deviation: standard.1, standard };
        }
        let mean = sum / n as f64;
        let deviation = (squares / n as f64 - mean * mean).max(0.0).sqrt();
        Scale::Moments { mean: mean as f32, deviation: deviation as f32, standard }
    }

    /// `values` is called twice: for the range, then for the counts.
    fn equalize<I: IndexedParallelIterator<Item = Option<f32>>>(values: impl Fn() -> I) -> Scale {
        let (low, high) = values()
            .filter_map(|v| v)
            .fold(|| (f32::MAX, f32::MIN), |(low, high), v| (low.min(v), high.max(v)))
            .reduce(|| (f32::MAX, f32::MIN), |a, b| (a.0.min(b.0), a.1.max(b.1)));
        let (low, high) = if low <= high { (low, high) } else { (0.0, 1.0) };
        let bin = BIN.max((high - low) / MOST_BINS);
        let low = (low / bin).round() * bin;
        let bins = ((high - low) / bin).round() as usize + 1;
        let counts = values()
            .filter_map(|v| v)
            .fold(
                || vec![0u64; bins],
                |mut counts, v| {
                    counts[(((v - low) / bin).round() as usize).min(bins - 1)] += 1;
                    counts
                },
            )
            .reduce(
                || vec![0u64; bins],
                |mut a, b| {
                    a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                    a
                },
            );
        let total = counts.iter().sum::<u64>().max(1) as f64;
        let mut below = 0;
        let cumulative = std::iter::once(0)
            .chain(counts.iter().map(|count| {
                below += count;
                below
            }))
            .enumerate()
            .map(|(edge, below)| {
                let evenly = edge as f64 / bins as f64;
                (below as f64 / total * (1.0 - EVEN_SHARE) + evenly * EVEN_SHARE) as f32
            })
            .collect();
        Scale::Equalize { low, bin, cumulative }
    }

    #[inline]
    fn normalize(&self, value: f32) -> f32 {
        match self {
            Scale::Moments { mean, deviation, standard } => {
                // A channel without any variation has nothing to scale up but
                // rounding errors.
                let gain = if *deviation > standard.1 * 0.01 { standard.1 / deviation } else { 0.0 };
                standard.0 + (value - mean) * gain
            }
            Scale::Equalize { low, bin, cumulative } => {
                let bins = cumulative.len() - 1;
                let position = ((value - low) / bin + 0.5).clamp(0.0, bins as f32);
                let i = (position as usize).min(bins - 1);
                cumulative[i] + (cumulative[i + 1] - cumulative[i]) * (position - i as f32)
            }
        }
    }

    #[inline]
    fn denormalize(&self, value: f32) -> f32 {
        match self {
            Scale::Moments { mean, deviation, standard } => mean + (value - standard.0) * (deviation / standard.1),
            Scale::Equalize { low, bin, cumulative } => {
                let bins = cumulative.len() - 1;
                let i = cumulative.partition_point(|edge| *edge <= value).clamp(1, bins) - 1;
                let within = (value - cumulative[i]) / (cumulative[i + 1] - cumulative[i]);
                low + bin * (i as f32 + within - 0.5).clamp(0.0, bins as f32 - 1.0)
            }
        }
    }

    fn describe(&self) -> String {
        match self {
            Scale::Moments { mean, deviation, .. } => format!("{mean:.2} ± {deviation:.2}"),
            Scale::Equalize { .. } => format!(
                "{:.2} to {:.2}, middle {:.2}",
                self.denormalize(0.0),
                self.denormalize(1.0),
                self.denormalize(0.5)
            ),
        }
    }
}

/// What was measured on one picture to normalize it.
#[derive(Debug, Clone)]
pub struct Parameters {
    space: Space,
    /// One for brightness, three for colour.
    scales: Vec<Scale>,
    /// Measured on a picture without colour.
    grey: bool,
}

impl Parameters {
    /// Measures `image`. Fully transparent pixels do not count.
    pub fn measure(image: &FloatImage, method: Method, color: bool) -> Parameters {
        let space = match (method, color) {
            (_, false) => Space::Luma,
            (Method::Equalize, true) => Space::Rgb,
            (Method::MeanDeviation, true) => Space::Lab,
        };
        let has_alpha = matches!(image.channels(), 2 | 4);
        let counts = move |p: &[f32]| !has_alpha || p[p.len() - 1] > 0.0;
        let scales = match space {
            // The conversion is slow enough to do it once for all channels.
            Space::Lab => {
                let lab: Vec<Option<[f32; 3]>> =
                    image.par_pixels().map(|p| counts(p).then(|| to_lab(rgb(p)))).collect();
                let standards = [(50.0, 50.0 / 3.0), (0.0, 10.0), (0.0, 10.0)];
                (0..3)
                    .map(|c| Scale::moments(lab.par_iter().map(move |p| finite(p.map(|p| p[c]))), standards[c]))
                    .collect()
            }
            Space::Luma | Space::Rgb => (0..if space == Space::Rgb { 3 } else { 1 })
                .map(|c| {
                    let values = || {
                        image.par_pixels().map(move |p| {
                            let value = if space == Space::Rgb { rgb(p)[c] } else { luma::rec709_px(p) };
                            finite(counts(p).then_some(value))
                        })
                    };
                    match method {
                        Method::Equalize => Scale::equalize(values),
                        // Three deviations on either side fill the range.
                        Method::MeanDeviation => Scale::moments(values(), (0.5, 0.5 / 3.0)),
                    }
                })
                .collect(),
        };
        Parameters { space, scales, grey: image.channels() < 3 }
    }

    pub fn normalize(&self, image: &FloatImage) -> FloatImage {
        self.apply(image, Scale::normalize)
    }

    /// Undoes [`Parameters::normalize`]. `image` may be a different picture
    /// that was normalized the same way.
    pub fn denormalize(&self, image: &FloatImage) -> FloatImage {
        self.apply(image, Scale::denormalize)
    }

    fn apply(&self, image: &FloatImage, step: impl Fn(&Scale, f32) -> f32 + Sync) -> FloatImage {
        let (width, height) = image.dimensions();
        let channels = image.channels() as usize;
        let gains_color = channels < 3 && self.space != Space::Luma && !self.grey;
        let new_channels = if gains_color { channels + 2 } else { channels };
        let has_alpha = matches!(channels, 2 | 4);
        let mut out = FloatImage::new(width, height, new_channels as u32);
        out.par_pixels_mut().zip(image.par_pixels()).for_each(|(to, from)| {
            let old = rgb(from);
            let new = match self.space {
                Space::Luma => {
                    let brightness = luma::rec709_px(from);
                    let shift = step(&self.scales[0], brightness) - brightness;
                    old.map(|v| v + shift)
                }
                Space::Rgb => std::array::from_fn(|c| step(&self.scales[c], old[c])),
                Space::Lab => {
                    let lab = to_lab(old);
                    from_lab(std::array::from_fn(|c| step(&self.scales[c], lab[c])))
                }
            };
            let colors = new_channels - usize::from(has_alpha);
            to[..colors].copy_from_slice(&new[..colors]);
            if has_alpha {
                to[new_channels - 1] = from[channels - 1];
            }
        });
        out
    }

    pub fn describe(&self) -> String {
        let names: &[&str] = match self.space {
            Space::Luma => &["brightness"],
            Space::Rgb => &["R", "G", "B"],
            Space::Lab => &["L", "a", "b"],
        };
        let method = match self.scales[0] {
            Scale::Moments { .. } => "mean and deviation",
            Scale::Equalize { .. } => "equalize",
        };
        let channels: Vec<String> =
            names.iter().zip(&self.scales).map(|(name, scale)| format!("{name} {}", scale.describe())).collect();
        format!("{method}: {}", channels.join("; "))
    }
}

/// The colour of a pixel; grey stands in for each colour.
#[inline]
fn rgb(p: &[f32]) -> [f32; 3] {
    if p.len() < 3 { [p[0]; 3] } else { [p[0], p[1], p[2]] }
}

fn finite(value: Option<f32>) -> Option<f32> {
    value.filter(|v| v.is_finite())
}

fn to_lab([r, g, b]: [f32; 3]) -> [f32; 3] {
    let (l, a, b, _) = Color { r, g, b, a: 1.0 }.to_lab();
    [l, a, b]
}

fn from_lab([l, a, b]: [f32; 3]) -> [f32; 3] {
    let color = Color::from_lab(l, a, b, 1.0);
    [color.r, color.g, color.b]
}

/// One set of parameters per photo of a list, or a single one. Never changed
/// once built, so the id identifies the content.
#[derive(Debug)]
pub struct ParameterList {
    id: String,
    sets: Vec<Arc<Parameters>>,
}

impl ParameterList {
    pub fn new(sets: Vec<Arc<Parameters>>) -> ParameterList {
        ParameterList { id: crate::get_id(), sets }
    }

    /// Differs for every list built; used the way an image's `change_id` is.
    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn sets(&self) -> &[Arc<Parameters>] {
        &self.sets
    }

    pub fn summary(&self) -> String {
        match self.sets.as_slice() {
            [] => "no parameters".to_string(),
            [one] => one.describe(),
            many => format!("parameters of {} photos", many.len()),
        }
    }

    /// Everything there is to read, one line per photo.
    pub fn describe(&self) -> String {
        if self.sets.len() < 2 {
            return self.summary();
        }
        let lines: Vec<String> =
            self.sets.iter().enumerate().map(|(i, set)| format!("{}   {}", i + 1, set.describe())).collect();
        lines.join("\n")
    }
}

/// Parameters are measured again when a graph is loaded, like all outputs, so
/// a saved graph does not carry them.
pub mod serde_empty {
    use super::ParameterList;
    use serde::{Deserialize, Deserializer, Serializer};
    use std::sync::Arc;

    pub fn serialize<S: Serializer>(_list: &Arc<ParameterList>, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_unit()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Arc<ParameterList>, D::Error> {
        <()>::deserialize(deserializer)?;
        Ok(Arc::new(ParameterList::new(vec![])))
    }
}

#[cfg(test)]
#[path = "histogram_tests.rs"]
mod tests;
