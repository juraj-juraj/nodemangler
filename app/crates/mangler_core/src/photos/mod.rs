//! A list of photos carried along one connection.
//!
//! [`Value::Image`](crate::value::Value::Image) holds one picture as 32-bit
//! floats, which would cost about 12 bytes per pixel for every photo of a
//! burst. A [`Photo`] instead keeps the depth its file offered: 8 bits for a
//! JPEG, 16 for a camera RAW. Floats appear only where one is needed, one photo
//! at a time (see `operations::photo_map`) or in the merged result.

pub mod exposure;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use image::DynamicImage;
use rayon::prelude::*;

use crate::float_image::FloatImage;
use crate::luma;
use exposure::Exposure;

/// Bits per sample a photo is stored with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Depth {
    Eight,
    Sixteen,
    /// 16 bits spread over whatever range the photo has, for edited photos with
    /// values beyond black and white that a later edit may bring back.
    Fitted,
}

impl Depth {
    pub fn bytes(self) -> usize {
        match self {
            Depth::Eight => 1,
            Depth::Sixteen | Depth::Fitted => 2,
        }
    }

    pub fn bits(self) -> u32 {
        self.bytes() as u32 * 8
    }

    /// The coarsest depth that still holds `image`: 8 bits when every sample
    /// is one of the 256 levels an 8-bit file can contain.
    pub fn needed_by(image: &FloatImage) -> Depth {
        let is_level = |v: &f32| {
            let scaled = v * 255.0;
            (0.0..=255.0).contains(&scaled) && (scaled - scaled.round()).abs() < 1e-3
        };
        if image.as_slice().iter().all(is_level) { Depth::Eight } else { Depth::Sixteen }
    }
}

/// Where the 65536 steps of a [`Depth::Fitted`] photo lie.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fit {
    low: f32,
    step: f32,
}

impl Fit {
    /// From the lowest to the highest value, and at least from 0 to 1.
    fn to(image: &FloatImage) -> Fit {
        let values = image.as_slice().par_iter().filter(|v| v.is_finite());
        let (low, high) = values
            .fold(|| (0.0f32, 1.0f32), |(low, high), v| (low.min(*v), high.max(*v)))
            .reduce(|| (0.0, 1.0), |a, b| (a.0.min(b.0), a.1.max(b.1)));
        Fit { low, step: (high - low) / 65535.0 }
    }

    #[inline]
    pub fn store(self, value: f32) -> u16 {
        ((value - self.low) / self.step).round() as u16
    }

    #[inline]
    fn load(self, sample: u16) -> f32 {
        self.low + f32::from(sample) * self.step
    }
}

/// How a photo's numbers relate to the light that made them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    /// Whatever curve the camera applied. It has to be measured from photos of
    /// different exposure.
    Camera,
    /// Plain sRGB encoding, which can simply be undone.
    Srgb,
}

/// Interleaved samples, one variant per [`Depth`].
#[derive(Clone)]
pub enum Samples {
    U8(Vec<u8>),
    U16(Vec<u16>),
    Fitted(Fit, Vec<u16>),
}

/// A full, uncropped photo. Shared between the photos cut out of it.
struct Pixels {
    width: u32,
    height: u32,
    channels: u32,
    samples: Samples,
}

/// The part of a photo that is in use, in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Area {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// One photo of a [`PhotoList`]. Cloning and cropping share the pixels.
#[derive(Clone)]
pub struct Photo {
    /// File name without extension; names the file when a list is saved.
    pub name: String,
    pub exposure: Option<Exposure>,
    pub tone: Tone,
    /// How many photos were stacked to make this one; 1 as loaded. It counts
    /// that much when photos are merged.
    pub frames: u32,
    pixels: Arc<Pixels>,
    area: Area,
}

/// One row of a photo's samples, at the photo's own depth.
#[derive(Clone, Copy)]
pub enum Row<'a> {
    U8(&'a [u8]),
    U16(&'a [u16]),
    Fitted(Fit, &'a [u16]),
}

impl Row<'_> {
    /// Sample `i` as a float, where 0 is black and 1 is white.
    #[inline]
    pub fn unit(&self, i: usize) -> f32 {
        match self {
            Row::U8(row) => f32::from(row[i]) / 255.0,
            Row::U16(row) => f32::from(row[i]) / 65535.0,
            Row::Fitted(fit, row) => fit.load(row[i]),
        }
    }
}

/// Pixels are left out.
impl std::fmt::Debug for Photo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Photo({}, {} x {}, {} bit)", self.name, self.width(), self.height(), self.depth().bits())
    }
}

impl Photo {
    /// Wraps raw samples. `None` when their number does not match the size.
    pub fn from_samples(
        name: impl Into<String>,
        width: u32,
        height: u32,
        channels: u32,
        samples: Samples,
    ) -> Option<Photo> {
        let len = match &samples {
            Samples::U8(v) => v.len(),
            Samples::U16(v) | Samples::Fitted(_, v) => v.len(),
        };
        if len != width as usize * height as usize * channels as usize || !(1..=4).contains(&channels) {
            return None;
        }
        Some(Photo {
            name: name.into(),
            exposure: None,
            tone: Tone::Camera,
            frames: 1,
            pixels: Arc::new(Pixels { width, height, channels, samples }),
            area: Area { x: 0, y: 0, width, height },
        })
    }

    /// Stores a float image at `depth`. Values that do not fit are clipped.
    pub fn from_image(name: impl Into<String>, image: &FloatImage, depth: Depth) -> Photo {
        let samples = match depth {
            Depth::Eight => Samples::U8(
                image.as_slice().par_iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect(),
            ),
            Depth::Sixteen => Samples::U16(
                image.as_slice().par_iter().map(|v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16).collect(),
            ),
            Depth::Fitted => {
                let fit = Fit::to(image);
                Samples::Fitted(fit, image.as_slice().par_iter().map(|v| fit.store(*v)).collect())
            }
        };
        let (width, height) = image.dimensions();
        Photo::from_samples(name, width, height, image.channels(), samples)
            .expect("a FloatImage's buffer always matches its size")
    }

    /// Takes over a decoded file's samples without a detour through floats.
    pub fn from_dynamic(name: impl Into<String>, image: DynamicImage) -> Photo {
        let (width, height) = (image.width(), image.height());
        let (channels, samples) = match image {
            DynamicImage::ImageLuma8(b) => (1, Samples::U8(b.into_raw())),
            DynamicImage::ImageLumaA8(b) => (2, Samples::U8(b.into_raw())),
            DynamicImage::ImageRgb8(b) => (3, Samples::U8(b.into_raw())),
            DynamicImage::ImageRgba8(b) => (4, Samples::U8(b.into_raw())),
            DynamicImage::ImageLuma16(b) => (1, Samples::U16(b.into_raw())),
            DynamicImage::ImageLumaA16(b) => (2, Samples::U16(b.into_raw())),
            DynamicImage::ImageRgb16(b) => (3, Samples::U16(b.into_raw())),
            DynamicImage::ImageRgba16(b) => (4, Samples::U16(b.into_raw())),
            other => {
                return Photo::from_image(name, &FloatImage::from_dynamic(&other), Depth::Sixteen);
            }
        };
        Photo::from_samples(name, width, height, channels, samples)
            .expect("the image crate's buffer always matches its size")
    }

    pub fn width(&self) -> u32 {
        self.area.width
    }

    pub fn height(&self) -> u32 {
        self.area.height
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.area.width, self.area.height)
    }

    pub fn channels(&self) -> u32 {
        self.pixels.channels
    }

    /// Whether the last channel is transparency.
    pub fn has_alpha(&self) -> bool {
        matches!(self.pixels.channels, 2 | 4)
    }

    pub fn depth(&self) -> Depth {
        match self.pixels.samples {
            Samples::U8(_) => Depth::Eight,
            Samples::U16(_) => Depth::Sixteen,
            Samples::Fitted(..) => Depth::Fitted,
        }
    }

    /// Memory held by the pixels, including any part cropped away.
    pub fn bytes(&self) -> usize {
        let p = &self.pixels;
        p.width as usize * p.height as usize * p.channels as usize * self.depth().bytes()
    }

    /// A part of this photo that shares its pixels. `area` is relative to the
    /// current one and is cut to fit inside it.
    pub fn cropped(&self, area: Area) -> Photo {
        let x = area.x.min(self.area.width.saturating_sub(1));
        let y = area.y.min(self.area.height.saturating_sub(1));
        Photo {
            area: Area {
                x: self.area.x + x,
                y: self.area.y + y,
                width: area.width.clamp(1, self.area.width - x),
                height: area.height.clamp(1, self.area.height - y),
            },
            ..self.clone()
        }
    }

    /// The samples of row `y`, `width * channels` of them.
    #[inline]
    pub fn row(&self, y: u32) -> Row<'_> {
        let ch = self.pixels.channels as usize;
        let start = ((self.area.y + y) as usize * self.pixels.width as usize + self.area.x as usize) * ch;
        let range = start..start + self.area.width as usize * ch;
        match &self.pixels.samples {
            Samples::U8(v) => Row::U8(&v[range]),
            Samples::U16(v) => Row::U16(&v[range]),
            Samples::Fitted(fit, v) => Row::Fitted(*fit, &v[range]),
        }
    }

    pub fn to_image(&self) -> FloatImage {
        let (width, height) = self.dimensions();
        let mut out = FloatImage::new(width, height, self.channels());
        let stride = width as usize * self.channels() as usize;
        out.as_raw_mut().par_chunks_mut(stride.max(1)).enumerate().for_each(|(y, dst)| {
            match self.row(y as u32) {
                Row::U8(src) => dst.iter_mut().zip(src).for_each(|(d, s)| *d = f32::from(*s) / 255.0),
                Row::U16(src) => dst.iter_mut().zip(src).for_each(|(d, s)| *d = f32::from(*s) / 65535.0),
                Row::Fitted(fit, src) => dst.iter_mut().zip(src).for_each(|(d, s)| *d = fit.load(*s)),
            }
        });
        out
    }

    /// Brightness 0-1 of every pixel, row by row.
    pub fn luma(&self) -> Vec<f32> {
        let width = self.width() as usize;
        let ch = self.channels() as usize;
        let mut out = vec![0.0; width * self.height() as usize];
        out.par_chunks_mut(width.max(1)).enumerate().for_each(|(y, dst)| {
            let row = self.row(y as u32);
            for (x, d) in dst.iter_mut().enumerate() {
                let i = x * ch;
                *d = if ch < 3 {
                    row.unit(i)
                } else {
                    luma::rec709(row.unit(i), row.unit(i + 1), row.unit(i + 2))
                };
            }
        });
        out
    }

    /// A small RGBA preview that fits `max_width` x `max_height`.
    ///
    /// Each output pixel averages at most 16 spread-out samples, so previewing
    /// a whole list stays cheap at any photo size.
    pub fn preview(&self, max_width: u32, max_height: u32) -> image::RgbaImage {
        let (w, h) = self.dimensions();
        let scale = (f64::from(max_width) / f64::from(w)).min(f64::from(max_height) / f64::from(h)).min(1.0);
        let size = |v: u32| ((f64::from(v) * scale).round() as u32).max(1);
        let (out_w, out_h) = (size(w), size(h));
        let ch = self.channels() as usize;
        let taps = ((1.0 / scale).round() as u32).clamp(1, 4);
        image::RgbaImage::from_fn(out_w, out_h, |ox, oy| {
            let mut sum = [0.0f32; 4];
            for ty in 0..taps {
                let y = ((f64::from(oy) + (f64::from(ty) + 0.5) / f64::from(taps)) * f64::from(h) / f64::from(out_h)) as u32;
                let row = self.row(y.min(h - 1));
                for tx in 0..taps {
                    let x = ((f64::from(ox) + (f64::from(tx) + 0.5) / f64::from(taps)) * f64::from(w) / f64::from(out_w)) as u32;
                    let i = x.min(w - 1) as usize * ch;
                    let alpha = if self.has_alpha() { row.unit(i + ch - 1) } else { 1.0 };
                    for c in 0..3 {
                        sum[c] += row.unit(if ch < 3 { i } else { i + c }) * alpha;
                    }
                    sum[3] += alpha;
                }
            }
            let to_u8 = |v: f32| (v * 255.0).round().clamp(0.0, 255.0) as u8;
            let alpha = sum[3].max(1e-6);
            let n = (taps * taps) as f32;
            image::Rgba([to_u8(sum[0] / alpha), to_u8(sum[1] / alpha), to_u8(sum[2] / alpha), to_u8(sum[3] / n)])
        })
    }
}

/// Photos in a fixed order. Never changed once built, so the id identifies the
/// content.
pub struct PhotoList {
    id: String,
    photos: Vec<Photo>,
}

impl PhotoList {
    pub fn new(photos: Vec<Photo>) -> PhotoList {
        PhotoList { id: crate::get_id(), photos }
    }

    /// Differs for every list built; used the way an image's `change_id` is.
    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn photos(&self) -> &[Photo] {
        &self.photos
    }

    pub fn len(&self) -> usize {
        self.photos.len()
    }

    pub fn is_empty(&self) -> bool {
        self.photos.is_empty()
    }

    /// Memory held by all the photos.
    pub fn bytes(&self) -> usize {
        self.photos.iter().map(Photo::bytes).sum()
    }

    /// One line for the UI and the command line, such as
    /// `25 photos, 3984 x 2656, 8 bit, 757 MB`.
    pub fn summary(&self) -> String {
        let Some(first) = self.photos.first() else {
            return "no photos".to_string();
        };
        let same = |f: fn(&Photo) -> (u32, u32)| self.photos.iter().all(|p| f(p) == f(first));
        let size = if same(Photo::dimensions) {
            format!("{} x {}", first.width(), first.height())
        } else {
            "different sizes".to_string()
        };
        let depth = if self.photos.iter().all(|p| p.depth().bits() == first.depth().bits()) {
            format!("{} bit", first.depth().bits())
        } else {
            "8 and 16 bit".to_string()
        };
        let plural = if self.len() == 1 { "" } else { "s" };
        format!("{} photo{plural}, {size}, {depth}, {:.0} MB", self.len(), self.bytes() as f64 / 1e6)
    }

    /// Up to nine photos side by side, for the node's thumbnail.
    pub fn contact_sheet(&self, width: u32, height: u32) -> image::RgbaImage {
        let mut sheet = image::RgbaImage::new(width, height);
        let shown = self.len().min(9);
        let columns = (1..=3).find(|c| c * c >= shown).unwrap_or(3) as u32;
        let (cell_w, cell_h) = (width / columns, height / columns);
        let previews: Vec<image::RgbaImage> =
            self.photos[..shown].par_iter().map(|p| p.preview(cell_w - 2, cell_h - 2)).collect();
        // Rows are packed by the photos' own height, not the square cell's, so
        // wide photos do not leave empty bands between them.
        let row_h = previews.iter().map(|p| p.height() + 2).max().unwrap_or(cell_h);
        let rows = (shown as u32).div_ceil(columns);
        let top = (height - (row_h * rows).min(height)) / 2;
        for (i, preview) in previews.iter().enumerate() {
            let (column, row) = (i as u32 % columns, i as u32 / columns);
            let x = column * cell_w + (cell_w - preview.width()) / 2;
            let y = top + row * row_h + (row_h - preview.height()) / 2;
            image::imageops::replace(&mut sheet, preview, i64::from(x), i64::from(y));
        }
        sheet
    }
}

/// Runs `work` for `0..count` on up to `workers` threads and returns the
/// results in order, or the first error.
///
/// Whole photos are decoded or held as floats inside `work`, so the number of
/// threads is what bounds the memory in flight. Rayon cannot promise that: a
/// thread waiting inside one photo may pick up another.
pub fn map_limited<T: Send, E: Send>(
    count: usize,
    workers: usize,
    work: impl Fn(usize) -> Result<T, E> + Sync,
) -> Result<Vec<T>, E> {
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let results: Vec<Mutex<Option<Result<T, E>>>> = (0..count).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..workers.clamp(1, count.max(1)) {
            scope.spawn(|| {
                while !failed.load(Ordering::Relaxed) {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= count {
                        break;
                    }
                    let result = work(i);
                    if result.is_err() {
                        failed.store(true, Ordering::Relaxed);
                    }
                    *results[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
                }
            });
        }
    });
    let mut done = Vec::with_capacity(count);
    let mut error = None;
    for result in results {
        match result.into_inner().unwrap_or_else(|e| e.into_inner()) {
            Some(Ok(value)) => done.push(value),
            Some(Err(e)) => error = error.or(Some(e)),
            None => {}
        }
    }
    match error {
        Some(e) => Err(e),
        None => Ok(done),
    }
}

/// Pixels are left out: a list prints as its summary.
impl std::fmt::Debug for PhotoList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PhotoList({})", self.summary())
    }
}

/// Saves a list as nothing and loads it as an empty one: photos are read again
/// from their files, never stored in a graph.
pub mod serde_empty {
    use super::PhotoList;
    use serde::{Deserialize, Deserializer, Serializer};
    use std::sync::Arc;

    pub fn serialize<S: Serializer>(_list: &Arc<PhotoList>, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_unit()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Arc<PhotoList>, D::Error> {
        <()>::deserialize(deserializer)?;
        Ok(Arc::new(PhotoList::new(vec![])))
    }
}

#[cfg(test)]
#[path = "photos_tests.rs"]
mod tests;
