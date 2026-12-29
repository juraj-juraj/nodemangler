//! How much light each photo recorded, read from its metadata.

use std::path::Path;

/// The camera settings that decide a photo's brightness.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Exposure {
    /// Shutter time in seconds.
    pub time: f64,
    pub iso: Option<f64>,
    /// `None` when the lens did not report one (adapted and manual lenses
    /// write 0).
    pub f_number: Option<f64>,
}

/// Reads shutter time, ISO and aperture, or `None` when there is no usable
/// shutter time.
pub fn read_exposure(path: &Path) -> Option<Exposure> {
    #[cfg(feature = "raw")]
    if crate::operations::images::inputs::file::is_raw_file(path) {
        return read_raw_exposure(path);
    }
    let file = std::fs::File::open(path).ok()?;
    let data = exif::Reader::new().read_from_container(&mut std::io::BufReader::new(file)).ok()?;
    let rational = |tag| match &data.get_field(tag, exif::In::PRIMARY)?.value {
        exif::Value::Rational(v) => v.first().map(|r| r.to_f64()),
        _ => None,
    };
    let iso = data
        .get_field(exif::Tag::PhotographicSensitivity, exif::In::PRIMARY)
        .and_then(|f| f.value.get_uint(0))
        .map(f64::from);
    build(rational(exif::Tag::ExposureTime), iso, rational(exif::Tag::FNumber))
}

/// Camera RAW containers go through rawler, which also understands the ones
/// that are not TIFF-based (CR3, RAF).
#[cfg(feature = "raw")]
fn read_raw_exposure(path: &Path) -> Option<Exposure> {
    use rawler::{decoders::RawDecodeParams, rawsource::RawSource};
    let source = RawSource::new(path).ok()?;
    let decoder = rawler::get_decoder(&source).ok()?;
    let exif = decoder.raw_metadata(&source, &RawDecodeParams::default()).ok()?.exif;
    let rational = |r: rawler::formats::tiff::Rational| f64::from(r.n) / f64::from(r.d);
    let iso = exif
        .iso_speed_ratings
        .filter(|&v| v > 0 && v < u16::MAX)
        .map(f64::from)
        .or(exif.recommended_exposure_index.map(f64::from))
        .or(exif.iso_speed.map(f64::from));
    build(exif.exposure_time.map(rational), iso, exif.fnumber.map(rational))
}

/// Drops the zeros and infinities cameras write for "not recorded".
fn build(time: Option<f64>, iso: Option<f64>, f_number: Option<f64>) -> Option<Exposure> {
    let positive = |v: Option<f64>| v.filter(|v| v.is_finite() && *v > 0.0);
    Some(Exposure { time: positive(time)?, iso: positive(iso), f_number: positive(f_number) })
}

/// How bright each photo is relative to the `reference` one, which becomes 1:
/// shutter x ISO x aperture area.
///
/// `None` when a shutter time or ISO is missing from only some of the photos,
/// because a guess would scale those wrongly. A missing aperture is ignored
/// instead: it means a manual lens, which nobody can assume was changed.
pub fn relative_exposures(exposures: &[Option<Exposure>], reference: usize) -> Option<Vec<f64>> {
    let all = exposures.iter().copied().collect::<Option<Vec<Exposure>>>()?;
    let with_iso = all.iter().filter(|e| e.iso.is_some()).count();
    if all.is_empty() || (with_iso != 0 && with_iso != all.len()) {
        return None;
    }
    let use_aperture = all.iter().all(|e| e.f_number.is_some());
    let light: Vec<f64> = all
        .iter()
        .map(|e| {
            let aperture = if use_aperture { e.f_number.unwrap_or(1.0) } else { 1.0 };
            e.time * e.iso.unwrap_or(1.0) / (aperture * aperture)
        })
        .collect();
    Some(light.iter().map(|l| l / light[reference]).collect())
}

#[cfg(test)]
#[path = "exposure_tests.rs"]
mod tests;
