use super::*;

fn measure(photos: &[Photo], exposures: &[f64]) -> Option<Vec<f32>> {
    solve(&observe(photos, exposures)?)
}
use crate::operations::images::photos::tests::exposed;
use crate::photos::Samples;

/// A camera that adds contrast on top of sRGB, as most do.
fn camera(light: f32) -> f32 {
    let s = linear_to_srgb(light.clamp(0.0, 1.0));
    0.5 * s + 0.5 * s * s * (3.0 - 2.0 * s)
}

/// The light that `camera` turns into `value`.
fn undo(value: f32) -> f32 {
    let (mut low, mut high) = (0.0f32, 1.0f32);
    for _ in 0..40 {
        let middle = (low + high) / 2.0;
        if camera(middle) < value { low = middle } else { high = middle }
    }
    (low + high) / 2.0
}

/// Light rising by equal ratios from left to right, with some noise.
pub fn photo(time: f64, noise: f32, seed: u32) -> Photo {
    let (w, h) = (512u32, 128u32);
    let samples = (0..w * h)
        .map(|i| {
            let light = 0.002 * 1000f32.powf((i % w) as f32 / w as f32) * time as f32;
            let random = (i.wrapping_mul(2654435761).wrapping_add(seed.wrapping_mul(977))) >> 16 & 0xffff;
            let noise = noise * (random as f32 / 65535.0 - 0.5);
            ((camera(light) + noise) * 255.0).round().clamp(0.0, 255.0) as u8
        })
        .collect();
    let mut photo = Photo::from_samples("p", w, h, 1, Samples::U8(samples)).unwrap();
    photo.exposure = exposed(time);
    photo
}

pub fn worst_error(levels: &[f32]) -> f32 {
    // Compared as ratios to one level, since the overall scale is arbitrary.
    let scale = undo(128.0 / 255.0) / levels[128];
    (16..=240)
        .map(|i| (levels[i] * scale / undo(i as f32 / 255.0) - 1.0).abs())
        .fold(0.0, f32::max)
}

#[test]
fn a_cameras_curve_is_recovered_from_three_exposures() {
    let times = [0.5, 1.0, 2.0];
    let photos: Vec<Photo> = times.iter().map(|t| photo(*t, 0.0, 0)).collect();
    let error = worst_error(&measure(&photos, &times).unwrap());
    assert!(error < 0.05, "off by {:.1} %", error * 100.0);
}

#[test]
fn noise_does_not_bend_the_shadows() {
    let times = [0.5, 0.5, 1.0, 1.0, 2.0, 2.0];
    let photos: Vec<Photo> = times.iter().enumerate().map(|(i, t)| photo(*t, 0.03, i as u32 + 1)).collect();
    let error = worst_error(&measure(&photos, &times).unwrap());
    assert!(error < 0.06, "off by {:.1} %", error * 100.0);
}

#[test]
fn the_curve_rises_throughout() {
    let times = [1.0, 4.0];
    let levels = measure(&[photo(1.0, 0.02, 1), photo(4.0, 0.02, 2)], &times).unwrap();
    assert_eq!(levels.len(), 256);
    assert!(levels.windows(2).all(|p| p[1] > p[0]), "{levels:?}");
}

#[test]
fn there_is_nothing_to_measure_in_black_or_white_photos() {
    let flat = |v: u8| Photo::from_samples("f", 64, 64, 1, Samples::U8(vec![v; 4096])).unwrap();
    assert!(measure(&[flat(0), flat(0)], &[1.0, 2.0]).is_none());
    assert!(measure(&[flat(255), flat(255)], &[1.0, 2.0]).is_none());
}

#[test]
fn values_and_light_convert_back_and_forth() {
    let measured = Curve::Measured((0..256).map(|i| (i as f32 / 255.0).powi(2) + i as f32 * 1e-5).collect());
    for curve in [Curve::Srgb, measured] {
        for value in [0.0, 0.1, 0.5, 0.8, 1.0] {
            assert!((curve.value(curve.light(value)) - value).abs() < 1e-3, "{curve:?} at {value}");
        }
    }
}

#[test]
fn black_and_near_white_are_not_trusted() {
    assert_eq!(trust(0.0), 0.0);
    assert_eq!(trust(1.0), 0.0);
    assert_eq!(trust(0.97), 0.0);
    assert!(trust(0.48) > 0.999 && trust(0.2) > 0.1);
}
