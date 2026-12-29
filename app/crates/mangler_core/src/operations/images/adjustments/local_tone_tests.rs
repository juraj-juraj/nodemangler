use super::*;

const METHODS: [Method; 3] = [Method::LocalLaplacian, Method::DomainTransform, Method::Histogram];

fn settings(method: Method) -> Settings {
    Settings { method, detail: 1.0, compression: 0.5, range: 10.0, gain: 1.0 }
}

/// Neutral settings: nothing but the brightness level may change.
fn neutral(method: Method) -> Settings {
    // Darkened, so that no colour is cut off at white.
    Settings { compression: 0.0, range: 30.0, gain: 0.5, ..settings(method) }
}

/// A dark and a bright half, both with the same fine pattern (in ratios).
fn halves(ratio: f32) -> FloatImage {
    let mut image = FloatImage::new(256, 128, 3);
    for y in 0..128 {
        for x in 0..256 {
            let base = if x < 128 { 0.8 / ratio } else { 0.8 };
            let v = base * (0.1 * ((x + y) as f32 * 0.8).sin()).exp();
            image.put_pixel(x, y, &[v, v * 0.7, v * 0.4]);
        }
    }
    image
}

fn grid(image: &FloatImage) -> Grid {
    let data = image.pixels().map(|p| luma::rec709_px(p).ln()).collect();
    Grid { width: image.width() as usize, height: image.height() as usize, data }
}

fn light(image: &FloatImage, x: u32) -> f32 {
    (20..108).map(|y| luma::rec709_px(image.get_pixel(x, y))).sum::<f32>() / 88.0
}

/// Contrast of the fine pattern around column `x`, as a ratio.
fn pattern(image: &FloatImage, x: u32) -> f32 {
    let values: Vec<f32> = (40..80).map(|y| luma::rec709_px(image.get_pixel(x, y))).collect();
    values.iter().copied().fold(0.0, f32::max) / values.iter().copied().fold(f32::MAX, f32::min)
}

#[test]
fn neutral_settings_only_change_the_level() {
    for method in METHODS {
        let original = halves(100.0);
        let mut image = original.clone();
        apply(&mut image, &neutral(method));
        let level = image.get_pixel(200, 60)[0] / original.get_pixel(200, 60)[0];
        for (a, b) in image.pixels().zip(original.pixels()) {
            if b[0] * level < 0.98 {
                assert!((a[0] / (b[0] * level) - 1.0).abs() < 0.01, "{method:?}: {} and {}", a[0], b[0] * level);
            }
        }
    }
}

#[test]
fn a_large_range_is_compressed_and_its_detail_kept() {
    for method in [Method::LocalLaplacian, Method::DomainTransform] {
        let original = halves(1000.0);
        let mut image = original.clone();
        apply(&mut image, &settings(method));
        let ratio = |i: &FloatImage| light(i, 192) / light(i, 64);
        assert!(ratio(&image) < ratio(&original) / 10.0, "{method:?} left {}", ratio(&image));
        for x in [64, 192] {
            let (after, before) = (pattern(&image, x), pattern(&original, x));
            assert!((after / before - 1.0).abs() < 0.06, "{method:?} at {x}: {before} became {after}");
        }
    }
}

#[test]
fn more_detail_strengthens_the_pattern_and_less_weakens_it() {
    for method in [Method::LocalLaplacian, Method::DomainTransform] {
        let result = |detail: f32| {
            let mut image = halves(10.0);
            apply(&mut image, &Settings { detail, gain: 0.5, ..neutral(method) });
            pattern(&image, 192)
        };
        let (less, same, more) = (result(0.4), result(1.0), result(2.0));
        assert!(less < same * 0.95 && more > same * 1.05, "{method:?}: {less} {same} {more}");
    }
}

/// Next to a strong edge a halo would show as a dip or a bump.
#[test]
fn edges_get_no_halo() {
    let mut image = FloatImage::new(256, 64, 1);
    for y in 0..64 {
        for x in 0..256 {
            image.put_pixel(x, y, &[if x < 128 { 0.001 } else { 1.0 }]);
        }
    }
    for (method, allowed) in [(Method::LocalLaplacian, 0.12), (Method::DomainTransform, 0.12), (Method::Histogram, 0.01)] {
        let mut result = image.clone();
        apply(&mut result, &Settings { gain: 0.5, ..settings(method) });
        for (near, far) in [(120, 30), (135, 220)] {
            let change = result.get_pixel(near, 32)[0] / result.get_pixel(far, 32)[0] - 1.0;
            assert!(change.abs() < allowed, "{method:?} at {near}: {:.1} %", change * 100.0);
        }
    }
}

#[test]
fn the_range_limits_the_contrast_of_the_result() {
    for method in METHODS {
        let mut image = halves(10_000.0);
        apply(&mut image, &Settings { compression: 0.0, range: 6.0, ..settings(method) });
        let stops = (light(&image, 192) / light(&image, 64)).log2();
        assert!(stops > 3.0 && stops < 6.5, "{method:?}: {stops} stops");
    }
}

#[test]
fn colours_keep_their_ratios_and_alpha_its_value() {
    for method in METHODS {
        let mut image = FloatImage::new(64, 64, 4);
        for (i, px) in image.pixels_mut().enumerate() {
            let v = 0.001 + i as f32 / 4096.0;
            px.copy_from_slice(&[v, v * 0.5, v * 0.25, 0.3]);
        }
        apply(&mut image, &Settings { gain: 0.5, ..settings(method) });
        for px in image.pixels() {
            assert_eq!(px[3], 0.3);
            assert!((px[1] / px[0] - 0.5).abs() < 1e-3 && (px[2] / px[0] - 0.25).abs() < 1e-3, "{method:?} {px:?}");
        }
    }
}

#[test]
fn odd_images_stay_finite() {
    for method in METHODS {
        for (w, h) in [(1, 1), (1, 9), (7, 3), (129, 65)] {
            for value in [0.0, 1e-12, 0.5, 40.0, -1.0] {
                let mut image = FloatImage::from_pixel(w, h, 3, &[value; 3]);
                apply(&mut image, &settings(method));
                assert!(image.as_slice().iter().all(|v| v.is_finite() && *v <= 1.0), "{method:?} {w}x{h} {value}");
            }
        }
    }
}

#[test]
fn a_pyramid_adds_up_to_the_image_again() {
    let image = Grid { width: 37, height: 22, data: (0..37 * 22).map(|i| ((i * i) % 97) as f32).collect() };
    let result = local_laplacian(&image, 1.0, 1.0);
    for (a, b) in result.iter().zip(&image.data) {
        assert!((a - b).abs() < 1e-2, "{a} and {b}");
    }
}

#[test]
fn flat_areas_survive_shrinking_and_enlarging() {
    let flat = Grid { width: 9, height: 6, data: vec![3.0; 54] };
    let small = reduced(&flat);
    assert_eq!((small.width, small.height), (5, 3));
    let large = enlarged(&small, 9, 6);
    assert!(small.data.iter().chain(&large.data).all(|v| (v - 3.0).abs() < 1e-5));
}

#[test]
fn rows_and_columns_swap() {
    assert_eq!(transposed(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    let large: Vec<f32> = (0..70 * 41).map(|i| i as f32).collect();
    assert_eq!(transposed(&transposed(&large, 70), 41), large);
}

#[test]
fn smoothing_stops_at_edges() {
    let mut image = halves(1000.0);
    for px in image.pixels_mut() {
        px[1] = px[0];
        px[2] = px[0];
    }
    let grid = grid(&image);
    let base = smoothed(&grid, 25.0, 1.34);
    let row = &base[60 * 256..61 * 256];
    let ripple = |r: &[f32]| r.iter().copied().fold(f32::MIN, f32::max) - r.iter().copied().fold(f32::MAX, f32::min);
    assert!(ripple(&row[20..100]) < 0.1, "the pattern (0.2) is smoothed away: {}", ripple(&row[20..100]));
    assert!(row[132] - row[123] > 0.95 * 1000f32.ln(), "the edge stays");
}

/// The point of the linear ceiling: contrast is taken away, never added.
#[test]
fn the_histogram_curve_never_exceeds_the_scenes_contrast() {
    // Nearly everything has the same brightness, which plain equalisation
    // would stretch over the whole range.
    let mut data = vec![0.0f32; 128 * 128];
    for (i, v) in data.iter_mut().enumerate() {
        *v = if i % 10 == 0 { -12.0 * (i as f32 / 16384.0) } else { -5.0 + 0.001 * (i % 7) as f32 };
    }
    let image = Grid { width: 128, height: 128, data };
    let result = histogram(&image, 4.0);
    let mut pairs: Vec<(f32, f32)> = image.data.iter().copied().zip(result).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    for pair in pairs.windows(2) {
        let (rise, was) = (pair[1].1 - pair[0].1, pair[1].0 - pair[0].0);
        assert!(rise >= -1e-5 && rise <= was * 1.03 + 1e-4, "{was} became {rise}");
    }
}
