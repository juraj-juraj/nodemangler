use super::*;

const ALL: [(Method, bool); 4] = [
    (Method::Equalize, true),
    (Method::Equalize, false),
    (Method::MeanDeviation, true),
    (Method::MeanDeviation, false),
];

/// Uneven, repeatable values; `seed` picks a different picture.
fn picture(seed: u32, channels: u32, low: f32, high: f32) -> FloatImage {
    let mut state = seed.wrapping_mul(0x9E37_79B9) | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        f64::from(state) as f32 / u32::MAX as f32
    };
    let data = (0..64 * 64 * channels)
        .map(|i| if matches!(channels, 2 | 4) && i % channels == channels - 1 { 1.0 } else { low + (high - low) * next().powi(2) })
        .collect();
    FloatImage::from_raw(64, 64, channels, data).unwrap()
}

fn largest_difference(a: &FloatImage, b: &FloatImage) -> f32 {
    assert_eq!((a.dimensions(), a.channels()), (b.dimensions(), b.channels()));
    a.as_raw().iter().zip(b.as_raw()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

fn mean_and_deviation(values: &[f32]) -> (f32, f32) {
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    (mean, (values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / values.len() as f32).sqrt())
}

fn brightness(image: &FloatImage) -> Vec<f32> {
    image.pixels().map(luma::rec709_px).collect()
}

/// `image` with the look of `other`.
fn transfer(image: &FloatImage, other: &FloatImage, method: Method, color: bool) -> FloatImage {
    let normalized = Parameters::measure(image, method, color).normalize(image);
    Parameters::measure(other, method, color).denormalize(&normalized)
}

#[test]
fn a_picture_comes_back_with_its_own_parameters() {
    for channels in 1..=4 {
        let image = picture(1, channels, 0.1, 0.9);
        for (method, color) in ALL {
            let parameters = Parameters::measure(&image, method, color);
            let normalized = parameters.normalize(&image);
            assert!(largest_difference(&normalized, &image) > 0.1);
            let back = parameters.denormalize(&normalized);
            let off = largest_difference(&back, &image);
            assert!(off < 1e-3, "{channels} channels, {method:?}, color {color}: off by {off}");
        }
    }
}

#[test]
fn equalizing_makes_every_value_equally_common() {
    let image = picture(2, 3, 0.0, 0.7);
    let normalized = Parameters::measure(&image, Method::Equalize, true).normalize(&image);
    for c in 0..3 {
        let mut tenths = [0; 10];
        normalized.pixels().for_each(|p| tenths[((p[c] * 10.0) as usize).min(9)] += 1);
        assert!(tenths.iter().all(|n| (n - 410i32).abs() < 12), "{tenths:?}");
    }
}

#[test]
fn normalized_pictures_share_mean_and_deviation() {
    for image in [picture(3, 3, 0.0, 0.3), picture(4, 3, 0.5, 1.0)] {
        let normalized = Parameters::measure(&image, Method::MeanDeviation, false).normalize(&image);
        let (mean, deviation) = mean_and_deviation(&brightness(&normalized));
        assert!((mean - 0.5).abs() < 1e-3 && (deviation - 0.5 / 3.0).abs() < 1e-3, "{mean} {deviation}");
    }
}

/// Reinhard's formula: (value - mean) * other deviation / deviation + other mean.
#[test]
fn a_transfer_of_moments_follows_the_paper() {
    let (image, other) = (picture(5, 1, 0.1, 0.5), picture(6, 1, 0.4, 0.9));
    let result = transfer(&image, &other, Method::MeanDeviation, false);
    let (mean, deviation) = mean_and_deviation(image.as_raw());
    let (other_mean, other_deviation) = mean_and_deviation(other.as_raw());
    for (new, old) in result.as_raw().iter().zip(image.as_raw()) {
        let expected = (old - mean) * other_deviation / deviation + other_mean;
        assert!((new - expected).abs() < 1e-4, "{new} instead of {expected}");
    }
}

/// Matching the whole histogram puts the values of one picture in the order of
/// the other.
#[test]
fn an_equalizing_transfer_matches_the_whole_histogram() {
    let (image, other) = (picture(7, 3, 0.0, 1.0), picture(8, 3, 0.3, 0.6));
    let result = transfer(&image, &other, Method::Equalize, true);
    let channel = |image: &FloatImage, c: usize| {
        let mut values: Vec<(f32, usize)> = image.pixels().map(|p| p[c]).enumerate().map(|(i, v)| (v, i)).collect();
        values.sort_by(|a, b| a.0.total_cmp(&b.0));
        values
    };
    for c in 0..3 {
        let (source, target, new) = (channel(&image, c), channel(&other, c), channel(&result, c));
        for i in 0..source.len() {
            let got = result.as_raw()[source[i].1 * 3 + c];
            assert!((got - target[i].0).abs() < 2e-3, "rank {i}: {got} instead of {}", target[i].0);
            assert!((new[i].0 - got).abs() < 1e-6, "the order changed");
        }
    }
}

#[test]
fn brightness_leaves_the_colours_alone() {
    let (image, other) = (picture(9, 3, 0.2, 0.5), picture(10, 3, 0.4, 0.8));
    for method in [Method::Equalize, Method::MeanDeviation] {
        let result = transfer(&image, &other, method, false);
        for (new, old) in result.pixels().zip(image.pixels()) {
            assert!((new[0] - new[1] - (old[0] - old[1])).abs() < 1e-5);
            assert!((new[2] - new[1] - (old[2] - old[1])).abs() < 1e-5);
        }
        let (mean, _) = mean_and_deviation(&brightness(&result));
        assert!((mean - mean_and_deviation(&brightness(&other)).0).abs() < 2e-3);
    }
}

#[test]
fn a_flat_picture_causes_no_trouble() {
    let flat = FloatImage::from_pixel(8, 8, 3, &[0.3, 0.3, 0.3]);
    let other = picture(11, 3, 0.2, 0.9);
    for (method, color) in ALL {
        let same = transfer(&flat, &flat, method, color);
        assert!(largest_difference(&same, &flat) < 1e-3, "{method:?} {color}");
        assert!(transfer(&flat, &other, method, color).as_raw().iter().all(|v| (0.0..=1.0).contains(v)));
        assert!(transfer(&other, &flat, method, color).as_raw().iter().all(|v| v.is_finite()));
    }
}

#[test]
fn colour_reaches_a_grey_picture_and_leaves_a_coloured_one() {
    let grey = picture(12, 2, 0.1, 0.9);
    let mut orange = picture(13, 3, 0.1, 0.9);
    orange.pixels_mut().for_each(|p| p[2] *= 0.3);
    for method in [Method::Equalize, Method::MeanDeviation] {
        let colored = transfer(&grey, &orange, method, true);
        assert_eq!(colored.channels(), 4);
        let mean = |c: usize| colored.pixels().map(|p| p[c]).sum::<f32>() / 4096.0;
        assert!(mean(0) > mean(2) + 0.1, "{method:?}: {} {}", mean(0), mean(2));
        assert!(colored.pixels().all(|p| p[3] == 1.0));
        // Only its brightness: stays grey.
        assert_eq!(transfer(&grey, &orange, method, false).channels(), 2);
    }
    let faded = transfer(&orange, &grey, Method::MeanDeviation, true);
    assert!(faded.pixels().all(|p| (p[0] - p[1]).abs() < 0.01 && (p[2] - p[1]).abs() < 0.01));
}

#[test]
fn transparent_pixels_do_not_count() {
    let mut image = picture(14, 4, 0.2, 0.6);
    let solid = Parameters::measure(&image, Method::MeanDeviation, false).describe();
    let mut data = image.as_raw().to_vec();
    data.extend([1.0, 1.0, 1.0, 0.0].repeat(64 * 64));
    image = FloatImage::from_raw(64, 128, 4, data).unwrap();
    assert_eq!(Parameters::measure(&image, Method::MeanDeviation, false).describe(), solid);
    let nothing = FloatImage::new(4, 4, 4);
    for (method, color) in ALL {
        assert!(transfer(&nothing, &image, method, color).as_raw().iter().all(|v| v.is_finite()));
    }
}

/// Merged HDR pictures hold light far above 1, and some files hold NaN.
#[test]
fn values_above_white_survive_and_broken_ones_do_no_harm() {
    let mut image = picture(15, 3, 0.0, 40.0);
    image.as_raw_mut()[0] = f32::NAN;
    image.as_raw_mut()[4] = f32::INFINITY;
    for (method, color) in ALL {
        let back = transfer(&image, &image, method, color);
        let pairs = back.as_raw().iter().zip(image.as_raw()).skip(6);
        let off = pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(off < 0.2, "{method:?} {color}: {off} of 40");
    }
}

/// A few stars on a black sky: equalizing leaves them hardly any room.
#[test]
fn rare_values_survive_sixteen_bits() {
    let mut image = FloatImage::from_pixel(1000, 1000, 1, &[0.02]);
    for i in 0..100 {
        image.as_raw_mut()[i * 7919] = 0.1 + i as f32 * 0.009;
    }
    let parameters = Parameters::measure(&image, Method::Equalize, false);
    let mut normalized = parameters.normalize(&image);
    normalized.as_raw_mut().iter_mut().for_each(|v| *v = (*v * 65535.0).round() / 65535.0);
    let off = largest_difference(&parameters.denormalize(&normalized), &image);
    assert!(off < 0.01, "off by {off}");
}

#[test]
fn parameters_are_not_saved() {
    let image = picture(16, 3, 0.0, 1.0);
    let set = Arc::new(Parameters::measure(&image, Method::Equalize, true));
    let value = crate::value::Value::HistogramParameters(Arc::new(ParameterList::new(vec![set])));
    let saved = serde_json::to_string(&value).unwrap();
    assert!(saved.len() < 50, "{saved}");
    match serde_json::from_str(&saved).unwrap() {
        crate::value::Value::HistogramParameters(list) => assert!(list.sets().is_empty()),
        other => panic!("{other:?}"),
    }
}
