use super::*;
use crate::operations::images::photos::tests::{exposed, list_value, ramp, shoot, BRACKET_SIZE};
use crate::operations::Operation;

const CLASSIC: Clip = Clip { sigma: 2.5, by_median: false, rounds: 1, mean: true };
const ROBUST: Clip = Clip { by_median: true, ..CLASSIC };

fn flat(name: &str, time: f64, levels: &[u8], channels: u32) -> Photo {
    let mut photo =
        Photo::from_samples(name, levels.len() as u32 / channels, 1, channels, Samples::U8(levels.to_vec())).unwrap();
    photo.exposure = exposed(time);
    photo
}

async fn run(photos: Vec<Photo>, set: &[(usize, Value)]) -> (Vec<Photo>, String) {
    let mut inputs = OpImagePhotosSigmaStack::create_inputs();
    inputs[PHOTOS].value = list_value(photos);
    for (index, value) in set {
        inputs[*index].value = value.clone();
    }
    let response = OpImagePhotosSigmaStack::run(&mut inputs).await.unwrap();
    let mut values = response.responses.into_iter().map(|r| r.value);
    let (Some(Value::Photos(list)), Some(Value::Text(report))) = (values.next(), values.next()) else {
        panic!("expected photos and a report")
    };
    (list.photos().to_vec(), report)
}

fn level(photo: &Photo, i: usize) -> f32 {
    photo.row(0).unit(i) * 255.0
}

fn text(s: &str) -> Value {
    Value::Text(s.to_string())
}

/// Repeatable numbers that look random, 0-1.
fn random(seed: u32) -> impl FnMut() -> f32 {
    let mut state = seed.wrapping_mul(2654435761) | 1;
    move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) as f32 / (1 << 24) as f32
    }
}

fn sorted(mut values: Vec<f32>) -> Vec<f32> {
    values.sort_by(f32::total_cmp);
    values
}

/// Written out step by step the way the Python original did it.
fn by_the_book(values: &[f32], sigma: f32) -> f32 {
    let middle = median(&sorted(values.to_vec()));
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    let std = (values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / values.len() as f32).sqrt();
    let kept: Vec<f32> =
        values.iter().copied().filter(|v| *v >= middle - sigma * std && *v <= middle + sigma * std).collect();
    if kept.is_empty() { middle } else { kept.iter().sum::<f32>() / kept.len() as f32 }
}

#[test]
fn one_round_equals_the_textbook_method() {
    let mut next = random(1);
    for case in 0..2000 {
        let n = 1 + case % 30;
        let mut values: Vec<f32> = (0..n).map(|_| 0.4 + 0.05 * next()).collect();
        if case % 3 == 0 {
            values[0] = next();
        }
        for sigma in [0.5, 1.5, 2.5] {
            let expected = by_the_book(&values, sigma);
            let (value, _) = Clip { sigma, ..CLASSIC }.combine(&sorted(values.clone()), 1.0 / 255.0);
            assert!((value - expected).abs() < 1e-5, "{value} and {expected} for {values:?} at {sigma}");
        }
    }
}

#[test]
fn the_median_deviation_is_right_for_any_values() {
    let mut next = random(2);
    for case in 0..2000 {
        let n = 1 + case % 12;
        // Few different levels, so that equal values are common.
        let values = sorted((0..n).map(|_| (next() * 8.0).floor()).collect());
        let middle = median(&values);
        let distances = sorted(values.iter().map(|v| (v - middle).abs()).collect());
        let expected = TO_SIGMA * median(&distances);
        assert!((median_deviation(&values, middle) - expected).abs() < 1e-5, "{values:?}");
    }
}

#[test]
fn a_satellite_is_dropped() {
    let values = sorted(vec![0.20, 0.21, 0.19, 0.20, 0.21, 0.19, 0.20, 0.95]);
    let (value, dropped) = CLASSIC.combine(&values, 1.0 / 255.0);
    assert_eq!(dropped, 1);
    assert!((value - 0.2).abs() < 1e-3, "{value}");
}

/// The reason why there is a second kind of spread.
#[test]
fn few_photos_need_the_median_deviation() {
    let values = sorted(vec![0.20, 0.21, 0.19, 0.20, 0.95]);
    assert_eq!(CLASSIC.combine(&values, 1.0 / 255.0).1, 0);
    assert!(!CLASSIC.can_drop(5) && CLASSIC.can_drop(6));
    let (value, dropped) = ROBUST.combine(&values, 1.0 / 255.0);
    assert_eq!(dropped, 1);
    assert!((value - 0.2).abs() < 1e-3, "{value}");
}

#[test]
fn more_rounds_find_what_a_larger_outlier_was_hiding() {
    let mut values = vec![0.2; 20];
    values.extend([0.4, 1.0]);
    let one = CLASSIC.combine(&values, 1.0 / 255.0);
    let many = Clip { rounds: 5, ..CLASSIC }.combine(&values, 1.0 / 255.0);
    assert_eq!((one.1, many.1), (1, 2));
    assert!((many.0 - 0.2).abs() < 1e-6);
}

/// More than half of the values are equal, so their median deviation is zero.
#[test]
fn rounding_to_whole_levels_is_not_an_outlier() {
    let values: Vec<f32> = [100.0, 100.0, 100.0, 100.0, 101.0].iter().map(|v| v / 255.0).collect();
    assert_eq!(ROBUST.combine(&values, 1.0 / 255.0).1, 0);
}

#[tokio::test]
async fn averages_are_finer_than_eight_bits() {
    let (photos, _) = run(vec![flat("a", 1.0, &[100], 1), flat("b", 1.0, &[101], 1)], &[]).await;
    assert_eq!(photos[0].depth(), Depth::Sixteen);
    assert!((level(&photos[0], 0) - 100.5).abs() < 0.01);
}

#[tokio::test]
async fn every_exposure_gives_one_photo() {
    let list = vec![
        flat("long 1", 4.0, &[200], 1),
        flat("short 1", 1.0, &[50], 1),
        flat("long 2", 4.0, &[210], 1),
        flat("short 2", 1.0, &[60], 1),
        flat("alone", 16.0, &[250], 1),
    ];
    let (photos, report) = run(list, &[]).await;
    let found: Vec<(&str, f32, f64)> =
        photos.iter().map(|p| (p.name.as_str(), level(p, 0).round(), p.exposure.unwrap().time)).collect();
    assert_eq!(found, [("short 1", 55.0, 1.0), ("long 1", 205.0, 4.0), ("alone", 250.0, 16.0)]);
    assert!(report.starts_with("5 photos stacked into 3\n0.25x: 2 photos, "), "{report}");
    assert!(report.contains("4x: 1 photo, nothing to stack"), "{report}");
}

#[tokio::test]
async fn photos_without_exposure_are_stacked_together() {
    let mut list = vec![flat("a", 1.0, &[10], 1), flat("b", 4.0, &[20], 1)];
    list[1].exposure = None;
    let (photos, report) = run(list, &[]).await;
    assert_eq!(photos.len(), 1);
    assert!(report.contains("exposures unknown"), "{report}");
}

#[tokio::test]
async fn the_methods_differ_as_named() {
    // Median 20; the clipped mean and median ignore the 250.
    let list = || [10u8, 18, 20, 21, 29, 20, 22, 250].iter().map(|v| flat("p", 1.0, &[*v], 1)).collect::<Vec<_>>();
    for (method, expected) in [("sigma clipped mean", 20.0), ("sigma clipped median", 20.0), ("median", 20.5)] {
        let (photos, report) = run(list(), &[(METHOD, text(method))]).await;
        assert!((level(&photos[0], 0) - expected).abs() < 0.01, "{method}: {}", level(&photos[0], 0));
        assert_eq!(report.contains("dropped"), method != "median", "{report}");
    }
}

#[tokio::test]
async fn the_report_tells_when_there_are_too_few_photos() {
    let list = |n: usize| (0..n).map(|_| flat("p", 1.0, &[20], 1)).collect::<Vec<_>>();
    assert!(run(list(4), &[]).await.1.contains("too few"));
    assert!(run(list(2), &[]).await.1.contains("cannot tell"));
    assert!(!run(list(4), &[(SPREAD, text("median deviation"))]).await.1.contains("too few"));
    assert!(!run(list(8), &[]).await.1.contains("too few"));
}

#[tokio::test]
async fn grey_and_opaque_photos_mix_with_the_others() {
    let (photos, _) = run(vec![flat("a", 1.0, &[100, 0, 50, 55], 4), flat("b", 1.0, &[100], 1)], &[]).await;
    let px: Vec<f32> = (0..4).map(|i| level(&photos[0], i).round()).collect();
    assert_eq!(px, [100.0, 50.0, 75.0, 155.0]);
}

#[tokio::test]
async fn unusable_lists_are_errors() {
    for (photos, hint) in [(vec![flat("a", 1.0, &[1, 2], 1), flat("b", 1.0, &[1], 1)], "Align"), (vec![], "Connect")] {
        let mut inputs = OpImagePhotosSigmaStack::create_inputs();
        inputs[PHOTOS].value = list_value(photos);
        let error = OpImagePhotosSigmaStack::run(&mut inputs).await.unwrap_err();
        assert!(error.node_error.unwrap().contains(hint));
    }
}

/// 15 short photos stacked into one are still the most common exposure, so the
/// merged picture must not become brighter or darker.
#[tokio::test]
async fn stacking_first_does_not_change_what_a_merge_gives() {
    let mut list: Vec<Photo> = vec![];
    for (time, count) in [(1.0, 9), (4.0, 2), (16.0, 1)] {
        list.extend((0..count).map(|_| shoot("p", BRACKET_SIZE, time, |x, _| ramp(x) / 4.0)));
    }
    let (stacked, _) = run(list.clone(), &[]).await;
    assert_eq!(stacked.iter().map(|p| p.frames).collect::<Vec<_>>(), [9, 2, 1]);
    for operation in [Operation::OpImagePhotosMergeRobertson, Operation::OpImagePhotosMergeDebevec] {
        let mut images = vec![];
        for photos in [list.clone(), stacked.clone()] {
            let mut inputs = operation.create_inputs();
            inputs[0].value = list_value(photos);
            let response = operation.run(&mut inputs).await.unwrap();
            let Value::Image { data, .. } = response.responses[0].value.clone() else { panic!("expected an image") };
            images.push(data);
        }
        for x in (40..390).step_by(50) {
            let (a, b) = (images[0].get_pixel(x, 40)[0], images[1].get_pixel(x, 40)[0]);
            assert!((a / b - 1.0).abs() < 0.02, "{a} and {b} at {x}");
        }
    }
}
