use super::*;
use crate::operations::images::photos::response::observe;
use crate::operations::images::photos::response::tests::{photo, worst_error};
use crate::operations::images::photos::tests::{bracket, list_value, ramp, shoot, BRACKET_SIZE};
use crate::photos::Tone;

async fn run(photos: Vec<Photo>) -> (FloatImage, String) {
    let mut inputs = OpImagePhotosMergeDebevec::create_inputs();
    inputs[PHOTOS].value = list_value(photos);
    let response = OpImagePhotosMergeDebevec::run(&mut inputs).await.unwrap();
    let mut values = response.responses.into_iter().map(|r| r.value);
    let (Some(Value::Image { data, .. }), Some(Value::Text(report))) = (values.next(), values.next()) else {
        panic!("expected an image and a report")
    };
    ((*data).clone(), report)
}

fn measured(photos: &[Photo], times: &[f64], lambda: f64) -> Vec<f32> {
    solve(&observe(photos, times).unwrap(), lambda).unwrap()
}

#[test]
fn a_cameras_curve_is_recovered_from_three_exposures() {
    let times = [0.25, 1.0, 4.0];
    let photos: Vec<Photo> = times.iter().map(|t| photo(*t, 0.0, 0)).collect();
    let error = worst_error(&measured(&photos, &times, 10.0));
    assert!(error < 0.06, "off by {:.1} %", error * 100.0);
}

#[test]
fn noise_does_not_bend_the_curve() {
    let times = [0.25, 0.25, 1.0, 1.0, 4.0, 4.0];
    let photos: Vec<Photo> = times.iter().enumerate().map(|(i, t)| photo(*t, 0.03, i as u32 + 1)).collect();
    let levels = measured(&photos, &times, 10.0);
    let error = worst_error(&levels);
    assert!(error < 0.08, "off by {:.1} %", error * 100.0);
    assert!(levels.windows(2).all(|p| p[1] >= p[0]));
}

#[tokio::test]
async fn an_exposure_series_becomes_light() {
    for (tone, allowed) in [(Tone::Srgb, 0.06), (Tone::Camera, 0.15)] {
        let (image, report) = run(bracket(tone)).await;
        for x in (30..370).step_by(20) {
            let error = f64::from(image.get_pixel(x, 40)[0]) / ramp(f64::from(x) + 0.5) - 1.0;
            assert!(error.abs() < allowed, "{tone:?} at {x}: {:.1} %\n{report}", error * 100.0);
        }
        assert!(report.contains("linear light"), "{report}");
    }
}

#[tokio::test]
async fn black_and_white_everywhere_stay_the_darkest_and_brightest() {
    let see = |x: f64, _: f64| if x < 100.0 { 0.0 } else if x > 300.0 { 1000.0 } else { 0.2 };
    let photos = [0.5, 1.0, 2.0].map(|t| shoot("p", BRACKET_SIZE, t, see)).to_vec();
    let (image, _) = run(photos).await;
    let at = |x: u32| image.get_pixel(x, 40)[0];
    assert!(image.as_slice().iter().all(|v| v.is_finite()));
    assert_eq!(at(20), 0.0);
    assert!(at(380) > at(200) && at(200) > 0.1);
}

#[tokio::test]
async fn one_exposure_is_not_an_error() {
    let photos = vec![shoot("a", (16, 16), 1.0, |_, _| 0.2), shoot("b", (16, 16), 1.0, |_, _| 0.2)];
    let (image, report) = run(photos).await;
    assert!((image.get_pixel(8, 8)[0] - 0.2).abs() < 0.01);
    assert!(report.contains("takes photos of different exposure"), "{report}");
}

#[test]
fn a_known_system_is_solved_and_an_open_one_refused() {
    let x = solve_symmetric(vec![4.0, 2.0, 2.0, 3.0], vec![10.0, 8.0]).unwrap();
    assert!((x[0] - 1.75).abs() < 1e-12 && (x[1] - 1.5).abs() < 1e-12, "{x:?}");
    assert!(solve_symmetric(vec![1.0, 1.0, 1.0, 1.0], vec![1.0, 1.0]).is_none());
}

#[tokio::test]
async fn an_empty_list_is_an_error() {
    let mut inputs = OpImagePhotosMergeDebevec::create_inputs();
    let error = OpImagePhotosMergeDebevec::run(&mut inputs).await.unwrap_err();
    assert_eq!(error.input_errors[0].0, PHOTOS);
}
