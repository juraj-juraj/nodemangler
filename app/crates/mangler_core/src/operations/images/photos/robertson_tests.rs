use super::*;
use crate::operations::images::photos::tests::{bracket, exposed, list_value, ramp, shoot, BRACKET_SIZE};
use crate::photos::{Samples, Tone};

async fn run(photos: Vec<Photo>, method: &str) -> (FloatImage, String) {
    let mut inputs = OpImagePhotosMergeRobertson::create_inputs();
    inputs[PHOTOS].value = list_value(photos);
    inputs[METHOD].value = Value::Text(method.to_string());
    let response = OpImagePhotosMergeRobertson::run(&mut inputs).await.unwrap();
    let mut values = response.responses.into_iter().map(|r| r.value);
    let (Some(Value::Image { data, .. }), Some(Value::Text(report))) = (values.next(), values.next()) else {
        panic!("expected an image and a report")
    };
    ((*data).clone(), report)
}

fn flat(levels: &[u8], channels: u32) -> Photo {
    Photo::from_samples("flat", levels.len() as u32 / channels, 1, channels, Samples::U8(levels.to_vec())).unwrap()
}

#[tokio::test]
async fn equal_photos_are_simply_averaged() {
    let (image, report) = run(vec![flat(&[10, 20], 1), flat(&[20, 60], 1)], "average").await;
    let levels: Vec<f32> = image.as_slice().iter().map(|v| v * 255.0).collect();
    assert!((levels[0] - 15.0).abs() < 1e-3 && (levels[1] - 40.0).abs() < 1e-3, "{levels:?}");
    assert!(report.contains("2 photos merged"), "{report}");
}

#[tokio::test]
async fn an_exposure_series_becomes_light() {
    for (tone, allowed) in [(Tone::Srgb, 0.04), (Tone::Camera, 0.12)] {
        let (image, report) = run(bracket(tone), "hdr").await;
        // 1.0 is the white of the middle photo, so the values are the light.
        let at = |x: u32| f64::from(image.get_pixel(x, 40)[0]);
        for x in (20..380).step_by(20) {
            let error = at(x) / ramp(f64::from(x) + 0.5) - 1.0;
            assert!(error.abs() < allowed, "{tone:?} at {x}: {:.1} %\n{report}", error * 100.0);
        }
        assert!(at(380) > 2.0, "light above the middle photo's white is kept");
    }
}

#[tokio::test]
async fn averaging_an_exposure_series_looks_like_the_middle_photo() {
    let photos = bracket(Tone::Srgb);
    let middle = photos[1].to_image();
    let (image, _) = run(photos, "average").await;
    for x in (40..300).step_by(20) {
        let (a, b) = (image.get_pixel(x, 40)[0], middle.get_pixel(x, 40)[0]);
        assert!((a - b).abs() < 0.02, "{a} and {b} at {x}");
    }
}

/// With `t^2` in the weights a long exposure would otherwise win every dispute.
#[tokio::test]
async fn a_long_exposure_that_contradicts_the_others_is_ignored() {
    let make = |time: f64, light: f64| {
        let mut photo = shoot("p", (16, 16), time, |_, _| light);
        photo.tone = Tone::Srgb;
        photo
    };
    let honest = vec![make(1.0, 0.2), make(1.0, 0.2), make(1.0, 0.2)];
    let mut disturbed = honest.clone();
    // 100 times longer, yet only mid-grey: something passed in front of it.
    disturbed.push(make(100.0, 0.003));
    let (a, _) = run(honest, "hdr").await;
    let (b, _) = run(disturbed, "hdr").await;
    assert!((a.get_pixel(8, 8)[0] - b.get_pixel(8, 8)[0]).abs() < 1e-3);
}

#[tokio::test]
async fn a_spot_that_is_white_everywhere_stays_the_brightest() {
    let (image, _) = run(bracket(Tone::Srgb), "hdr").await;
    let last = image.get_pixel(BRACKET_SIZE.0 - 1, 40)[0];
    assert!(last >= image.get_pixel(200, 40)[0] && last.is_finite());
}

#[tokio::test]
async fn transparency_is_averaged_and_grey_mixes_with_colour() {
    let (image, _) = run(vec![flat(&[100, 0, 50, 255], 4), flat(&[100, 0, 50, 55], 4)], "average").await;
    assert!((image.get_pixel(0, 0)[3] * 255.0 - 155.0).abs() < 1e-3);
    let (image, _) = run(vec![flat(&[100, 0, 50], 3), flat(&[100], 1)], "average").await;
    let px: Vec<f32> = image.get_pixel(0, 0).iter().map(|v| (v * 255.0).round()).collect();
    assert_eq!(px, [100.0, 50.0, 75.0]);
}

#[tokio::test]
async fn photos_of_different_size_and_empty_lists_are_errors() {
    for (photos, hint) in [(vec![flat(&[1, 2], 1), flat(&[1], 1)], "Align"), (vec![], "Connect")] {
        let mut inputs = OpImagePhotosMergeRobertson::create_inputs();
        inputs[PHOTOS].value = list_value(photos);
        let error = OpImagePhotosMergeRobertson::run(&mut inputs).await.unwrap_err();
        assert_eq!(error.input_errors[0].0, PHOTOS);
        assert!(error.node_error.unwrap().contains(hint));
    }
}

#[tokio::test]
async fn one_photo_survives_both_methods() {
    for method in ["hdr", "average"] {
        let mut photo = flat(&[10, 128, 250], 1);
        photo.exposure = exposed(0.01);
        let (image, _) = run(vec![photo], method).await;
        assert!(image.as_slice().windows(2).all(|p| p[0] < p[1]), "{method}");
    }
}
