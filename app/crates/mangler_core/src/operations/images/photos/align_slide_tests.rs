use super::*;
use crate::operations::images::photos::tests::{list_value, moon, scene, shoot, worst_difference};

const SIZE: (u32, u32) = (300, 200);

fn shifted(name: &str, dx: f64, dy: f64) -> Photo {
    shoot(name, SIZE, 1.0, |x, y| scene(x - dx, y - dy))
}

async fn run(photos: Vec<Photo>, max_slide: f32, crop: &str, reference: i32) -> (Vec<Photo>, String) {
    let mut inputs = OpImagePhotosAlignSlide::create_inputs();
    inputs[PHOTOS].value = list_value(photos);
    inputs[MAX_SLIDE].value = Value::Decimal(max_slide);
    inputs[CROP].value = Value::Text(crop.to_string());
    inputs[REFERENCE].value = Value::Integer(reference);
    let response = OpImagePhotosAlignSlide::run(&mut inputs).await.unwrap();
    let mut values = response.responses.into_iter().map(|r| r.value);
    let (Some(Value::Photos(list)), Some(Value::Text(report))) = (values.next(), values.next()) else {
        panic!("expected photos and a report")
    };
    (list.photos().to_vec(), report)
}

#[tokio::test]
async fn the_minimal_crop_keeps_everything_the_photos_share() {
    let photos = vec![shifted("a", 0.0, 0.0), shifted("b", 7.0, -4.0), shifted("c", -11.0, 2.0)];
    let (aligned, report) = run(photos, 10.0, "minimal", 1).await;
    assert_eq!(aligned.len(), 3);
    for photo in &aligned {
        assert_eq!(photo.dimensions(), (SIZE.0 - 18, SIZE.1 - 6));
        assert_eq!(worst_difference(&aligned[0], photo, 0), 0.0, "{}", photo.name);
    }
    assert!(report.contains("b: moved -7 across, 4 down"), "{report}");
}

#[tokio::test]
async fn photos_that_did_not_move_are_not_cut() {
    let (aligned, _) = run(vec![shifted("a", 0.0, 0.0), shifted("b", 0.0, 0.0)], 10.0, "minimal", 1).await;
    assert_eq!(aligned[1].dimensions(), SIZE);
}

#[tokio::test]
async fn the_fixed_crop_always_cuts_the_same_share() {
    let still = vec![shifted("a", 0.0, 0.0), shifted("b", 0.0, 0.0)];
    let moved = vec![shifted("a", 0.0, 0.0), shifted("b", 9.0, -6.0)];
    for photos in [still, moved] {
        let (aligned, _) = run(photos, 10.0, "fixed", 1).await;
        // 10 % from every edge.
        assert_eq!(aligned[0].dimensions(), (240, 160));
        assert_eq!(worst_difference(&aligned[0], &aligned[1], 0), 0.0);
    }
}

#[tokio::test]
async fn a_photo_beyond_the_limit_is_left_out_and_named() {
    let photos = vec![shifted("a", 0.0, 0.0), shifted("far", 40.0, 0.0), shifted("c", 3.0, 0.0)];
    let (aligned, report) = run(photos, 5.0, "minimal", 1).await;
    let names: Vec<&str> = aligned.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, ["a", "c"]);
    assert!(report.contains("far: LEFT OUT"), "{report}");
    assert!(report.starts_with("2 of 3 photos"), "{report}");
}

#[tokio::test]
async fn a_photo_of_another_size_is_left_out_and_named() {
    let photos = vec![shifted("a", 0.0, 0.0), shoot("odd", (200, 300), 1.0, scene)];
    let (aligned, report) = run(photos, 10.0, "minimal", 1).await;
    assert_eq!(aligned.len(), 1);
    assert!(report.contains("odd: LEFT OUT, its size is 200 x 300"), "{report}");
}

/// A folder often holds photos of something else, or taken at another zoom.
#[tokio::test]
async fn photos_that_do_not_match_anywhere_are_left_out_and_named() {
    let disc = |name: &str, radius: f64| shoot(name, SIZE, 1.0, move |x, y| moon(x, y, (150.0, 100.0), radius));
    let photos = vec![disc("a", 40.0), disc("zoomed out", 22.0), shifted("people", 0.0, 0.0), disc("b", 40.0)];
    let (aligned, report) = run(photos.clone(), 10.0, "minimal", 1).await;
    let names: Vec<&str> = aligned.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, ["a", "b"], "{report}");
    assert!(report.contains("zoomed out: LEFT OUT, only"), "{report}");

    let mut inputs = OpImagePhotosAlignSlide::create_inputs();
    inputs[PHOTOS].value = list_value(photos);
    inputs[MAX_SLIDE].value = Value::Decimal(45.0);
    inputs[MIN_MATCH].value = Value::Decimal(0.0);
    let response = OpImagePhotosAlignSlide::run(&mut inputs).await.unwrap();
    assert!(matches!(&response.responses[0].value, Value::Photos(list) if list.len() >= 3));
}

#[tokio::test]
async fn very_different_exposures_still_line_up() {
    let sky = |dx: f64, dy: f64| move |x: f64, y: f64| moon(x, y, (150.0 + dx, 100.0 + dy), 25.0);
    let photos = vec![
        shoot("normal", SIZE, 1.0, sky(0.0, 0.0)),
        shoot("bright", SIZE, 30.0, sky(12.0, -8.0)),
        shoot("dark", SIZE, 0.25, sky(-9.0, 5.0)),
    ];
    let (_, report) = run(photos, 10.0, "minimal", 1).await;
    assert!(report.contains("bright: moved -12 across, 8 down"), "{report}");
    assert!(report.contains("dark: moved 9 across, -5 down"), "{report}");
}

#[tokio::test]
async fn aligned_photos_share_the_loaded_pixels() {
    let photo = shifted("a", 0.0, 0.0);
    let (aligned, _) = run(vec![photo.clone(), shifted("b", 5.0, 5.0)], 10.0, "minimal", 1).await;
    assert_eq!(aligned[0].bytes(), photo.bytes());
}

#[tokio::test]
async fn one_photo_passes_through_and_none_is_an_error() {
    let (aligned, _) = run(vec![shifted("a", 0.0, 0.0)], 10.0, "minimal", 0).await;
    assert_eq!(aligned[0].dimensions(), SIZE);
    let mut inputs = OpImagePhotosAlignSlide::create_inputs();
    let error = OpImagePhotosAlignSlide::run(&mut inputs).await.unwrap_err();
    assert_eq!(error.input_errors[0].0, PHOTOS);
}
