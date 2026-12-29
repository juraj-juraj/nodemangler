use super::*;
use crate::operations::images::photos::tests::{list_value, scene, shoot, worst_difference};
use crate::photos::Depth;

const SIZE: (u32, u32) = (480, 360);

/// The scene turned by `degrees` around the middle and shifted.
fn moved(name: &str, degrees: f64, dx: f64, dy: f64) -> Photo {
    let (sin, cos) = degrees.to_radians().sin_cos();
    shoot(name, SIZE, 1.0, |x, y| {
        let (rx, ry) = (x - 240.0 - dx, y - 180.0 - dy);
        scene(cos * rx + sin * ry + 240.0, -sin * rx + cos * ry + 180.0)
    })
}

async fn run(photos: Vec<Photo>, change: impl Fn(&mut [Input])) -> (Vec<Photo>, String) {
    let mut inputs = OpImagePhotosAlignRotation::create_inputs();
    inputs[PHOTOS].value = list_value(photos);
    inputs[REFERENCE].value = Value::Integer(1);
    change(&mut inputs);
    let response = OpImagePhotosAlignRotation::run(&mut inputs).await.unwrap();
    let mut values = response.responses.into_iter().map(|r| r.value);
    let (Some(Value::Photos(list)), Some(Value::Text(report))) = (values.next(), values.next()) else {
        panic!("expected photos and a report")
    };
    (list.photos().to_vec(), report)
}

#[tokio::test]
async fn turned_photos_end_up_on_top_of_each_other() {
    let photos = vec![moved("a", 0.0, 0.0, 0.0), moved("b", 1.5, 6.0, -4.0), moved("c", -2.0, -8.0, 3.0)];
    let (aligned, report) = run(photos, |_| ()).await;
    assert_eq!(aligned.len(), 3, "{report}");
    for photo in &aligned[1..] {
        let worst = worst_difference(&aligned[0], photo, 0);
        assert!(worst < 4.0, "{} differs by {worst} of 255\n{report}", photo.name);
    }
    // The report says what was done to the photo, the opposite of its motion.
    assert!(report.contains("b: turned -1.50 degrees"), "{report}");
}

#[tokio::test]
async fn photos_that_did_not_move_keep_their_exact_pixels() {
    let original = moved("a", 0.0, 0.0, 0.0);
    let (aligned, _) = run(vec![original.clone(), original.clone()], |_| ()).await;
    assert_eq!(aligned[1].dimensions(), SIZE);
    assert_eq!(worst_difference(&aligned[1], &original, 0), 0.0);
}

#[tokio::test]
async fn limits_and_the_fixed_crop_leave_out_what_does_not_fit() {
    let photos = || vec![moved("a", 0.0, 0.0, 0.0), moved("b", 2.5, 0.0, 0.0), moved("c", 0.4, 2.0, 0.0)];
    let (aligned, report) = run(photos(), |i| i[MAX_ANGLE].value = Value::Decimal(1.0)).await;
    assert_eq!(aligned.len(), 2, "{report}");
    assert!(report.contains("b: LEFT OUT, no good position"), "{report}");

    let (aligned, report) = run(photos(), |i| {
        i[MAX_SLIDE].value = Value::Decimal(1.0);
        i[CROP].value = Value::Text("fixed".into());
    })
    .await;
    assert!(report.contains("b: LEFT OUT, turned too far"), "{report}");
    assert_eq!(aligned[0].dimensions(), (480 - 2 * 5, 360 - 2 * 4));
}

#[tokio::test]
async fn a_photo_of_something_else_is_left_out_and_named() {
    let other = shoot("other", SIZE, 1.0, |x, y| 0.3 + 0.2 * (x * 0.4).sin() * (y * 0.02).cos());
    let (aligned, report) = run(vec![moved("a", 0.0, 0.0, 0.0), other, moved("b", 0.5, 3.0, 2.0)], |_| ()).await;
    assert_eq!(aligned.len(), 2, "{report}");
    assert!(report.contains("other: LEFT OUT"), "{report}");
}

#[test]
fn the_shared_area_is_covered_by_every_photo_and_not_wasteful() {
    let size = (4000, 2600);
    let motion = |degrees: f64, dx, dy| Motion { angle: degrees.to_radians(), dx, dy, centre: (2000.0, 1300.0) };
    let motions = [motion(0.0, 0.0, 0.0), motion(1.0, 40.0, -10.0), motion(-0.7, -25.0, 30.0)];
    let area = shared_area(size, &motions);
    assert!(motions.iter().all(|m| covers(m, size, &area)));
    // Turning by a degree costs 4000 * sin(1) = 70 px of height at most twice.
    assert!(area.width > 4000 - 2 * 46 - 70 && area.height > 2600 - 2 * 70 - 45, "{area:?}");
    // No edge can move out any further.
    for wider in [
        Area { x: area.x.wrapping_sub(1), width: area.width + 1, ..area },
        Area { y: area.y.wrapping_sub(1), height: area.height + 1, ..area },
        Area { width: area.width + 1, ..area },
        Area { height: area.height + 1, ..area },
    ] {
        assert!(!motions.iter().all(|m| covers(m, size, &wider)), "{wider:?} would fit too");
    }
}

#[test]
fn photos_with_nothing_in_common_still_give_a_valid_area() {
    let motion = |dx| Motion { dx, ..Motion::none((0.0, 0.0)) };
    let area = shared_area((100, 80), &[motion(-90.0), motion(90.0)]);
    assert!(area.width >= 1 && area.height >= 1);
}

#[test]
fn turning_keeps_the_bit_depth_and_the_exposure() {
    let eight = moved("a", 0.0, 0.0, 0.0);
    let mut sixteen = Photo::from_image("b", &eight.to_image(), Depth::Sixteen);
    sixteen.exposure = eight.exposure;
    sixteen.frames = 5;
    let motion = Motion { angle: 0.02, dx: 0.5, dy: 0.25, centre: (240.0, 180.0) };
    let area = Area { x: 20, y: 20, width: 400, height: 300 };
    let (a, b) = (turned(&eight, &motion, area), turned(&sixteen, &motion, area));
    assert_eq!((a.depth(), b.depth()), (Depth::Eight, Depth::Sixteen));
    assert_eq!(b.exposure, eight.exposure);
    assert_eq!(b.frames, 5);
    assert!(worst_difference(&a, &b, 0) < 0.51);

    // Colours beyond white, as normalizing can leave them, are not cut off.
    let mut bright = eight.to_image();
    bright.as_raw_mut().iter_mut().for_each(|v| *v += 0.8);
    let wide = turned(&Photo::from_image("c", &bright, Depth::Fitted), &motion, area);
    assert_eq!(wide.depth(), Depth::Fitted);
    let highest = wide.to_image().as_raw().iter().copied().fold(0.0, f32::max);
    assert!(highest > 1.2, "{highest}");
}

#[test]
fn transparent_pixels_do_not_lend_their_hidden_colour() {
    // White paint next to fully transparent pixels that are secretly black.
    let samples = (0..8 * 8).flat_map(|i| if i % 8 < 4 { [255, 255] } else { [0, 0] }).collect();
    let photo = Photo::from_samples("a", 8, 8, 2, Samples::U8(samples)).unwrap();
    let motion = Motion { dx: 0.5, ..Motion::none((4.0, 4.0)) };
    let result = turned(&photo, &motion, Area { x: 1, y: 1, width: 5, height: 5 });
    for x in 0..5 {
        let row = result.row(2);
        assert!(row.unit(x * 2 + 1) < 0.05 || row.unit(x * 2) > 0.99, "grey fringe at {x}");
    }
}

#[test]
fn interpolation_weights_add_up() {
    assert_eq!(weights(0.0), [0.0, 1.0, 0.0, 0.0]);
    for t in [0.1, 0.5, 0.93] {
        assert!((weights(t).iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
}
