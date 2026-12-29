use super::*;
use crate::operations::images::photos::tests::{moon, scene, shoot};

const ALL: [Measure; 3] = [Measure::Difference, Measure::SquaredDifference, Measure::Correlation];

fn found(a: &Photo, b: &Photo, max: (i32, i32), measure: Measure) -> (i32, i32) {
    let slide = best_slide(&slide_pyramid(a, 1.0), &slide_pyramid(b, 1.0), max, measure);
    (slide.dx, slide.dy)
}

#[test]
fn identical_photos_score_zero() {
    let plane = Plane::of(&shoot("a", (60, 40), 1.0, scene), 1.0);
    for measure in ALL {
        assert!(score(&plane, &plane, 0, 0, measure).abs() < 1e-9);
        assert!(score(&plane, &plane, 3, 2, measure) > 1e-3);
    }
}

#[test]
fn only_the_overlap_is_compared() {
    // The photos agree where they overlap and nowhere else.
    let a = Plane { width: 4, height: 1, data: vec![200, 10, 20, 30] };
    let b = Plane { width: 4, height: 1, data: vec![10, 20, 30, 90] };
    assert_eq!(score(&a, &b, -1, 0, Measure::Difference), 0.0);
}

#[test]
fn every_measure_finds_the_exact_offset() {
    let size = (900, 700);
    let reference = shoot("a", size, 1.0, scene);
    // The scene moved by (dx, dy), so the photo shows it that much further on.
    for (dx, dy) in [(0, 0), (37, -21), (-63, 50)] {
        let photo = shoot("b", size, 1.0, |x, y| scene(x - f64::from(dx), y - f64::from(dy)));
        for measure in ALL {
            assert_eq!(found(&reference, &photo, (90, 70), measure), (dx, dy), "{measure:?}");
        }
    }
}

#[test]
fn a_small_moon_in_a_black_sky_is_found() {
    let size = (1000, 700);
    let reference = shoot("a", size, 1.0, |x, y| moon(x, y, (500.0, 350.0), 30.0));
    let photo = shoot("b", size, 1.0, |x, y| moon(x, y, (571.0, 302.0), 30.0));
    for measure in ALL {
        assert_eq!(found(&reference, &photo, (100, 70), measure), (71, -48), "{measure:?}");
    }
}

#[test]
fn correlation_ignores_brightness_and_contrast() {
    let size = (500, 400);
    let reference = shoot("a", size, 1.0, scene);
    let hazy = shoot("b", size, 1.0, |x, y| 0.2 + 0.4 * scene(x - 12.0, y + 9.0));
    assert_eq!(found(&reference, &hazy, (50, 40), Measure::Correlation), (12, -9));
}

#[test]
fn the_search_stays_within_the_limit() {
    let size = (500, 400);
    let reference = shoot("a", size, 1.0, scene);
    let photo = shoot("b", size, 1.0, |x, y| scene(x - 60.0, y));
    let (dx, dy) = found(&reference, &photo, (10, 8), Measure::Difference);
    assert!(dx.abs() <= 10 && dy.abs() <= 8, "{dx} {dy}");
}

#[test]
fn labels_and_measures_belong_together() {
    for (label, measure) in MEASURES.iter().zip(ALL) {
        assert_eq!(Measure::from_label(label), measure);
    }
}
