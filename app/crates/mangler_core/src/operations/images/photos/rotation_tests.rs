use super::*;
use crate::operations::images::photos::tests::{moon, scene, shoot};

const SIZE: (u32, u32) = (640, 480);

/// A photo in which the scene is found by `motion`.
fn moved(motion: Motion, see: impl Fn(f64, f64) -> f64) -> Photo {
    let (sin, cos) = motion.angle.sin_cos();
    shoot("moved", SIZE, 1.0, |x, y| {
        // Undo the shift, then the turn.
        let (rx, ry) = (x - motion.centre.0 - motion.dx, y - motion.centre.1 - motion.dy);
        see(cos * rx + sin * ry + motion.centre.0, -sin * rx + cos * ry + motion.centre.1)
    })
}

fn find(see: impl Fn(f64, f64) -> f64 + Copy, motion: Motion, measure: Measure) -> (Match, Detail) {
    let reference = pyramid(&shoot("reference", SIZE, 1.0, see), 1.0);
    let detail = find_detail(&reference);
    let limits = Limits { angle: 5f64.to_radians(), dx: 64.0, dy: 48.0 };
    (best_motion(&reference, &pyramid(&moved(motion, see), 1.0), detail, &limits, measure), detail)
}

/// How far apart two motions put the corners of `detail`, in pixels.
fn distance(a: &Motion, b: &Motion, detail: &Detail) -> f64 {
    [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
        .iter()
        .map(|(u, v)| {
            let (x, y) = (detail.x + u * detail.width, detail.y + v * detail.height);
            let (ax, ay) = a.apply(x, y);
            let (bx, by) = b.apply(x, y);
            (ax - bx).hypot(ay - by)
        })
        .fold(0.0, f64::max)
}

#[test]
fn turn_and_shift_are_found_to_a_fraction_of_a_pixel() {
    let centre = (320.0, 240.0);
    for (degrees, dx, dy) in [(1.7, 14.3, -9.6), (-3.2, -25.0, 12.5), (0.0, 8.0, 3.0)] {
        let motion = Motion { angle: f64::to_radians(degrees), dx, dy, centre };
        for measure in [Measure::Difference, Measure::SquaredDifference, Measure::Correlation] {
            let (found, detail) = find(scene, motion, measure);
            let off = distance(&found.motion, &motion, &detail);
            assert!(off < 0.25, "{degrees} degrees, {measure:?}: off by {off} px");
            assert!(!found.angle_unclear);
        }
    }
}

#[test]
fn a_small_moon_is_enough() {
    let see = |x: f64, y: f64| moon(x, y, (400.0, 200.0), 32.0);
    let motion = Motion { angle: 2f64.to_radians(), dx: 11.0, dy: -7.0, centre: (400.0, 200.0) };
    let (found, detail) = find(see, motion, Measure::Correlation);
    assert!(detail.width < 160.0 && detail.height < 160.0, "{detail:?}");
    assert!(distance(&found.motion, &motion, &detail) < 0.35, "{found:?}");
}

/// A burnt-out Moon is a plain disc and looks the same however it is turned.
#[test]
fn no_angle_is_invented_for_a_plain_disc() {
    let see = |x: f64, y: f64| ((32.0 - (x - 300.0).hypot(y - 220.0)) / 2.0 + 0.5).clamp(0.0, 1.0);
    let motion = Motion { angle: 0.0, dx: 20.0, dy: 10.0, centre: (300.0, 220.0) };
    let (found, _) = find(see, motion, Measure::Correlation);
    assert_eq!(found.motion.angle, 0.0);
    let (x, y) = found.motion.apply(300.0, 220.0);
    assert!((x - 320.0).hypot(y - 230.0) < 0.2, "{x} {y}");
}

#[test]
fn the_same_motion_can_be_described_around_any_point() {
    let motion = Motion { angle: 0.1, dx: 5.0, dy: -3.0, centre: (100.0, 50.0) };
    let other = motion.around((7.0, 400.0));
    let ((ax, ay), (bx, by)) = (motion.apply(33.0, 44.0), other.apply(33.0, 44.0));
    assert!((ax - bx).abs() < 1e-9 && (ay - by).abs() < 1e-9);
}

#[test]
fn a_motion_at_a_limit_counts_as_stopped() {
    let limits = Limits { angle: 0.05, dx: 10.0, dy: 0.0 };
    let motion = |angle, dx| Motion { angle, dx, ..Motion::none((0.0, 0.0)) };
    assert!(!limits.stopped(&motion(0.01, 9.0)));
    assert!(limits.stopped(&motion(-0.05, 0.0)));
    assert!(limits.stopped(&motion(0.0, 10.0)));
    assert_eq!(limits.clamp(motion(1.0, -50.0)), motion(0.05, -10.0));
}

#[test]
fn angles_are_spread_evenly_and_include_none() {
    assert_eq!(spread(0.0, 1.0), [0.0]);
    let angles = spread(3.0, 1.0);
    assert_eq!(angles, [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]);
}
