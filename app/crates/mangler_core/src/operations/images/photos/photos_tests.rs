//! Shared test scenes, and tests of the parts all photo nodes use.

use super::*;
use crate::photos::exposure::Exposure;
use crate::photos::{Samples, Tone};

/// Light (0-1) at any point of a made-up scene. Because it is a formula, a
/// photo of it can be shifted or turned by any amount without interpolation.
pub fn scene(x: f64, y: f64) -> f64 {
    let wave = |fx: f64, fy: f64, phase: f64| (x * fx + y * fy + phase).sin();
    0.36 + 0.11 * wave(0.031, 0.017, 0.0)
        + 0.10 * wave(-0.013, 0.043, 1.0)
        + 0.08 * wave(0.09, 0.05, 2.0)
        + 0.05 * wave(-0.11, 0.13, 0.5)
}

/// A bright patterned disc on black, like a Moon. `rim` pixels of soft edge.
pub fn moon(x: f64, y: f64, centre: (f64, f64), radius: f64) -> f64 {
    let (dx, dy) = (x - centre.0, y - centre.1);
    let inside = ((radius - dx.hypot(dy)) / 2.0 + 0.5).clamp(0.0, 1.0);
    inside * (0.18 + 0.05 * (dx * 0.21 + dy * 0.1).sin() + 0.04 * (dx * -0.07 + dy * 0.17 + 1.0).sin())
}

pub fn exposed(time: f64) -> Option<Exposure> {
    Some(Exposure { time, iso: Some(100.0), f_number: Some(8.0) })
}

/// An 8-bit sRGB photo of whatever light `see` returns at each pixel centre,
/// exposed `time` times normal.
pub fn shoot(name: &str, (width, height): (u32, u32), time: f64, see: impl Fn(f64, f64) -> f64) -> Photo {
    let mut samples = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let light = (see(f64::from(x) + 0.5, f64::from(y) + 0.5) * time).clamp(0.0, 1.0) as f32;
            samples.push((linear_to_nonlinear_srgb(light) * 255.0).round() as u8);
        }
    }
    let mut photo = Photo::from_samples(name, width, height, 1, Samples::U8(samples)).unwrap();
    photo.exposure = exposed(time);
    photo.tone = Tone::Camera;
    photo
}

pub const BRACKET_SIZE: (u32, u32) = (400, 80);

/// Light from 0.004 to 4 from left to right, more than one photo can hold.
pub fn ramp(x: f64) -> f64 {
    0.004 * 1000f64.powf(x / f64::from(BRACKET_SIZE.0))
}

/// Three photos of the ramp, exposed 0.2, 1 and 5 times normal.
pub fn bracket(tone: Tone) -> Vec<Photo> {
    [0.2, 1.0, 5.0]
        .iter()
        .map(|t| {
            let mut photo = shoot("p", BRACKET_SIZE, *t, |x, _| ramp(x));
            photo.tone = tone;
            photo
        })
        .collect()
}

pub fn list_value(photos: Vec<Photo>) -> Value {
    Value::Photos(Arc::new(PhotoList::new(photos)))
}

/// Largest difference between two photos' values, 0-255, leaving out `border`.
pub fn worst_difference(a: &Photo, b: &Photo, border: u32) -> f32 {
    assert_eq!(a.dimensions(), b.dimensions());
    let (w, h) = a.dimensions();
    let mut worst = 0.0f32;
    for y in border..h - border {
        for x in border..w - border {
            worst = worst.max((a.row(y).unit(x as usize) - b.row(y).unit(x as usize)).abs() * 255.0);
        }
    }
    worst
}

fn plain(name: &str, time: f64) -> Photo {
    shoot(name, (4, 4), time, |_, _| 0.2)
}

#[test]
fn the_automatic_reference_has_a_medium_exposure_and_a_middle_place() {
    let photos = [plain("a", 100.0), plain("b", 1.0), plain("c", 1.0), plain("d", 1.0), plain("e", 2.0)];
    assert_eq!(medium_exposures(&photos), [2, 1, 3]);
}

/// The camera drifted, and the photo in the middle of the list happens to be at
/// one end of the way.
#[test]
fn the_automatic_reference_is_one_that_all_others_can_reach() {
    let at = |dx: f64| shoot("p", (300, 200), 1.0, move |x, y| scene(x - dx, y));
    let photos: Vec<Photo> = [25.0, 0.0, 50.0, 28.0, 1.0].map(at).into();
    assert_eq!(pick_reference(&photos, 0, 0.1, 70.0), 0);
}

/// Most photos show the Moon at one zoom; the middle one was taken at another.
#[test]
fn the_automatic_reference_belongs_to_the_largest_group() {
    let disc = |radius: f64| shoot("p", (300, 200), 1.0, move |x, y| moon(x, y, (150.0, 100.0), radius));
    let photos: Vec<Photo> = [40.0, 40.0, 22.0, 22.0, 40.0].map(disc).into();
    assert_eq!(pick_reference(&photos, 0, 0.1, 70.0), 1);
}

#[test]
fn a_chosen_reference_counts_from_one_and_stays_in_the_list() {
    let photos = [plain("a", 1.0), plain("b", 1.0), plain("c", 1.0)];
    for (wanted, index) in [(1, 0), (3, 2), (99, 2)] {
        assert_eq!(pick_reference(&photos, wanted, 0.1, 70.0), index);
    }
}

#[test]
fn exposures_that_are_not_known_count_as_equal() {
    let mut photos = [plain("a", 1.0), plain("b", 4.0)];
    assert!((exposure_ratios(&photos, 0)[1] - 4.0).abs() < 1e-9);
    photos[1].exposure = None;
    assert_eq!(exposure_ratios(&photos, 0), vec![1.0, 1.0]);
}

#[test]
fn a_brightened_photo_looks_like_the_longer_exposure() {
    let size = (64, 48);
    let (short, long) = (shoot("short", size, 1.0, scene), shoot("long", size, 3.0, scene));
    let made = brightened(&short, 3.0);
    for (a, b) in made.iter().zip(long.luma()) {
        assert!((a - b).abs() < 0.02, "{a} and {b}");
    }
    assert!(made.iter().any(|v| *v >= 0.999), "the scene should burn out somewhere");
}

mod in_a_graph {
    use super::*;
    use crate::graph::Graph;
    use crate::operations::Operation;
    use crate::{get_id, AddNodeType, GraphChangedMessage, NodeChangedMessage};
    use tokio::sync::mpsc;

    async fn add(graph: &mut Graph, operation: Operation) -> String {
        graph.add_node(get_id(), AddNodeType::Operation(operation), glam::Vec2::ZERO, true, None, Vec::new()).await
    }

    /// The whole chain on real files: a brighten node between loading and
    /// merging takes the list, although it only knows single images.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_folder_becomes_one_photo() {
        let dir = std::env::temp_dir().join("nodemangler_test_photo_chain");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for (i, (dx, dy)) in [(0.0, 0.0), (5.0, -3.0), (-4.0, 6.0)].into_iter().enumerate() {
            let photo = shoot("", (160, 120), 1.0, |x, y| scene(x - dx, y - dy));
            let bytes = (0..120).flat_map(|y| (0..160).map(move |x| (x, y)));
            let picture = image::GrayImage::from_fn(160, 120, |x, y| {
                image::Luma([(photo.row(y).unit(x as usize) * 255.0).round() as u8])
            });
            assert_eq!(bytes.count(), 160 * 120);
            picture.save(dir.join(format!("p{i}.png"))).unwrap();
        }

        let (tx_graph, _rx_graph) = mpsc::channel::<GraphChangedMessage>(256);
        let (tx_node, _rx_node) = mpsc::channel::<NodeChangedMessage>(256);
        let mut graph = Graph::new(get_id(), tx_node, tx_graph, false).unwrap();
        let load = add(&mut graph, Operation::OpImagePhotosLoad).await;
        let invert = add(&mut graph, Operation::OpImageAdjustmentInvert).await;
        let align = add(&mut graph, Operation::OpImagePhotosAlignSlide).await;
        let merge = add(&mut graph, Operation::OpImagePhotosMergeRobertson).await;
        graph.nodes.get_mut(&load).unwrap().inputs[load::FOLDER].value = Value::Path(dir.clone());
        graph.nodes.get_mut(&merge).unwrap().inputs[robertson::METHOD].value = Value::Text("average".into());
        graph.add_connection(invert.clone(), 0, load.clone(), 0).await;
        graph.add_connection(align.clone(), align_slide::PHOTOS, invert.clone(), 0).await;
        graph.add_connection(merge.clone(), robertson::PHOTOS, align.clone(), 0).await;
        graph.run().await;

        let output = &graph.nodes[&merge].outputs[0].value;
        let Value::Image { data, .. } = output else { panic!("expected an image, got {output:?}") };
        // Shifts of -4..5 and -3..6 leave this much in common.
        assert_eq!(data.dimensions(), (160 - 9, 120 - 9));
        let light = scene(4.0 + 50.5, 3.0 + 40.5) as f32;
        let expected = 1.0 - linear_to_nonlinear_srgb(light);
        let found = data.get_pixel(50, 40)[0];
        assert!((found - expected).abs() < 0.02, "{found}, not {expected}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Photos are read again from their files; a graph file never holds them.
    #[test]
    fn a_saved_list_is_empty() {
        let value = list_value(vec![plain("a", 1.0)]);
        let saved = serde_json::to_string(&value).unwrap();
        assert!(saved.len() < 40, "{saved}");
        let loaded: Value = serde_json::from_str(&saved).unwrap();
        assert!(matches!(loaded, Value::Photos(list) if list.is_empty()));
    }
}
