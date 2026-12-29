use super::*;
use crate::operations::images::filter::edges::edge_detect::OpImageAdjustmentEdgeDetect;

const ALL: [&str; 5] = [SOBEL, PREWITT, ROBERTS, KIRSCH, LAPLACIAN];

fn image(width: u32, height: u32, channels: u32, value: impl Fn(u32, u32) -> f32) -> FloatImage {
    let mut image = FloatImage::new(width, height, channels);
    for y in 0..height {
        for x in 0..width {
            image.put_pixel(x, y, &vec![value(x, y); channels as usize]);
        }
    }
    image
}

/// Values without any pattern, the same on every run.
fn noise(x: u32, y: u32) -> f32 {
    ((x * 7919 + y * 104_729 + x * y * 31) % 256) as f32 / 255.0
}

fn result(response: OperationResponse) -> Arc<FloatImage> {
    match &response.responses[0].value {
        Value::Image { data, .. } => data.clone(),
        other => panic!("{other:?}"),
    }
}

async fn run(image: FloatImage, matrix: &str, strength: f32) -> Arc<FloatImage> {
    let mut inputs = OpImageAdjustmentEdgeConvolution::create_inputs();
    inputs[0].value = Value::Image { data: Arc::new(image), change_id: get_id() };
    inputs[1].value = Value::Text(matrix.to_string());
    inputs[2].value = Value::Decimal(strength);
    result(OpImageAdjustmentEdgeConvolution::run(&mut inputs).await.unwrap())
}

#[test]
fn the_dropdown_offers_every_matrix() {
    let inputs = OpImageAdjustmentEdgeConvolution::create_inputs();
    let Some(InputSettings::Dropdown { options }) = &inputs[1].settings else { panic!("no dropdown") };
    assert_eq!(options, &ALL);
}

/// The products written out by hand for one neighbourhood:
///
/// ```text
/// 1 2 3
/// 4 5 6
/// 7 8 10
/// ```
#[test]
fn the_products_are_those_of_the_textbook() {
    let neighbours = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0];
    let expected = [
        // across: (3-1) + 2(6-4) + (10-7) = 9; down: (7-1) + 2(8-2) + (10-3) = 25
        (SOBEL, (81.0f32 + 625.0).sqrt() / 4.0),
        // across: 2 + 2 + 3 = 7; down: 6 + 6 + 7 = 19
        (PREWITT, (49.0f32 + 361.0).sqrt() / 3.0),
        // diagonals: 5 - 10 = -5 and 6 - 8 = -2
        (ROBERTS, (25.0f32 + 4.0).sqrt() / 2.0f32.sqrt()),
        // The three fives do best on 7, 8 and 10: 5 * 25 - 3 * (1+2+3+4+6)
        (KIRSCH, 77.0 / 15.0),
        // rim 41, less 8 times the middle
        (LAPLACIAN, 1.0 / 3.0),
    ];
    for (name, expected) in expected {
        let found = EdgeMatrices::named(name).apply(&neighbours);
        assert!((found - expected).abs() < 1e-5, "{name}: {found} instead of {expected}");
    }
}

#[test]
fn kirsch_looks_in_eight_directions() {
    let matrices = kirsch();
    assert_eq!(matrices.len(), 8);
    assert_eq!(matrices[0], [5.0, 5.0, 5.0, -3.0, 0.0, -3.0, -3.0, -3.0, -3.0]);
    assert_eq!(matrices[1], [-3.0, 5.0, 5.0, -3.0, 0.0, 5.0, -3.0, -3.0, -3.0]);
    assert_eq!(matrices[2], [-3.0, -3.0, 5.0, -3.0, 0.0, 5.0, -3.0, -3.0, 5.0]);
    for (i, one) in matrices.iter().enumerate() {
        assert!(matrices[i + 1..].iter().all(|other| other != one), "matrix {i} is there twice");
    }
}

/// Also at the border, where part of the neighbourhood does not exist.
#[tokio::test]
async fn an_even_area_has_no_edges() {
    for name in ALL {
        assert_eq!(EdgeMatrices::named(name).matrices.iter().flatten().sum::<f32>(), 0.0, "{name}");
        let edges = run(image(6, 5, 3, |_, _| 0.7), name, 1.0).await;
        assert!(edges.as_raw().iter().all(|v| v.abs() < 1e-5), "{name}: {:?}", edges.as_raw());
    }
}

/// What makes the five comparable: whichever way it runs, a sharp edge from
/// black to white is white, and nothing shows two pixels away from it.
#[tokio::test]
async fn a_full_edge_is_white_for_every_matrix() {
    for name in ALL {
        let steps: [(&str, fn(u32, u32) -> f32); 4] = [
            ("upright", |x, _| if x >= 4 { 1.0 } else { 0.0 }),
            ("upright, reversed", |x, _| if x < 4 { 1.0 } else { 0.0 }),
            ("level", |_, y| if y >= 4 { 1.0 } else { 0.0 }),
            ("level, reversed", |_, y| if y < 4 { 1.0 } else { 0.0 }),
        ];
        for (direction, step) in steps {
            let edges = run(image(8, 8, 1, step), name, 1.0).await;
            let along = |i: u32| {
                if direction.starts_with("upright") { edges.get_pixel(i, 3)[0] } else { edges.get_pixel(3, i)[0] }
            };
            assert!((along(3) - 1.0).abs() < 1e-5, "{name}, {direction}: {}", along(3));
            for far in [0, 1, 2, 5, 6, 7] {
                assert!(along(far) < 1e-5, "{name}, {direction}: {} at {far}", along(far));
            }
        }
    }
}

/// The help text says so.
#[tokio::test]
async fn sobel_is_edge_detect_on_another_scale() {
    let picture = image(23, 17, 4, |x, y| noise(x, y) * 0.2);
    let mut inputs = OpImageAdjustmentEdgeDetect::create_inputs();
    inputs[0].value = Value::Image { data: Arc::new(picture.clone()), change_id: get_id() };
    let expected = result(OpImageAdjustmentEdgeDetect::run(&mut inputs).await.unwrap());
    let found = run(picture, SOBEL, 4.0).await;
    for (found, expected) in found.as_raw().iter().zip(expected.as_raw()) {
        assert!((found - expected).abs() < 1e-5, "{found} instead of {expected}");
    }
}

#[tokio::test]
async fn strength_multiplies_and_white_is_the_limit() {
    let step = |x: u32, _: u32| if x >= 4 { 0.6 } else { 0.5 };
    for name in ALL {
        for (strength, expected) in [(0.0, 0.0), (1.0, 0.1), (5.0, 0.5), (20.0, 1.0)] {
            let found = run(image(8, 8, 1, step), name, strength).await.get_pixel(3, 3)[0];
            assert!((found - expected).abs() < 1e-4, "{name} at {strength}: {found}");
        }
    }
}

/// Colours turn grey through their brightness; transparency stays.
#[tokio::test]
async fn only_brightness_counts_and_alpha_is_kept() {
    let mut picture = FloatImage::new(8, 4, 4);
    for y in 0..4 {
        for x in 0..8 {
            let green = if x >= 4 { 1.0 } else { 0.0 };
            picture.put_pixel(x, y, &[0.0, green, 0.0, x as f32 / 8.0]);
        }
    }
    let edges = run(picture, SOBEL, 1.0).await;
    let pixel = edges.get_pixel(3, 2);
    for value in &pixel[..3] {
        assert!((value - 0.7152).abs() < 1e-5, "{pixel:?}");
    }
    assert_eq!(pixel[3], 3.0 / 8.0);
}

#[tokio::test]
async fn any_size_and_channel_count_works() {
    for name in ALL {
        for (width, height) in [(1, 1), (1, 5), (5, 1), (2, 2), (9, 4)] {
            for channels in 1..=4 {
                let edges = run(image(width, height, channels, noise), name, 1.0).await;
                assert_eq!((edges.width(), edges.height(), edges.channels()), (width, height, channels));
                assert!(edges.as_raw().iter().all(|v| (0.0..=1.0).contains(v)));
            }
        }
    }
}
