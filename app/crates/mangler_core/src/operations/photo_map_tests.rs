use super::*;
use crate::photos::exposure::Exposure;
use crate::photos::{Depth, Samples};

fn photo(name: &str, level: u8) -> Photo {
    let mut photo = Photo::from_samples(name, 4, 2, 3, Samples::U8(vec![level; 24])).unwrap();
    photo.exposure = Some(Exposure { time: 0.01, iso: None, f_number: None });
    photo.frames = 3;
    photo
}

fn list(photos: Vec<Photo>) -> Value {
    Value::Photos(Arc::new(PhotoList::new(photos)))
}

fn image(level: f32) -> Value {
    Value::Image { data: Arc::new(crate::float_image::FloatImage::from_pixel(4, 2, 3, &[level; 3])), change_id: get_id() }
}

/// Runs an operation the way a node does, on a blocking thread.
async fn run_with(
    operation: Operation,
    values: Vec<(usize, Value)>,
    context: run_context::RunContext,
) -> (Result<OperationResponse, OperationError>, Vec<Input>) {
    tokio::task::spawn_blocking(move || {
        let mut inputs = operation.create_inputs();
        for (i, value) in values {
            inputs[i].value = value;
        }
        let _guard = run_context::set(context);
        (run(&operation, &mut inputs), inputs)
    })
    .await
    .unwrap()
}

async fn photos_of(operation: Operation, values: Vec<(usize, Value)>) -> Vec<Photo> {
    let (response, _) = run_with(operation, values, Default::default()).await;
    match &response.unwrap().responses[0].value {
        Value::Photos(list) => list.photos().to_vec(),
        other => panic!("expected photos, got {other:?}"),
    }
}

fn levels(photos: &[Photo]) -> Vec<u8> {
    photos.iter().map(|p| (p.row(0).unit(0) * 255.0).round() as u8).collect()
}

#[tokio::test]
async fn an_operation_runs_on_every_photo_in_order() {
    let many: Vec<Photo> = (0..20).map(|i| photo(&format!("p{i}"), i * 10)).collect();
    let result = photos_of(Operation::OpImageAdjustmentInvert, vec![(0, list(many))]).await;
    assert_eq!(levels(&result), (0..20).map(|i| 255 - i * 10).collect::<Vec<u8>>());
    assert_eq!(result[7].name, "p7");
    assert!(result[7].exposure.is_some());
    assert_eq!(result[7].frames, 3);
    assert_eq!(result[7].depth(), Depth::Eight);
}

#[tokio::test]
async fn sixteen_bit_photos_stay_sixteen_bit() {
    let deep = Photo::from_samples("raw", 1, 1, 1, Samples::U16(vec![1000])).unwrap();
    let result = photos_of(Operation::OpImageAdjustmentInvert, vec![(0, list(vec![deep]))]).await;
    assert_eq!(result[0].depth(), Depth::Sixteen);
    assert!((result[0].row(0).unit(0) * 65535.0 - 64535.0).abs() < 1.0);
}

#[tokio::test]
async fn a_developed_raw_no_longer_counts_as_plain_srgb_after_an_edit() {
    let mut raw = photo("raw", 100);
    raw.tone = Tone::Srgb;
    let result = photos_of(Operation::OpImageAdjustmentInvert, vec![(0, list(vec![raw]))]).await;
    assert_eq!(result[0].tone, Tone::Camera);
}

#[tokio::test]
async fn a_single_image_is_combined_with_every_photo() {
    let inputs = Operation::OpImageCombineBlend.create_inputs();
    let ports: Vec<usize> =
        (0..inputs.len()).filter(|i| inputs[*i].value.value_type() == ValueType::Image).collect();
    let photos = vec![photo("a", 0), photo("b", 100)];
    for (photos_at, image_at) in [(ports[0], ports[1]), (ports[1], ports[0])] {
        let values = vec![(photos_at, list(photos.clone())), (image_at, image(0.5))];
        assert_eq!(photos_of(Operation::OpImageCombineBlend, values).await.len(), 2);
    }
    // A list of one counts as a single image.
    let values = vec![(ports[0], list(photos.clone())), (ports[1], list(vec![photo("c", 9)]))];
    assert_eq!(photos_of(Operation::OpImageCombineBlend, values).await.len(), 2);

    let three = vec![photo("a", 0), photo("b", 1), photo("c", 2)];
    let values = vec![(ports[0], list(photos)), (ports[1], list(three))];
    let (response, _) = run_with(Operation::OpImageCombineBlend, values, Default::default()).await;
    assert!(response.unwrap_err().node_error.unwrap().contains("same number"));
}

#[tokio::test]
async fn a_node_without_an_image_output_asks_for_one_photo() {
    let values = vec![(0, list(vec![photo("a", 0)]))];
    let (response, _) = run_with(Operation::OpNumberImageMean, values, Default::default()).await;
    let error = response.unwrap_err();
    assert_eq!(error.input_errors[0].0, 0);
    assert!(error.node_error.unwrap().contains("pick photo"));
}

#[tokio::test]
async fn an_empty_list_gives_an_empty_list() {
    assert!(photos_of(Operation::OpImageAdjustmentInvert, vec![(0, list(vec![]))]).await.is_empty());
}

#[tokio::test]
async fn a_single_image_runs_as_ever() {
    let (response, _) = run_with(Operation::OpImageAdjustmentInvert, vec![(0, image(0.25))], Default::default()).await;
    match &response.unwrap().responses[0].value {
        Value::Image { data, .. } => assert!((data.get_pixel(0, 0)[0] - 0.75).abs() < 1e-6),
        other => panic!("expected an image, got {other:?}"),
    }
}

#[tokio::test]
async fn saving_a_list_writes_one_file_per_photo() {
    let dir = std::env::temp_dir().join("nodemangler_test_photo_map_save");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let values = vec![
        (0, list(vec![photo("IMG_1", 0), photo("IMG_2", 50)])),
        (1, Value::Path(dir.clone())),
        (2, Value::Text("moon".into())),
        (3, Value::ImageType(image::ImageFormat::Png)),
    ];
    let context = run_context::RunContext { force_save: true, ..Default::default() };
    let (response, _) = run_with(Operation::OpImageOutputFile, values, context).await;
    response.unwrap();
    let mut files: Vec<String> =
        std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().file_name().to_string_lossy().into_owned()).collect();
    files.sort();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(files.len(), 2, "{files:?}");
    assert!(files[0].contains("IMG_1") && files[1].contains("IMG_2"), "{files:?}");
}

#[tokio::test]
async fn a_pressed_save_button_is_released_again() {
    let button = Operation::OpImageOutputFile.create_inputs().iter().position(|i| i.name == "save").unwrap();
    let dir = std::env::temp_dir().join("nodemangler_test_photo_map_button");
    let _ = std::fs::remove_dir_all(&dir);
    let photos = list(vec![photo("a", 0)]);
    let values = vec![(0, photos), (1, Value::Path(dir.clone())), (button, Value::Bool(true))];
    let (response, inputs) = run_with(Operation::OpImageOutputFile, values, Default::default()).await;
    response.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(matches!(inputs[button].value, Value::Bool(false)));
    assert!(matches!(inputs[0].value, Value::Photos(_)), "the list itself stays connected");
}

/// Runs `histogram normalize` on a list and returns both outputs.
async fn normalized(photos: Vec<Photo>, method: &str, channels: &str) -> (Value, Value) {
    let text = |s: &str| Value::Text(s.to_string());
    let values = vec![(0, list(photos)), (1, text(method)), (2, text(channels))];
    let (response, _) = run_with(Operation::OpImageAdjustmentHistogramNormalize, values, Default::default()).await;
    let mut results = response.unwrap().responses.into_iter().map(|r| r.value);
    (results.next().unwrap(), results.next().unwrap())
}

/// A row of levels, all strongly orange if `orange`.
fn ramp(name: &str, from: u8, step: u8, orange: bool) -> Photo {
    let samples = (0..32u8).flat_map(|i| {
        let v = from + i * step;
        if orange { [v, v / 3, 0] } else { [v, v, v] }
    });
    Photo::from_samples(name, 32, 1, 3, Samples::U8(samples.collect())).unwrap()
}

fn farthest(a: &Photo, b: &Photo) -> f32 {
    let (a, b) = (a.to_image(), b.to_image());
    a.as_raw().iter().zip(b.as_raw()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

/// Every photo of a list has its own parameters and gets them back, even when
/// strong colours leave 0 to 1 on the way.
#[tokio::test]
async fn a_normalized_list_comes_back_photo_by_photo() {
    let photos = vec![ramp("dark", 0, 2, false), ramp("bright", 100, 4, false), ramp("lamp", 5, 7, true)];
    for method in ["equalize", "mean and deviation"] {
        for channels in ["color", "brightness"] {
            let (images, parameters) = normalized(photos.clone(), method, channels).await;
            let Value::Photos(images) = &images else { panic!("{images:?}") };
            assert!(images.photos().iter().all(|p| p.depth().bits() == 16));
            let back = photos_of(
                Operation::OpImageAdjustmentHistogramDenormalize,
                vec![(0, Value::Photos(images.clone())), (1, parameters)],
            )
            .await;
            for (back, photo) in back.iter().zip(&photos) {
                let off = farthest(back, photo);
                assert!(off < 0.5 / 255.0, "{method}, {channels}, {}: off by {off}", photo.name);
            }
        }
    }
}

#[tokio::test]
async fn one_photos_parameters_serve_the_whole_list() {
    let (images, _) = normalized(vec![ramp("dark", 0, 2, false), ramp("bright", 100, 4, false)], "mean and deviation", "brightness").await;
    let (_, one) = normalized(vec![ramp("model", 60, 3, false)], "mean and deviation", "brightness").await;
    let result = photos_of(Operation::OpImageAdjustmentHistogramDenormalize, vec![(0, images), (1, one)]).await;
    for photo in &result {
        assert!(farthest(photo, &ramp("model", 60, 3, false)) < 0.5 / 255.0, "{}", photo.name);
    }
}

#[tokio::test]
async fn parameters_of_another_number_of_photos_are_refused() {
    let photos = vec![photo("a", 1), photo("b", 2), photo("c", 3)];
    let (images, _) = normalized(photos.clone(), "equalize", "color").await;
    let (_, two) = normalized(photos[..2].to_vec(), "equalize", "color").await;
    let (result, _) =
        run_with(Operation::OpImageAdjustmentHistogramDenormalize, vec![(0, images), (1, two)], Default::default()).await;
    let error = result.unwrap_err();
    assert_eq!(error.input_errors[0].0, 1);
    assert!(error.node_error.unwrap().contains("2 photos, but the list has 3"));
}

/// Next to a dark street, a lamp is far brighter than the normalized range.
#[tokio::test]
async fn a_lamp_in_the_dark_survives_normalizing() {
    let mut samples = vec![10u8; 64 * 64 * 3];
    samples[..6].copy_from_slice(&[255, 180, 40, 255, 255, 255]);
    let street = Photo::from_samples("street", 64, 64, 3, Samples::U8(samples)).unwrap();
    for channels in ["color", "brightness"] {
        let (images, parameters) = normalized(vec![street.clone(), street.clone()], "mean and deviation", channels).await;
        let back = photos_of(Operation::OpImageAdjustmentHistogramDenormalize, vec![(0, images), (1, parameters)]).await;
        assert!(farthest(&back[1], &street) < 1.0 / 255.0, "{channels}: {}", farthest(&back[1], &street));
    }
}
