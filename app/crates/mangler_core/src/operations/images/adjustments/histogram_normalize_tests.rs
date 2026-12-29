use super::*;
use crate::float_image::FloatImage;
use crate::value::ValueType;

async fn run(image: FloatImage, method: &str, channels: &str) -> Vec<Value> {
    let mut inputs = OpImageAdjustmentHistogramNormalize::create_inputs();
    inputs[0].value = Value::Image { data: Arc::new(image), change_id: get_id() };
    inputs[1].value = Value::Text(method.to_string());
    inputs[2].value = Value::Text(channels.to_string());
    let response = OpImageAdjustmentHistogramNormalize::run(&mut inputs).await.unwrap();
    response.responses.into_iter().map(|r| r.value).collect()
}

/// The dropdowns have to reach the right method.
#[tokio::test]
async fn the_settings_choose_what_is_measured() {
    for (method, channels, expected) in [
        ("equalize", "color", "equalize: R "),
        ("equalize", "brightness", "equalize: brightness "),
        ("mean and deviation", "color", "mean and deviation: L "),
        ("mean and deviation", "brightness", "mean and deviation: brightness "),
    ] {
        let results = run(FloatImage::from_pixel(4, 4, 3, &[0.2, 0.5, 0.7]), method, channels).await;
        assert_eq!(results[0].value_type(), ValueType::Image);
        let Value::HistogramParameters(list) = &results[1] else { panic!("{:?}", results[1]) };
        assert_eq!(list.sets().len(), 1);
        assert!(list.summary().starts_with(expected), "{}", list.summary());
    }
}
