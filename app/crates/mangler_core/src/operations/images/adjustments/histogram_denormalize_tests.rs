use super::*;
use crate::float_image::FloatImage;
use crate::histogram::{Method, Parameters};

async fn run(parameters: Vec<Arc<Parameters>>) -> Result<OperationResponse, OperationError> {
    let mut inputs = OpImageAdjustmentHistogramDenormalize::create_inputs();
    let data = Arc::new(FloatImage::from_pixel(2, 2, 3, &[0.5, 0.5, 0.5]));
    inputs[0].value = Value::Image { data, change_id: get_id() };
    inputs[PARAMETERS].value = Value::HistogramParameters(Arc::new(ParameterList::new(parameters)));
    OpImageAdjustmentHistogramDenormalize::run(&mut inputs).await
}

fn set(level: f32) -> Arc<Parameters> {
    let image = FloatImage::from_pixel(2, 2, 3, &[level; 3]);
    Arc::new(Parameters::measure(&image, Method::MeanDeviation, false))
}

#[tokio::test]
async fn the_average_becomes_that_of_the_parameters() {
    let response = run(vec![set(0.8)]).await.unwrap();
    let Value::Image { data, .. } = &response.responses[0].value else { panic!() };
    assert!((data.get_pixel(0, 0)[0] - 0.8).abs() < 1e-5);
}

#[tokio::test]
async fn it_says_what_is_missing() {
    let nothing = run(vec![]).await.unwrap_err();
    assert!(nothing.node_error.unwrap().contains("Connect"));
    let many = run(vec![set(0.1), set(0.2)]).await.unwrap_err();
    assert!(many.node_error.unwrap().contains("2 photos"));
    assert_eq!(many.input_errors[0].0, PARAMETERS);
}
