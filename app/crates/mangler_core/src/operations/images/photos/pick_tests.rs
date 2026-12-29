use super::*;
use crate::operations::images::photos::tests::{list_value, shoot};

async fn run(number: i32) -> (f32, String, i32) {
    let photo = |name: &str, light: f64| shoot(name, (2, 2), 1.0, move |_, _| light);
    let mut inputs = OpImagePhotosPick::create_inputs();
    inputs[PHOTOS].value = list_value(vec![photo("first", 0.0), photo("second", 1.0)]);
    inputs[NUMBER].value = Value::Integer(number);
    let values: Vec<Value> =
        OpImagePhotosPick::run(&mut inputs).await.unwrap().responses.into_iter().map(|r| r.value).collect();
    match &values[..] {
        [Value::Image { data, .. }, Value::Text(name), Value::Integer(count)] => {
            (data.get_pixel(0, 0)[0], name.clone(), *count)
        }
        other => panic!("unexpected outputs {other:?}"),
    }
}

#[tokio::test]
async fn photos_are_counted_from_one() {
    assert_eq!(run(1).await, (0.0, "first".to_string(), 2));
    assert_eq!(run(2).await, (1.0, "second".to_string(), 2));
}

#[tokio::test]
async fn a_number_past_the_end_gives_the_last_photo() {
    assert_eq!(run(50).await.1, "second");
}

#[tokio::test]
async fn an_empty_list_is_an_error() {
    let mut inputs = OpImagePhotosPick::create_inputs();
    assert_eq!(OpImagePhotosPick::run(&mut inputs).await.unwrap_err().input_errors[0].0, PHOTOS);
}
