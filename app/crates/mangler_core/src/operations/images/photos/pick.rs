//! Outputs one photo of a list as an ordinary image.

use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::{input_error, photos_input};
use crate::convert_inputs;
use crate::get_id;
use crate::input::{Input, InputSettings};
use crate::node_settings::NodeSettings;
use crate::operations::{image_output, OperationError, OperationResponse, OutputResponse};
use crate::output::Output;
use crate::value::Value;

pub const PHOTOS: usize = 0;
pub const NUMBER: usize = 1;

/// Operation that takes one photo out of a list.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpImagePhotosPick {}

impl OpImagePhotosPick {
    pub fn settings() -> NodeSettings {
        NodeSettings {
            name: "pick photo".to_string(),
            description: "Takes one photo out of a list.".to_string(),
            help: "Outputs photo `number` of the list as an ordinary image, counted from 1. A number beyond the end gives the last photo. Use it for nodes that take a single image, such as 'sample pixel' or the measurements under numbers / image.".to_string(),
        }
    }

    pub fn create_inputs() -> Vec<Input> {
        vec![
            photos_input().with_description("The list to pick from."),
            Input::new(
                "number".to_string(),
                Value::Integer(1),
                Some(InputSettings::DragValue { clamp: Some((1.0, 10000.0)), speed: None }),
                None,
            )
            .with_description("Which photo to output, counted from 1."),
        ]
    }

    pub fn create_outputs() -> Vec<Output> {
        vec![
            image_output("output").with_description("The chosen photo."),
            Output::new("name".to_string(), Value::Text(String::new()), None).with_description("The photo's file name without extension."),
            Output::new("count".to_string(), Value::Integer(0), None).with_description("Number of photos in the list."),
        ]
    }

    pub async fn run(inputs: &mut [Input]) -> Result<OperationResponse, OperationError> {
        let start = Instant::now();
        convert_inputs! { inputs;
            Photos(list) = PHOTOS,
            Integer(number) = NUMBER,
        }
        let index = (number.max(1) as usize - 1).min(list.len().saturating_sub(1));
        let Some(photo) = list.photos().get(index) else {
            return Err(input_error(PHOTOS, "Connect a list of photos, for example from 'load photos'.".to_string()));
        };
        Ok(OperationResponse {
            time: start.elapsed(),
            responses: vec![
                OutputResponse { value: Value::Image { data: Arc::new(photo.to_image()), change_id: get_id() } },
                OutputResponse { value: Value::Text(photo.name.clone()) },
                OutputResponse { value: Value::Integer(list.len() as i32) },
            ],
        })
    }
}

#[cfg(test)]
#[path = "pick_tests.rs"]
mod tests;
