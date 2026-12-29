//! Undoes `histogram normalize`, with the same picture's parameters or another's.

use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::convert_inputs;
use crate::get_id;
use crate::histogram::ParameterList;
use crate::input::Input;
use crate::node_settings::NodeSettings;
use crate::operations::{image_input, image_output, OperationError, OperationResponse, OutputResponse};
use crate::output::Output;
use crate::value::Value;

const PARAMETERS: usize = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpImageAdjustmentHistogramDenormalize {}

impl OpImageAdjustmentHistogramDenormalize {
    pub fn settings() -> NodeSettings {
        NodeSettings {
            name: "histogram denormalize".to_string(),
            description: "Gives a normalized image the histogram that the parameters describe.".to_string(),
            help: "The way back from 'histogram normalize'. With the parameters of the same photo it restores that photo, along with any edit made in between. With the parameters of another photo it gives the picture that photo's look.\n\nThe picture and the parameters must come from 'histogram normalize' nodes with the same settings. The parameters know which method they belong to, but a picture does not show how it was normalized, so a mix-up cannot be detected.\n\nParameters of a single photo are used for every photo of a list. Parameters of a list are paired with its photos in order.".to_string(),
        }
    }

    pub fn create_inputs() -> Vec<Input> {
        vec![
            image_input("image").with_description("A picture from 'histogram normalize'."),
            Input::new(
                "parameters".to_string(),
                Value::HistogramParameters(Arc::new(ParameterList::new(vec![]))),
                None,
                None,
            )
            .with_description("Parameters from 'histogram normalize', of this photo or of the one whose look to take."),
        ]
    }

    pub fn create_outputs() -> Vec<Output> {
        vec![image_output("image").with_description("The picture with the histogram the parameters describe.")]
    }

    pub async fn run(inputs: &mut [Input]) -> Result<OperationResponse, OperationError> {
        let start = Instant::now();
        convert_inputs! { inputs;
            Image(image) = 0,
            HistogramParameters(parameters) = PARAMETERS,
        }
        let message = match parameters.sets() {
            [one] => {
                let data = Arc::new(one.denormalize(&image));
                return Ok(OperationResponse {
                    time: start.elapsed(),
                    responses: vec![OutputResponse { value: Value::Image { data, change_id: get_id() } }],
                });
            }
            [] => "Connect the parameters of a 'histogram normalize' node.".to_string(),
            many => format!(
                "These are the parameters of {} photos, but there is only one picture. Put a 'pick photo' node in front of 'histogram normalize'.",
                many.len()
            ),
        };
        Err(OperationError { input_errors: vec![(PARAMETERS, message.clone())], node_error: Some(message) })
    }
}

#[cfg(test)]
#[path = "histogram_denormalize_tests.rs"]
mod tests;
