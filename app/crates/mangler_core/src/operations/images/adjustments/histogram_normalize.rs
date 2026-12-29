//! Normalizes the histogram of an image and gives out what is needed to undo it.
//!
//! The method itself lives in [`crate::histogram`]. The other half is
//! `histogram denormalize`.

use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::convert_inputs;
use crate::get_id;
use crate::histogram::{Method, ParameterList, Parameters};
use crate::input::{Input, InputSettings};
use crate::node_settings::NodeSettings;
use crate::operations::{image_input, image_output, OperationError, OperationResponse, OutputResponse};
use crate::output::Output;
use crate::value::Value;

const EQUALIZE: &str = "equalize";
const MEAN_DEVIATION: &str = "mean and deviation";
const COLOR: &str = "color";
const BRIGHTNESS: &str = "brightness";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpImageAdjustmentHistogramNormalize {}

impl OpImageAdjustmentHistogramNormalize {
    pub fn settings() -> NodeSettings {
        NodeSettings {
            name: "histogram normalize".to_string(),
            description: "Normalizes the histogram and gives out the parameters to undo it.".to_string(),
            help: "Brings the histogram of any picture to the same standard form. \"parameters\" holds what was measured to do so; 'histogram denormalize' takes it to go back.\n\nTo give photo A the look of photo B: normalize both with the same settings, then connect the image of A and the parameters of B to 'histogram denormalize'. To give a whole list of photos the same brightness, normalize the list and denormalize it with the parameters of one photo.\n\n\"equalize\" makes every value equally common (histogram equalization), so a transfer matches the whole histogram. It can bring out noise and steps when one value covers a large area, such as a black sky. \"mean and deviation\" only moves the average and scales the contrast, like the colour transfer of Reinhard, Ashikhmin, Gooch and Shirley (2001). It is gentler; for colour it works in CIELAB instead of the paper's own colour space, which cannot represent black.\n\n\"brightness\" keeps the colours; \"color\" normalizes R, G and B, or L, a and b, each on its own.\n\nThe normalized photos of a list are stored with 16 bits. Photos of different exposure lose their differences here, so do not normalize them before merging to HDR.".to_string(),
        }
    }

    pub fn create_inputs() -> Vec<Input> {
        let dropdown = |name: &str, options: [&str; 2]| {
            Input::new(
                name.to_string(),
                Value::Text(options[0].to_string()),
                Some(InputSettings::Dropdown { options: options.iter().map(|o| o.to_string()).collect() }),
                None,
            )
        };
        vec![
            image_input("image").with_description("Picture to normalize."),
            dropdown("method", [MEAN_DEVIATION, EQUALIZE]).with_description(
                "\"mean and deviation\" sets the average and the width of the histogram. \"equalize\" evens out all of it.",
            ),
            dropdown("channels", [COLOR, BRIGHTNESS])
                .with_description("\"color\" normalizes colours too; \"brightness\" leaves them as they are."),
        ]
    }

    pub fn create_outputs() -> Vec<Output> {
        vec![
            image_output("image").with_description("The picture with a normalized histogram."),
            Output::new(
                "parameters".to_string(),
                Value::HistogramParameters(Arc::new(ParameterList::new(vec![]))),
                None,
            )
            .with_description("What was measured, for 'histogram denormalize'. A list of photos gives one set per photo."),
        ]
    }

    pub async fn run(inputs: &mut [Input]) -> Result<OperationResponse, OperationError> {
        let start = Instant::now();
        convert_inputs! { inputs;
            Image(image) = 0,
            Text(method) = 1,
            Text(channels) = 2,
        }
        let method = if method == EQUALIZE { Method::Equalize } else { Method::MeanDeviation };
        let parameters = Parameters::measure(&image, method, channels != BRIGHTNESS);
        let normalized = parameters.normalize(&image);
        Ok(OperationResponse {
            time: start.elapsed(),
            responses: vec![
                OutputResponse { value: Value::Image { data: Arc::new(normalized), change_id: get_id() } },
                OutputResponse {
                    value: Value::HistogramParameters(Arc::new(ParameterList::new(vec![Arc::new(parameters)]))),
                },
            ],
        })
    }
}

#[cfg(test)]
#[path = "histogram_normalize_tests.rs"]
mod tests;
