//! Runs an image operation on every photo of a list.
//!
//! Operations take and return one float image. When a [`Value::Photos`] list
//! reaches an image port, the operation is run once per photo and the results
//! are collected into a new list, stored at each photo's own bit depth. That
//! makes `brighten`, `crop` or `to file` work on a whole burst without any of
//! them knowing about lists, while only a few photos exist as floats at a time.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use rayon::prelude::*;

use crate::float_image::FloatImage;
use crate::get_id;
use crate::histogram::ParameterList;
use crate::input::Input;
use crate::operations::{Operation, OperationError, OperationResponse, OutputResponse};
use crate::photos::{map_limited, Depth, Photo, PhotoList, Tone};
use crate::run_context;
use crate::value::{Value, ValueType};

/// Most photos processed at once.
const MAX_WORKERS: usize = 4;
/// Pixels processed at once. An operation holds at least two float copies of
/// its photo, so this keeps the work in flight to about 2 GB.
const PIXELS_IN_FLIGHT: usize = 64_000_000;

/// Runs `operation`, once per photo if an image port holds a list.
///
/// Must be called on a thread that belongs to a tokio runtime.
pub fn run(operation: &Operation, inputs: &mut [Input]) -> Result<OperationResponse, OperationError> {
    let runtime = tokio::runtime::Handle::current();
    let lists: Vec<(usize, Arc<PhotoList>)> = inputs
        .iter()
        .enumerate()
        .filter(|(_, input)| !input.accepts_any_type && input.default_value.value_type() == ValueType::Image)
        .filter_map(|(i, input)| match &input.value {
            Value::Photos(list) => Some((i, list.clone())),
            _ => None,
        })
        .collect();
    let Some((main_port, main)) = lists.iter().max_by_key(|(i, list)| (list.len(), std::cmp::Reverse(*i))) else {
        return runtime.block_on(operation.run(inputs));
    };
    if !operation.create_outputs().iter().any(|o| o.value.value_type() == ValueType::Image) {
        return Err(input_error(
            *main_port,
            "This node takes one image, not a list. Put a 'pick photo' node in between.",
        ));
    }
    if let Some((port, list)) = lists.iter().find(|(_, list)| list.len() != main.len() && list.len() != 1) {
        return Err(input_error(
            *port,
            &format!("Lists must have the same number of photos, but one has {} and another {}.", main.len(), list.len()),
        ));
    }

    // Histogram parameters come one set per photo, too.
    let parameters: Vec<(usize, Arc<ParameterList>)> = inputs
        .iter()
        .enumerate()
        .filter_map(|(i, input)| match &input.value {
            Value::HistogramParameters(list) if list.sets().len() > 1 => Some((i, list.clone())),
            _ => None,
        })
        .collect();
    if let Some((port, list)) = parameters.iter().find(|(_, list)| list.sets().len() != main.len()) {
        return Err(input_error(
            *port,
            &format!("These are the parameters of {} photos, but the list has {}.", list.sets().len(), main.len()),
        ));
    }

    let start = Instant::now();
    let context = run_context::current().unwrap_or_default();
    let shared: &[Input] = inputs;
    let first_inputs: Mutex<Option<Vec<Input>>> = Mutex::new(None);
    let pixels = main.photos().iter().map(|p| p.width() as usize * p.height() as usize).max().unwrap_or(1);
    let workers = (PIXELS_IN_FLIGHT / pixels.max(1)).clamp(1, MAX_WORKERS);

    let normalizes = matches!(operation, Operation::OpImageAdjustmentHistogramNormalize);
    let results = map_limited(main.len(), workers, |k| {
        let photo = &main.photos()[k];
        let mut own = shared.to_vec();
        for (port, list) in &lists {
            let source = &list.photos()[if list.len() == 1 { 0 } else { k }];
            own[*port].value = Value::Image { data: Arc::new(source.to_image()), change_id: get_id() };
        }
        for (port, list) in &parameters {
            own[*port].value = Value::HistogramParameters(Arc::new(ParameterList::new(vec![list.sets()[k].clone()])));
        }
        let _guard = run_context::set(run_context::RunContext {
            photo_stem: Some(photo.name.clone()),
            ..context.clone()
        });
        let response = runtime.block_on(operation.run(&mut own)).map_err(|mut e| {
            let message = e.node_error.take().or_else(|| e.input_errors.first().map(|(_, m)| m.clone()));
            e.node_error = Some(format!("{}: {}", photo.name, message.unwrap_or_default()));
            e
        })?;
        if k == 0 {
            *first_inputs.lock().unwrap_or_else(|e| e.into_inner()) = Some(own);
        }
        // Back to whole numbers right away, so the floats are freed
        // before this thread takes the next photo.
        Ok(response.responses.into_iter().map(|r| to_result(r.value, photo, normalizes)).collect::<Vec<_>>())
    })?;

    // Operations may change their own inputs (the save button resets itself).
    if let Some(changed) = first_inputs.into_inner().unwrap_or_else(|e| e.into_inner()) {
        for (i, input) in changed.into_iter().enumerate() {
            if lists.iter().all(|(port, _)| *port != i) && parameters.iter().all(|(port, _)| *port != i) {
                inputs[i] = input;
            }
        }
    }
    Ok(OperationResponse { time: start.elapsed(), responses: collect(operation, results) })
}

enum PerPhoto {
    Photo(Photo),
    Other(Value),
}

/// Results keep the depth of the photo they came from. A normalized photo needs
/// more to be undone later: 256 levels are too few where equalizing squeezed
/// rare values together, and strong colours can end up outside 0 to 1.
fn to_result(value: Value, source: &Photo, normalizes: bool) -> PerPhoto {
    match value {
        Value::Image { data, .. } => {
            let fits = |image: &FloatImage| image.as_slice().par_iter().all(|v| (0.0..=1.0).contains(v));
            let depth = match source.depth() {
                kept if !normalizes => kept,
                Depth::Eight | Depth::Sixteen if fits(&data) => Depth::Sixteen,
                _ => Depth::Fitted,
            };
            let mut photo = Photo::from_image(source.name.clone(), &data, depth);
            photo.exposure = source.exposure;
            photo.frames = source.frames;
            // The operation may have changed brightness in any way.
            photo.tone = Tone::Camera;
            PerPhoto::Photo(photo)
        }
        other => PerPhoto::Other(other),
    }
}

/// Turns one result list per photo into one value per output. Images and
/// histogram parameters are collected. Any other output has no list form, so it
/// reports the first photo's value.
fn collect(operation: &Operation, results: Vec<Vec<PerPhoto>>) -> Vec<OutputResponse> {
    if results.is_empty() {
        return operation
            .create_outputs()
            .into_iter()
            .map(|output| match output.value {
                Value::Image { .. } => Value::Photos(Arc::new(PhotoList::new(vec![]))),
                other => other,
            })
            .map(|value| OutputResponse { value })
            .collect();
    }
    let outputs = results.iter().map(Vec::len).min().unwrap_or(0);
    let mut columns: Vec<Vec<PerPhoto>> = (0..outputs).map(|_| Vec::with_capacity(results.len())).collect();
    for row in results {
        for (column, value) in columns.iter_mut().zip(row) {
            column.push(value);
        }
    }
    columns
        .into_iter()
        .map(|column| {
            let mut photos = Vec::with_capacity(column.len());
            let mut parameters = vec![];
            let mut other = None;
            for value in column {
                match value {
                    PerPhoto::Photo(photo) => photos.push(photo),
                    PerPhoto::Other(Value::HistogramParameters(list)) => parameters.extend_from_slice(list.sets()),
                    PerPhoto::Other(value) => other = other.or(Some(value)),
                }
            }
            if !parameters.is_empty() {
                return OutputResponse { value: Value::HistogramParameters(Arc::new(ParameterList::new(parameters))) };
            }
            OutputResponse { value: other.unwrap_or_else(|| Value::Photos(Arc::new(PhotoList::new(photos)))) }
        })
        .collect()
}

fn input_error(port: usize, message: &str) -> OperationError {
    OperationError { input_errors: vec![(port, message.to_string())], node_error: Some(message.to_string()) }
}

#[cfg(test)]
#[path = "photo_map_tests.rs"]
mod tests;
