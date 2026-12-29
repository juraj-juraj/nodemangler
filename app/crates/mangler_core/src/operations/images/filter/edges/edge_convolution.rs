//! Edge detection by sliding a small matrix over the image (convolution).
//!
//! At every pixel the matrix is laid over the 3x3 neighbourhood, the numbers
//! that lie on top of each other are multiplied, and the products are added
//! up. The numbers of an edge matrix sum to zero, so an even area gives 0 and
//! only a change of brightness leaves something.
//!
//! `edge detect` is the Sobel case of this alone, and `convolution` takes any
//! matrix typed in by hand. This node offers the classic edge matrices to
//! choose from, on one common scale so that they can be compared.

use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::convert_inputs;
use crate::float_image::FloatImage;
use crate::get_id;
use crate::input::{Input, InputSettings};
use crate::luma::rec709_px;
use crate::node_settings::NodeSettings;
use crate::operations::{image_input, image_output, OperationError, OperationResponse, OutputResponse};
use crate::output::Output;
use crate::value::Value;

/// A 3x3 matrix, row by row from the top left.
type Matrix = [f32; 9];

const SOBEL: &str = "sobel";
const PREWITT: &str = "prewitt";
const ROBERTS: &str = "roberts";
const KIRSCH: &str = "kirsch";
const LAPLACIAN: &str = "laplacian";

/// How the results of several matrices become one number.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Combine {
    /// Root of the sum of squares: the length of the gradient for two
    /// matrices at a right angle, the absolute value for a single one.
    Length,
    /// The largest one, for matrices that each look in another direction.
    /// Without the sign: publications disagree on it, and it would make one
    /// side of every edge weaker than the other.
    Strongest,
}

/// The matrices of one method.
struct EdgeMatrices {
    matrices: Vec<Matrix>,
    combine: Combine,
    /// What a sharp straight edge from 0 to 1 gives. Dividing by it puts all
    /// methods on the same scale.
    full_edge: f32,
}

impl EdgeMatrices {
    /// The matrices behind a name of the dropdown; Sobel for an unknown name.
    fn named(name: &str) -> Self {
        let length = |matrices: Vec<Matrix>, full_edge: f32| Self { matrices, combine: Combine::Length, full_edge };
        match name {
            PREWITT => length(
                vec![
                    [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0],
                    [-1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                ],
                3.0,
            ),
            // 2x2 in the original, here in the lower right of the 3x3.
            ROBERTS => length(
                vec![
                    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0],
                ],
                std::f32::consts::SQRT_2,
            ),
            KIRSCH => Self { matrices: kirsch(), combine: Combine::Strongest, full_edge: 15.0 },
            LAPLACIAN => length(vec![[1.0, 1.0, 1.0, 1.0, -8.0, 1.0, 1.0, 1.0, 1.0]], 3.0),
            _ => length(
                vec![
                    [-1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0],
                    [-1.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0],
                ],
                4.0,
            ),
        }
    }

    /// How strong the edge in the middle of a 3x3 neighbourhood is.
    #[inline]
    fn apply(&self, neighbours: &Matrix) -> f32 {
        let products = self
            .matrices
            .iter()
            .map(|matrix| matrix.iter().zip(neighbours).map(|(weight, value)| weight * value).sum::<f32>());
        let combined = match self.combine {
            Combine::Length => products.map(|sum| sum * sum).sum::<f32>().sqrt(),
            Combine::Strongest => products.map(f32::abs).fold(0.0, f32::max),
        };
        combined / self.full_edge
    }
}

/// Kirsch's eight compass matrices: three 5s that walk around the rim, one
/// step per matrix, with -3 on the rest of it.
fn kirsch() -> Vec<Matrix> {
    /// The rim of the matrix, clockwise from the top left.
    const RIM: [usize; 8] = [0, 1, 2, 5, 8, 7, 6, 3];
    (0..8)
        .map(|turn| {
            let mut matrix = [0.0; 9];
            for (step, &place) in RIM.iter().enumerate() {
                matrix[place] = if (step + 8 - turn) % 8 < 3 { 5.0 } else { -3.0 };
            }
            matrix
        })
        .collect()
}

/// Edge detection with a choice of the classic matrices.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpImageAdjustmentEdgeConvolution {}

impl OpImageAdjustmentEdgeConvolution {
    pub fn settings() -> NodeSettings {
        NodeSettings {
            name: "edge convolution".to_string(),
            description: "Finds edges by sliding a small matrix over the image.".to_string(),
            help: "At every pixel a 3x3 matrix is laid over the brightness of the pixel and its neighbours, the numbers on top of each other are multiplied and the products added up. The numbers of the matrix sum to zero, so even areas turn black and only changes of brightness stay.\n\n\"sobel\" is the usual choice: one matrix for upright edges, one for level ones, joined as sqrt(a^2 + b^2). The middle row counts double, which calms noise a little.\n\"prewitt\" is the same without the double weight; the result looks much alike.\n\"roberts\" compares only the two diagonals of 2x2 pixels. Thinnest lines, half a pixel off to the upper left, and more sensitive to noise.\n\"kirsch\" turns one matrix into eight directions and keeps the strongest answer.\n\"laplacian\" is a single matrix that reacts to a bend in brightness, not to a slope. It draws a double line along an edge and brings out noise most, so blur first.\n\nAll of them are scaled so that a sharp edge from black to white gives white at strength 1. Edges inside a photo are far weaker: the surface of the Moon needs a strength of about 10, by which time its rim is long white. If noise shows up, put 'blur' in front or stack several photos first.\n\n'edge detect' is Sobel alone, four times as strong at the same setting. For a matrix of your own use 'convolution'; 'canny' gives clean one-pixel lines.".to_string(),
        }
    }

    pub fn create_inputs() -> Vec<Input> {
        vec![
            image_input("image").with_description("Picture to find edges in. Only its brightness is used."),
            Input::new(
                "matrix".to_string(),
                Value::Text(SOBEL.to_string()),
                Some(InputSettings::Dropdown {
                    options: [SOBEL, PREWITT, ROBERTS, KIRSCH, LAPLACIAN].map(String::from).to_vec(),
                }),
                None,
            )
            .with_description("Which matrix slides over the picture. The help text compares them."),
            Input::new(
                "strength".to_string(),
                Value::Decimal(1.0),
                Some(InputSettings::Slider { range: (0.0, 20.0), step_by: Some(0.1), clamp_to_range: false }),
                None,
            )
            .with_description("Multiplies the result. At 1 a sharp edge from black to white is white."),
        ]
    }

    pub fn create_outputs() -> Vec<Output> {
        vec![image_output("output").with_description("Edges in white on black. Transparency is kept.")]
    }

    pub async fn run(inputs: &mut [Input]) -> Result<OperationResponse, OperationError> {
        let start = Instant::now();
        convert_inputs! { inputs;
            Image(image) = 0,
            Text(matrix) = 1,
            Decimal(strength) = 2,
        }
        let edges = find_edges(&image, &EdgeMatrices::named(&matrix), strength);
        Ok(OperationResponse {
            time: start.elapsed(),
            responses: vec![OutputResponse { value: Value::Image { data: Arc::new(edges), change_id: get_id() } }],
        })
    }
}

/// Slides the matrices over the brightness of `image`. Beyond the border the
/// outermost pixel repeats, so the border itself is no edge.
fn find_edges(image: &FloatImage, matrices: &EdgeMatrices, strength: f32) -> FloatImage {
    let (width, height) = (image.width() as usize, image.height() as usize);
    let channels = image.channels() as usize;
    let mut output = FloatImage::new(image.width(), image.height(), image.channels());
    if width == 0 || height == 0 {
        return output;
    }

    let brightness: Vec<f32> = image.as_raw().par_chunks(channels).map(rec709_px).collect();
    let has_alpha = channels == 2 || channels == 4;
    let colors = if has_alpha { channels - 1 } else { channels };

    output.as_raw_mut().par_chunks_mut(width * channels).enumerate().for_each(|(y, out_row)| {
        let row = |y: usize| &brightness[y * width..(y + 1) * width];
        let rows = [row(y.saturating_sub(1)), row(y), row((y + 1).min(height - 1))];
        for (x, pixel) in out_row.chunks_mut(channels).enumerate() {
            let columns = [x.saturating_sub(1), x, (x + 1).min(width - 1)];
            let neighbours = std::array::from_fn(|i| rows[i / 3][columns[i % 3]]);
            pixel[..colors].fill((matrices.apply(&neighbours) * strength).clamp(0.0, 1.0));
            if has_alpha {
                pixel[colors] = image.as_raw()[(y * width + x) * channels + colors];
            }
        }
    });
    output
}

#[cfg(test)]
#[path = "edge_convolution_tests.rs"]
mod tests;
