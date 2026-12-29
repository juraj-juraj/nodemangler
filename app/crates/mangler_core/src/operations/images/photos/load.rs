//! Loads the photos of a folder as one list.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use image::ImageReader;
use serde::{Deserialize, Serialize};

use super::{input_error, photos_output, report_output};
use crate::convert_inputs;
use crate::input::{FileDialogType, Input, InputSettings, PathSettings};
use crate::node_settings::NodeSettings;
use crate::operations::images::inputs::file::{is_raw_file, load_image_from_path_with_raw_options};
use crate::operations::images::inputs::from_folder::{list_image_files, resolve_folder};
use crate::operations::images::inputs::raw_decode::RawOptions;
use crate::operations::{OperationError, OperationResponse, OutputResponse};
use crate::output::Output;
use crate::photos::exposure::read_exposure;
use crate::photos::{map_limited, Depth, Photo, PhotoList, Tone};
use crate::value::Value;

pub const FOLDER: usize = 0;
pub const LEAVE_OUT: usize = 1;
pub const MAX_SIZE: usize = 2;

/// Files decoded at once. A decoder needs several times the memory of the
/// photo it produces, a camera RAW one especially.
const PARALLEL_DECODES: usize = 4;
/// Largest list allowed, so that choosing a folder with a thousand photos gives
/// an error instead of a computer that runs out of memory.
const MAX_BYTES: usize = 8_000_000_000;

/// Operation that loads a folder of photos.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpImagePhotosLoad {}

impl OpImagePhotosLoad {
    pub fn settings() -> NodeSettings {
        NodeSettings {
            name: "load photos".to_string(),
            description: "Loads all photos of a folder as one list.".to_string(),
            help: "Reads every image in `folder` (not in its subfolders), sorted by name, and sends them on together over one connection. Follow it with an align node and 'merge robertson' to combine a series, or with any image node: 'brighten', 'crop' and the rest then run on each photo, and 'to file' saves each one under its own name.\n\nPhotos keep the depth of their file: 8 bit for a JPEG, 16 bit for a camera raw file. Raw files are developed with the camera's white balance and sRGB encoding. The shutter time, ISO and aperture are read from the file for 'merge robertson' to use.\n\nTo skip some photos, list them in `leave out` separated by commas. Either the full name (`IMG_8469`) or just its number (`8469`) works.\n\nTogether the photos may take up to 8 GB. `max size` makes them smaller while loading.".to_string(),
        }
    }

    pub fn create_inputs() -> Vec<Input> {
        vec![
            Input::new(
                "folder".to_string(),
                Value::Path(PathBuf::new()),
                Some(InputSettings::Path(Box::new(PathSettings {
                    extension_filter: vec![],
                    set_directory: None,
                    set_file_name: None,
                    set_title: Some("photo folder".to_string()),
                    file_dialog_type: FileDialogType::PickFolder,
                }))),
                None,
            )
            .with_description("Folder with the photos. A relative path starts at the graph's own folder."),
            Input::new("leave out".to_string(), Value::Text(String::new()), Some(InputSettings::SingleLineText), None)
                .with_description("Photos to skip, separated by commas: file names without extension, or just the number at the end of the name."),
            Input::new(
                "max size".to_string(),
                Value::Integer(0),
                Some(InputSettings::DragValue { clamp: Some((0.0, 16384.0)), speed: None }),
                None,
            )
            .with_description("Shrink photos whose longer edge exceeds this many pixels. 0 keeps the full size."),
        ]
    }

    pub fn create_outputs() -> Vec<Output> {
        vec![
            photos_output().with_description("The photos, sorted by file name."),
            Output::new("count".to_string(), Value::Integer(0), None).with_description("Number of photos loaded."),
            report_output("What was loaded, and any file that could not be read."),
        ]
    }

    pub async fn run(inputs: &mut [Input]) -> Result<OperationResponse, OperationError> {
        let start = Instant::now();
        convert_inputs! { inputs;
            Path(folder) = FOLDER,
            Text(leave_out) = LEAVE_OUT,
            Integer(max_size) = MAX_SIZE,
        }
        let graph_dir = crate::run_context::current().and_then(|c| c.graph_dir);
        let Some(dir) = resolve_folder(&folder, graph_dir.as_deref()) else {
            return Err(input_error(FOLDER, "Choose a folder with photos.".to_string()));
        };
        let files = list_image_files(&dir)
            .map_err(|e| input_error(FOLDER, format!("Could not read the folder: {e}")))?;
        let files = without(files, &leave_out).map_err(|e| input_error(LEAVE_OUT, e))?;
        if files.is_empty() {
            return Err(input_error(FOLDER, format!("There are no photos to load in {}.", dir.display())));
        }
        let max_size = (max_size > 0).then_some(max_size as u32);
        let (photos, problems) = load_files(&files, max_size, MAX_BYTES).map_err(|e| input_error(MAX_SIZE, e))?;
        if photos.is_empty() {
            return Err(input_error(FOLDER, format!("None of the photos could be read. {}", problems.join("; "))));
        }

        let list = PhotoList::new(photos);
        let mut report = list.summary();
        let without_exposure = list.photos().iter().filter(|p| p.exposure.is_none()).count();
        if without_exposure > 0 {
            report += &format!("\n{without_exposure} without shutter time, so their exposure is unknown");
        }
        for problem in &problems {
            report += &format!("\nnot loaded: {problem}");
        }
        let count = list.len() as i32;
        Ok(OperationResponse {
            time: start.elapsed(),
            responses: vec![
                OutputResponse { value: Value::Photos(Arc::new(list)) },
                OutputResponse { value: Value::Integer(count) },
                OutputResponse { value: Value::Text(report) },
            ],
        })
    }
}

fn stem(path: &Path) -> String {
    path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Whether `entry` means the photo called `name`: the whole name, or the
/// complete number or word at its end (`8469` for `IMG_8469`, but not `69`).
fn names_photo(entry: &str, name: &str) -> bool {
    let (entry, name) = (entry.to_lowercase(), name.to_lowercase());
    match name.strip_suffix(&entry) {
        Some(rest) => match (rest.chars().last(), entry.chars().next()) {
            (Some(before), Some(first)) => !before.is_alphanumeric() || before.is_ascii_digit() != first.is_ascii_digit(),
            _ => true,
        },
        None => false,
    }
}

/// Drops the files listed in `leave_out`. An entry that matches no file is an
/// error, since the photo it meant would otherwise be merged unnoticed.
fn without(files: Vec<PathBuf>, leave_out: &str) -> Result<Vec<PathBuf>, String> {
    let entries: Vec<&str> = leave_out.split([',', ';', '\n']).map(str::trim).filter(|e| !e.is_empty()).collect();
    if let Some(unknown) = entries.iter().find(|e| !files.iter().any(|f| names_photo(e, &stem(f)))) {
        return Err(format!("No photo is called \"{unknown}\"."));
    }
    Ok(files.into_iter().filter(|f| !entries.iter().any(|e| names_photo(e, &stem(f)))).collect())
}

/// Decodes the files. Unreadable ones are returned as messages; exceeding
/// `max_bytes` in total is an error.
fn load_files(files: &[PathBuf], max_size: Option<u32>, max_bytes: usize) -> Result<(Vec<Photo>, Vec<String>), String> {
    let used = AtomicUsize::new(0);
    let problems = Mutex::new(vec![]);
    let loaded = map_limited(files.len(), PARALLEL_DECODES, |i| {
        let path = &files[i];
        match load_photo(path, max_size) {
            Ok(photo) => {
                let total = used.fetch_add(photo.bytes(), Ordering::Relaxed) + photo.bytes();
                if total > max_bytes {
                    return Err(format!(
                        "These {} photos need more than {:.0} GB of memory. Set a smaller 'max size' or leave some out.",
                        files.len(),
                        max_bytes as f64 / 1e9
                    ));
                }
                Ok(Some(photo))
            }
            Err(e) => {
                let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                problems.lock().unwrap_or_else(|p| p.into_inner()).push(format!("{name}: {e}"));
                Ok(None)
            }
        }
    })?;
    let mut photos: Vec<Photo> = loaded.into_iter().flatten().collect();
    make_names_unique(&mut photos);
    let mut problems = problems.into_inner().unwrap_or_else(|p| p.into_inner());
    problems.sort();
    Ok((photos, problems))
}

/// Reads one file at the depth it offers.
fn load_photo(path: &Path, max_size: Option<u32>) -> Result<Photo, String> {
    let name = stem(path);
    let raw = is_raw_file(path);
    let extension = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let own_decoder = raw || ["jxl", "psd", "heic", "heif"].contains(&extension.as_str());
    let mut photo = if own_decoder {
        let options = RawOptions { max_dimension: max_size, ..RawOptions::default() };
        let image = load_image_from_path_with_raw_options(path, &options)?;
        let depth = if raw { Depth::Sixteen } else { Depth::needed_by(&image) };
        Photo::from_image(name, &image, depth)
    } else {
        let image = ImageReader::open(path).map_err(|e| e.to_string())?.decode().map_err(|e| e.to_string())?;
        Photo::from_dynamic(name, image)
    };
    if let Some(max) = max_size.filter(|max| photo.width().max(photo.height()) > *max) {
        let small = photo.to_image().resize_fit_premultiplied(max, max);
        photo = Photo::from_image(photo.name.clone(), &small, photo.depth());
    }
    photo.exposure = read_exposure(path);
    // We developed raw files ourselves, with a plain sRGB curve.
    photo.tone = if raw { Tone::Srgb } else { Tone::Camera };
    Ok(photo)
}

/// `a.jpg` and `a.png` would otherwise save over each other.
fn make_names_unique(photos: &mut [Photo]) {
    let mut taken: HashSet<String> = HashSet::new();
    for photo in photos {
        let base = photo.name.clone();
        let mut n = 2;
        while !taken.insert(photo.name.to_lowercase()) {
            photo.name = format!("{base}_{n}");
            n += 1;
        }
    }
}

#[cfg(test)]
#[path = "load_tests.rs"]
mod tests;
