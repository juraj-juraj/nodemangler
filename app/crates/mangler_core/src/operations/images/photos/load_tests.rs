use super::*;

/// A folder of its own for one test, removed afterwards.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let dir = std::env::temp_dir().join(format!("nodemangler_test_load_photos_{name}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Folder(dir)
    }

    fn eight(self, name: &str, width: u32, height: u32) -> Folder {
        image::RgbImage::from_pixel(width, height, image::Rgb([10, 20, 30])).save(self.0.join(name)).unwrap();
        self
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn run(folder: &Folder, leave_out: &str, max_size: i32) -> Result<(Vec<Photo>, i32, String), OperationError> {
    let mut inputs = OpImagePhotosLoad::create_inputs();
    inputs[FOLDER].value = Value::Path(folder.0.clone());
    inputs[LEAVE_OUT].value = Value::Text(leave_out.to_string());
    inputs[MAX_SIZE].value = Value::Integer(max_size);
    let values: Vec<Value> = OpImagePhotosLoad::run(&mut inputs).await?.responses.into_iter().map(|r| r.value).collect();
    match &values[..] {
        [Value::Photos(list), Value::Integer(count), Value::Text(report)] => {
            Ok((list.photos().to_vec(), *count, report.clone()))
        }
        other => panic!("unexpected outputs {other:?}"),
    }
}

#[tokio::test]
async fn photos_come_sorted_and_at_their_own_depth() {
    let folder = Folder::new("depth").eight("b.png", 6, 4).eight("a.png", 6, 4);
    image::ImageBuffer::<image::Luma<u16>, _>::from_pixel(6, 4, image::Luma([300u16])).save(folder.0.join("c.png")).unwrap();
    std::fs::write(folder.0.join("notes.txt"), "not a photo").unwrap();
    let (photos, count, _) = run(&folder, "", 0).await.unwrap();
    let names: Vec<&str> = photos.iter().map(|p| p.name.as_str()).collect();
    assert_eq!((names, count), (vec!["a", "b", "c"], 3));
    assert_eq!([photos[0].depth(), photos[2].depth()], [Depth::Eight, Depth::Sixteen]);
    assert_eq!(photos[0].bytes(), 6 * 4 * 3);
    assert!((photos[2].row(0).unit(0) * 65535.0 - 300.0).abs() < 1e-2);
}

#[tokio::test]
async fn photos_can_be_left_out_by_name_or_number() {
    let folder = Folder::new("leave_out").eight("IMG_8469.png", 2, 2).eight("IMG_8470.png", 2, 2).eight("IMG_8471.png", 2, 2);
    let (photos, _, _) = run(&folder, "8469, img_8471", 0).await.unwrap();
    assert_eq!(photos.len(), 1);
    assert_eq!(photos[0].name, "IMG_8470");
    let error = run(&folder, "9999", 0).await.unwrap_err();
    assert_eq!(error.input_errors[0].0, LEAVE_OUT);
    assert!(error.node_error.unwrap().contains("9999"));
}

#[test]
fn a_number_must_match_whole() {
    assert!(names_photo("8469", "IMG_8469"));
    assert!(names_photo("8469", "img8469"));
    assert!(names_photo("IMG_8469", "IMG_8469"));
    assert!(!names_photo("69", "IMG_8469"));
    assert!(!names_photo("8469", "IMG_84690"));
}

#[tokio::test]
async fn large_photos_are_shrunk_on_request() {
    let folder = Folder::new("max_size").eight("a.png", 200, 100);
    let (photos, _, _) = run(&folder, "", 50).await.unwrap();
    assert_eq!(photos[0].dimensions(), (50, 25));
    assert_eq!(photos[0].depth(), Depth::Eight);
    let (photos, _, _) = run(&folder, "", 500).await.unwrap();
    assert_eq!(photos[0].dimensions(), (200, 100));
}

#[tokio::test]
async fn a_broken_file_is_reported_and_the_rest_loads() {
    let folder = Folder::new("broken").eight("good.png", 2, 2);
    std::fs::write(folder.0.join("bad.jpg"), "this is no picture").unwrap();
    let (photos, _, report) = run(&folder, "", 0).await.unwrap();
    assert_eq!(photos.len(), 1);
    assert!(report.contains("not loaded: bad.jpg"), "{report}");
}

#[tokio::test]
async fn empty_and_missing_folders_are_errors() {
    let folder = Folder::new("empty");
    assert_eq!(run(&folder, "", 0).await.unwrap_err().input_errors[0].0, FOLDER);
    let missing = Folder(folder.0.join("nowhere"));
    assert_eq!(run(&missing, "", 0).await.unwrap_err().input_errors[0].0, FOLDER);
}

#[test]
fn too_many_pixels_stop_the_loading() {
    let folder = Folder::new("memory").eight("a.png", 100, 100).eight("b.png", 100, 100);
    let files = list_image_files(&folder.0).unwrap();
    assert!(load_files(&files, None, 60_000).is_ok());
    assert!(load_files(&files, None, 50_000).err().unwrap().contains("max size"));
}

#[tokio::test]
async fn photos_with_the_same_stem_get_different_names() {
    let folder = Folder::new("names").eight("a.png", 2, 2).eight("a.bmp", 2, 2);
    let (photos, _, _) = run(&folder, "", 0).await.unwrap();
    assert_eq!((photos[0].name.as_str(), photos[1].name.as_str()), ("a", "a_2"));
}
