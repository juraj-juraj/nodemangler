use super::*;
use mangler_core::photos::{Photo, Samples};

fn list(levels: &[u8]) -> PhotoList {
    let photo = |v: &u8| Photo::from_samples(format!("photo {v}"), 2, 1, 1, Samples::U8(vec![*v; 2])).unwrap();
    PhotoList::new(levels.iter().map(photo).collect())
}

fn level(viewer: &mut PhotoViewer, list: &PhotoList) -> u8 {
    let (image, _) = viewer.image(list).unwrap();
    (image.get_pixel(0, 0)[0] * 255.0).round() as u8
}

#[test]
fn flipping_goes_around_both_ends() {
    let list = list(&[10, 20, 30]);
    let mut viewer = PhotoViewer::default();
    assert_eq!(level(&mut viewer, &list), 10);
    viewer.turn(&list, 1);
    assert_eq!(level(&mut viewer, &list), 20);
    viewer.turn(&list, 2);
    assert_eq!(level(&mut viewer, &list), 10);
    viewer.turn(&list, -1);
    assert_eq!(level(&mut viewer, &list), 30);
}

#[test]
fn the_place_survives_a_shorter_list() {
    let (long, short) = (list(&[10, 20, 30]), list(&[40]));
    let mut viewer = PhotoViewer::default();
    viewer.turn(&long, 2);
    assert_eq!(level(&mut viewer, &short), 40);
    assert_eq!(level(&mut viewer, &long), 30);
}

#[test]
fn an_empty_list_shows_nothing() {
    let mut viewer = PhotoViewer::default();
    viewer.turn(&list(&[]), 1);
    assert!(viewer.image(&list(&[])).is_none());
}

#[test]
fn the_same_photo_is_converted_once() {
    let list = list(&[10, 20]);
    let mut viewer = PhotoViewer::default();
    let (first, id) = viewer.image(&list).unwrap();
    let (again, same) = viewer.image(&list).unwrap();
    assert!(Arc::ptr_eq(&first, &again));
    assert_eq!(id, same);
    viewer.turn(&list, 1);
    assert_ne!(viewer.image(&list).unwrap().1, id);
}

#[test]
fn long_names_keep_their_end() {
    assert_eq!(shortened("IMG_8469.JPG"), "IMG_8469.JPG");
    let short = shortened("a very long name for a photo of the moon 0042.jpg");
    assert!(short.ends_with("0042.jpg") && short.chars().count() <= MAX_NAME, "{short}");
}
