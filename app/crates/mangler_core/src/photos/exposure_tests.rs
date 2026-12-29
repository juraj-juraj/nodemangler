use super::*;

fn shot(time: f64, iso: f64) -> Option<Exposure> {
    Some(Exposure { time, iso: Some(iso), f_number: None })
}

#[test]
fn shutter_and_iso_both_brighten_the_photo() {
    let e = relative_exposures(&[shot(1.0 / 4000.0, 200.0), shot(1.0 / 2000.0, 400.0)], 0).unwrap();
    assert!((e[1] - 4.0).abs() < 1e-9);
}

#[test]
fn aperture_counts_squared() {
    let at = |f| Some(Exposure { time: 0.01, iso: Some(100.0), f_number: Some(f) });
    let e = relative_exposures(&[at(8.0), at(4.0)], 0).unwrap();
    assert!((e[1] - 4.0).abs() < 1e-9);
}

#[test]
fn one_photo_without_a_shutter_time_makes_the_set_unknown() {
    assert_eq!(relative_exposures(&[shot(0.01, 100.0), None], 0), None);
}

/// Adapted lenses report f/0; it must not divide the exposure by zero.
#[test]
fn zero_means_not_recorded() {
    let e = build(Some(0.01), Some(100.0), Some(0.0)).unwrap();
    assert_eq!(e.f_number, None);
    assert_eq!(build(Some(0.0), None, None), None);
}

#[test]
fn a_file_without_metadata_has_no_exposure() {
    let path = std::env::temp_dir().join("nodemangler_test_photos_no_exif.png");
    image::GrayImage::from_pixel(2, 2, image::Luma([9])).save(&path).unwrap();
    assert_eq!(read_exposure(&path), None);
    std::fs::remove_file(path).ok();
}
