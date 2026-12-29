use super::*;

/// 4 x 3 grey photo whose samples count up from 0.
fn counting() -> Photo {
    Photo::from_samples("a", 4, 3, 1, Samples::U8((0..12).collect())).unwrap()
}

fn row(photo: &Photo, y: u32) -> Vec<u8> {
    match photo.row(y) {
        Row::U8(v) => v.to_vec(),
        Row::U16(_) | Row::Fitted(..) => panic!("expected 8 bits"),
    }
}

#[test]
fn samples_must_fill_the_picture() {
    assert!(Photo::from_samples("a", 4, 3, 1, Samples::U8(vec![0; 11])).is_none());
    assert!(Photo::from_samples("a", 4, 3, 5, Samples::U8(vec![0; 60])).is_none());
}

#[test]
fn a_photo_takes_one_or_two_bytes_per_sample() {
    assert_eq!(counting().bytes(), 12);
    assert_eq!(Photo::from_image("a", &counting().to_image(), Depth::Sixteen).bytes(), 24);
}

#[test]
fn cropping_shares_the_pixels_and_adds_up() {
    let photo = counting();
    let once = photo.cropped(Area { x: 1, y: 1, width: 3, height: 2 });
    assert_eq!(row(&once, 0), [5, 6, 7]);
    let twice = once.cropped(Area { x: 1, y: 1, width: 1, height: 1 });
    assert_eq!((twice.dimensions(), row(&twice, 0)), ((1, 1), vec![10]));
    assert!(Arc::ptr_eq(&photo.pixels, &twice.pixels));
}

#[test]
fn a_crop_that_sticks_out_is_cut_to_fit() {
    let photo = counting().cropped(Area { x: 3, y: 2, width: 50, height: 50 });
    assert_eq!((photo.dimensions(), row(&photo, 0)), ((1, 1), vec![11]));
}

#[test]
fn floats_and_whole_numbers_convert_without_loss() {
    let all = Photo::from_samples("a", 256, 1, 1, Samples::U8((0..=255).collect())).unwrap();
    let back = Photo::from_image("a", &all.to_image(), Depth::Eight);
    assert_eq!(row(&all, 0), row(&back, 0));
    assert_eq!(Depth::needed_by(&all.to_image()), Depth::Eight);
    let between = FloatImage::from_pixel(1, 1, 1, &[0.5]);
    assert_eq!(Depth::needed_by(&between), Depth::Sixteen);
}

#[test]
fn decoded_files_keep_their_depth() {
    let eight = DynamicImage::ImageRgb8(image::RgbImage::new(2, 2));
    let sixteen = DynamicImage::ImageLuma16(image::ImageBuffer::new(2, 2));
    assert_eq!(Photo::from_dynamic("a", eight).depth(), Depth::Eight);
    assert_eq!(Photo::from_dynamic("a", sixteen).depth(), Depth::Sixteen);
}

#[test]
fn luma_of_grey_and_colour() {
    let grey = Photo::from_samples("a", 1, 1, 2, Samples::U8(vec![51, 0])).unwrap();
    assert!((grey.luma()[0] - 0.2).abs() < 1e-6);
    let green = Photo::from_samples("a", 1, 1, 3, Samples::U8(vec![0, 255, 0])).unwrap();
    assert!((green.luma()[0] - 0.7152).abs() < 1e-5);
}

#[test]
fn a_preview_fits_and_never_enlarges() {
    let wide = Photo::from_samples("a", 100, 50, 1, Samples::U8(vec![128; 5000])).unwrap();
    let small = wide.preview(20, 20);
    assert_eq!(small.dimensions(), (20, 10));
    assert_eq!(small.get_pixel(5, 5).0, [128, 128, 128, 255]);
    assert_eq!(wide.preview(500, 500).dimensions(), (100, 50));
}

#[test]
fn contact_sheets_of_any_number_of_photos() {
    for count in [0, 1, 2, 5, 9, 30] {
        let sheet = PhotoList::new(vec![counting(); count]).contact_sheet(140, 140);
        assert_eq!(sheet.dimensions(), (140, 140));
        assert_eq!(sheet.pixels().any(|p| p.0[3] > 0), count > 0);
    }
}

#[test]
fn summaries_read_well() {
    assert_eq!(PhotoList::new(vec![]).summary(), "no photos");
    assert_eq!(PhotoList::new(vec![counting()]).summary(), "1 photo, 4 x 3, 8 bit, 0 MB");
    let deep = Photo::from_image("b", &FloatImage::new(2, 2, 1), Depth::Sixteen);
    let mixed = PhotoList::new(vec![counting(), deep]).summary();
    assert_eq!(mixed, "2 photos, different sizes, 8 and 16 bit, 0 MB");
}

#[test]
fn every_list_has_its_own_id() {
    assert_ne!(PhotoList::new(vec![counting()]).id(), PhotoList::new(vec![counting()]).id());
}

#[test]
fn limited_work_keeps_its_order_and_its_limit() {
    let (running, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let result = map_limited(30, 3, |i| {
        most.fetch_max(running.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
        std::thread::sleep(std::time::Duration::from_millis(1));
        running.fetch_sub(1, Ordering::SeqCst);
        Ok::<_, ()>(i * 2)
    });
    assert_eq!(result.unwrap(), (0..30).map(|i| i * 2).collect::<Vec<_>>());
    assert!(most.load(Ordering::SeqCst) <= 3);
}

#[test]
fn limited_work_stops_at_the_first_error() {
    let started = AtomicUsize::new(0);
    let result = map_limited(1000, 2, |i| {
        started.fetch_add(1, Ordering::SeqCst);
        if i == 3 { Err("stop") } else { Ok(i) }
    });
    assert_eq!(result.unwrap_err(), "stop");
    assert!(started.load(Ordering::SeqCst) < 1000);
}

/// Edited photos can hold values beyond black and white, which must not be cut
/// off, however far they go.
#[test]
fn a_fitted_photo_holds_its_whole_range() {
    let values = [-1.0, -0.25, 0.0, 0.5, 1.0, 1.7, 2.0, 9.0];
    let mut image = FloatImage::from_raw(8, 1, 1, values.to_vec()).unwrap();
    let photo = Photo::from_image("a", &image, Depth::Fitted);
    assert_eq!((photo.depth().bits(), photo.bytes()), (16, 16));
    for back in [photo.to_image().as_raw().to_vec(), (0..8).map(|i| photo.row(0).unit(i)).collect()] {
        assert!(back.iter().zip(values).all(|(a, b)| (a - b).abs() < 1e-4), "{back:?}");
    }
    // One broken value must not ruin the rest.
    image.as_raw_mut()[7] = f32::INFINITY;
    let back = Photo::from_image("a", &image, Depth::Fitted).to_image();
    assert!((back.as_raw()[3] - 0.5).abs() < 1e-4 && (back.as_raw()[7] - 2.0).abs() < 1e-4);
}
