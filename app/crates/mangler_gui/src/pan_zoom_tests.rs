//! The wheel must reach a canvas only where nothing lies on top of it.

use std::sync::Arc;

use eframe::egui::{self, vec2, Event, Rect, UiBuilder};
use epaint::Pos2;
use mangler_core::float_image::FloatImage;

use crate::file_dialog::{AppFileDialog, FileDialogRequest};
use crate::graph::graph_editor::{GraphCamera, GraphEditor};
use crate::themes::theme::{set_theme, Theme};
use crate::view_window::image_viewer::ImageViewer;

const SCREEN: Rect = Rect { min: Pos2::ZERO, max: Pos2::new(1200.0, 800.0) };

/// Shows a graph on the left half and an image on the right, with `above` drawn
/// last as the app does. Then scrolls at `at` and returns whether the graph
/// and the image zoomed.
fn zoomed(at: Pos2, mut above: impl FnMut(&mut egui::Ui, &Theme)) -> (bool, bool) {
    let ctx = egui::Context::default();
    let theme = Theme::Dark;
    crate::app::setup_fonts(&ctx);
    set_theme(&ctx, theme.clone());
    let (left, right) = SCREEN.split_left_right_at_fraction(0.5);
    let (mut graph, mut camera, mut viewer) = (GraphEditor::new(), GraphCamera::new(), ImageViewer::new());
    let image = Arc::new(FloatImage::new(300, 200, 3));
    let mut before = None;
    for frame in 0..30 {
        if frame == 10 {
            before = Some((camera.zoom, viewer.displayed_image_rect(right, 300.0, 200.0).width()));
        }
        let mut input = egui::RawInput { screen_rect: Some(SCREEN), time: Some(f64::from(frame) / 60.0), ..Default::default() };
        if frame == 0 {
            input.events.push(Event::PointerMoved(at));
        }
        if frame >= 10 {
            input.events.push(Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: vec2(0.0, 40.0),
                phase: egui::TouchPhase::Move,
                modifiers: egui::Modifiers::NONE,
            });
        }
        let output = ctx.run_ui(input, |ui| {
            ui.scope_builder(UiBuilder::new().max_rect(left), |ui| {
                graph.show(ui, &mut camera, &None, &None, &theme, false);
            });
            ui.scope_builder(UiBuilder::new().max_rect(right), |ui| {
                viewer.show(ui, "node".to_owned(), 0, "id".to_owned(), &image, true, 0, &theme);
            });
            above(ui, &theme);
        });
        // Nothing is painted here, and egui insists on being told so.
        output.drop_without_applying_deltas();
    }
    let (graph_before, image_before) = before.unwrap();
    let image_after = viewer.displayed_image_rect(right, 300.0, 200.0).width();
    (camera.zoom != graph_before, image_after != image_before)
}

const OVER_GRAPH: Pos2 = Pos2::new(450.0, 400.0);
const OVER_IMAGE: Pos2 = Pos2::new(750.0, 400.0);

#[test]
fn the_wheel_zooms_the_canvas_under_the_cursor() {
    assert_eq!(zoomed(OVER_GRAPH, |_, _| ()), (true, false));
    assert_eq!(zoomed(OVER_IMAGE, |_, _| ()), (false, true));
}

/// Scrolling through the list of files used to zoom the graph behind it.
#[test]
fn scrolling_in_the_file_dialog_leaves_the_canvases_alone() {
    for at in [OVER_GRAPH, OVER_IMAGE] {
        let mut dialog = AppFileDialog::new();
        dialog.open(FileDialogRequest::OpenGraph, Some("test".to_owned()));
        let result = zoomed(at, |ui, theme| {
            dialog.update(ui.ctx(), theme);
        });
        assert!(dialog.is_open());
        assert_eq!(result, (false, false), "at {at:?}");
    }
}

/// The rule holds for any window, and only where the window is.
#[test]
fn a_small_window_blocks_the_wheel_only_where_it_is() {
    let window = |ui: &mut egui::Ui, _: &Theme| {
        egui::Window::new("w").fixed_pos((400.0, 350.0)).fixed_size((120.0, 100.0)).show(ui.ctx(), |ui| ui.label("above"));
    };
    assert_eq!(zoomed(OVER_GRAPH, window), (false, false));
    assert_eq!(zoomed(Pos2::new(100.0, 700.0), window), (true, false));
}
