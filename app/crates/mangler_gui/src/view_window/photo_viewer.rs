//! Shows one photo of a list in the 2D preview, and flips through the list.

use std::sync::Arc;

use eframe::egui::{self, Rect, RichText, Vec2};
use mangler_core::float_image::FloatImage;
use mangler_core::photos::PhotoList;
use mangler_core::value::Value;

use crate::icons;
use crate::overlay::strip;
use crate::themes::theme::Theme;

/// Room for the two buttons, the gaps and the strip's own padding.
const BUTTONS: f32 = 116.0;
/// Longest file name shown in the strip, in characters.
const MAX_NAME: usize = 32;

/// Which photo a preview panel shows.
///
/// The position belongs to the panel and not to the node, so looking at the
/// same photo before and after a node keeps the place in the list.
#[derive(Default)]
pub struct PhotoViewer {
    index: usize,
    /// The photo last shown, ready for the image viewer. The list holds whole
    /// numbers, and converting a large photo each frame would stutter.
    shown: Option<(Arc<FloatImage>, String)>,
}

impl PhotoViewer {
    /// The photo at the current position with an id that is unique to it.
    /// `None` for an empty list.
    pub fn image(&mut self, list: &PhotoList) -> Option<(Arc<FloatImage>, String)> {
        // Not stored: a list that is short for a moment must not lose the place.
        let index = self.index_in(list);
        let photo = list.photos().get(index)?;
        let id = format!("{}:{index}", list.id());
        if self.shown.as_ref().is_none_or(|(_, shown)| *shown != id) {
            self.shown = Some((Arc::new(photo.to_image()), id));
        }
        self.shown.clone()
    }

    fn index_in(&self, list: &PhotoList) -> usize {
        self.index.min(list.len().saturating_sub(1))
    }

    /// Moves by `step` photos, around the ends.
    fn turn(&mut self, list: &PhotoList, step: isize) {
        if !list.is_empty() {
            self.index = (self.index_in(list) as isize + step).rem_euclid(list.len() as isize) as usize;
        }
    }

    /// Draws the buttons at the bottom of the panel. The arrow keys do the same
    /// while the pointer is over it.
    ///
    /// Call this after everything else in the panel, or an overlay that covers
    /// it would take the clicks.
    pub fn show_strip(&mut self, ui: &mut egui::Ui, view_rect: Rect, list: &PhotoList, theme: &Theme) {
        let index = self.index_in(list);
        let Some(photo) = list.photos().get(index) else {
            return;
        };
        let (width, height) = photo.dimensions();
        let text = format!(
            "{} / {}   {}   {width}×{height} · {} bit",
            index + 1,
            list.len(),
            shortened(&photo.name),
            photo.depth().bits(),
        );
        let text = RichText::new(text).color(theme.get().text_faint);
        let text_width = egui::WidgetText::from(text.clone())
            .into_galley(ui, Some(egui::TextWrapMode::Extend), f32::INFINITY, egui::TextStyle::Body)
            .size()
            .x;
        let size = Vec2::new((text_width + BUTTONS).min(view_rect.width() - 16.0), 28.0);
        let rect = Rect::from_center_size(view_rect.center_bottom() - Vec2::new(0.0, 8.0 + size.y / 2.0), size);
        let mut step = 0;
        strip::at(ui, rect, theme, |ui| {
            step -= isize::from(ui.small_button(icons::ARROW_LEFT).on_hover_text("previous photo").clicked());
            step += isize::from(ui.small_button(icons::ARROW_RIGHT).on_hover_text("next photo").clicked());
            ui.add(egui::Label::new(text).truncate());
        });
        let typing = ui.ctx().memory(|m| m.focused().is_some());
        if !typing && ui.rect_contains_pointer(view_rect) {
            ui.input(|i| {
                step -= isize::from(i.key_pressed(egui::Key::ArrowLeft));
                step += isize::from(i.key_pressed(egui::Key::ArrowRight));
            });
        }
        if step != 0 {
            self.turn(list, step);
            ui.ctx().request_repaint();
        }
    }
}

/// The image to draw for a value: the image itself, or the chosen photo of a
/// list. `None` for anything that is not a picture.
pub fn picture(value: &Value, photos: &mut PhotoViewer) -> Option<(Arc<FloatImage>, String)> {
    match value {
        Value::Image { data, change_id } => Some((data.clone(), change_id.clone())),
        Value::Photos(list) => photos.image(list),
        _ => None,
    }
}

/// Cuts a long name in the middle, so that the numbers at its end stay visible.
fn shortened(name: &str) -> String {
    let letters: Vec<char> = name.chars().collect();
    if letters.len() <= MAX_NAME {
        return name.to_string();
    }
    let half = (MAX_NAME - 1) / 2;
    let (start, end) = (&letters[..half], &letters[letters.len() - half..]);
    format!("{}…{}", start.iter().collect::<String>(), end.iter().collect::<String>())
}

#[cfg(test)]
#[path = "photo_viewer_tests.rs"]
mod tests;
