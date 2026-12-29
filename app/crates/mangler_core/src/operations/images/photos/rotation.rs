//! Finding how a photo is turned and shifted relative to a reference.
//!
//! The same idea as sliding, with an angle added: turn the photo, slide it,
//! compare, keep the best. Three things make that affordable and exact:
//!
//! - Angles and offsets are tried together only on a small copy.
//! - After that only the part of the scene that has detail is compared. For a
//!   small Moon in a black sky the rest of the photo says nothing about the
//!   angle, but would still dominate the size of the search.
//! - The best positions are refined on larger and larger copies, down to
//!   fractions of a pixel, by moving a step at a time and halving the step.

use rayon::prelude::*;

use super::brightened;
use super::matching::{Measure, Sums};
use crate::photos::Photo;

/// Longest edge of the copy on which all angles and offsets are tried.
const COARSE_SIZE: usize = 200;
/// Size of the detailed part at which all angles are tried once more.
const DETAIL_SIZE: f64 = 160.0;
const CANDIDATES: usize = 8;
/// Different offsets followed from the coarse search into the detailed one.
const STARTS: usize = 3;
/// Pixels compared per position at most; more would not change the result.
const MAX_COMPARED: f64 = 600_000.0;
/// How much better a turned photo has to match than a straight one, per degree.
/// On real photos, true angles gained at least 0.012 and made-up ones at most
/// 0.004.
const CLEARLY_BETTER: f64 = 0.005;
/// Precision of the result, in pixels of movement at the edge of the detail.
const FINEST_STEP: f64 = 1.0 / 16.0;

/// A grey picture with room for the fractions that turning produces.
pub struct Plane {
    width: usize,
    height: usize,
    data: Vec<f32>,
}

impl Plane {
    fn halved(&self) -> Plane {
        let (width, height) = ((self.width / 2).max(1), (self.height / 2).max(1));
        let mut data = vec![0.0f32; width * height];
        data.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
            let line = |y: usize| &self.data[y.min(self.height - 1) * self.width..][..self.width];
            let (top, bottom) = (line(2 * y), line(2 * y + 1));
            for (x, d) in row.iter_mut().enumerate() {
                let (l, r) = ((2 * x).min(self.width - 1), (2 * x + 1).min(self.width - 1));
                *d = (top[l] + top[r] + bottom[l] + bottom[r]) / 4.0;
            }
        });
        Plane { width, height, data }
    }

    /// Blurs with the weights 1-2-1 in both directions.
    ///
    /// Reading between pixels averages them and so hides noise. Without this
    /// blur a half-pixel position would score better than the true one simply
    /// for being smoother.
    fn softened(&self) -> Plane {
        let (w, h) = (self.width, self.height);
        let mut across = vec![0.0f32; w * h];
        across.par_chunks_mut(w).zip(self.data.par_chunks(w)).for_each(|(dst, src)| {
            for x in 0..w {
                dst[x] = 0.25 * (src[x.saturating_sub(1)] + 2.0 * src[x] + src[(x + 1).min(w - 1)]);
            }
        });
        let mut data = vec![0.0f32; w * h];
        data.par_chunks_mut(w).enumerate().for_each(|(y, dst)| {
            let line = |y: usize| &across[y * w..(y + 1) * w];
            let (above, here, below) = (line(y.saturating_sub(1)), line(y), line((y + 1).min(h - 1)));
            for x in 0..w {
                dst[x] = 0.25 * (above[x] + 2.0 * here[x] + below[x]);
            }
        });
        Plane { width: w, height: h, data }
    }

    #[inline]
    fn sample(&self, x: f64, y: f64) -> Option<f32> {
        if !(x >= 0.0 && y >= 0.0 && x <= (self.width - 1) as f64 && y <= (self.height - 1) as f64) {
            return None;
        }
        let (x0, y0) = (x as usize, y as usize);
        let (fx, fy) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
        let (x1, y1) = ((x0 + 1).min(self.width - 1), (y0 + 1).min(self.height - 1));
        let at = |x: usize, y: usize| self.data[y * self.width + x];
        let top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * fx;
        let bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * fx;
        Some(top + (bottom - top) * fy)
    }
}

/// Copies of a photo, each half the size of the one before, largest first, as if
/// it had been exposed `gain` times longer.
pub fn pyramid(photo: &Photo, gain: f64) -> Vec<Plane> {
    let mut sharp = Plane { width: photo.width() as usize, height: photo.height() as usize, data: brightened(photo, gain) };
    let mut levels = vec![];
    loop {
        levels.push(sharp.softened());
        if sharp.width.max(sharp.height) <= COARSE_SIZE {
            return levels;
        }
        sharp = sharp.halved();
    }
}

/// The part of the reference worth comparing, in full-size pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Detail {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Detail {
    pub fn centre(&self) -> (f64, f64) {
        (self.x + self.width / 2.0, self.y + self.height / 2.0)
    }

    /// Distance from the centre to a corner: turning by `a` radians moves the
    /// corners by `a` times this many pixels.
    fn radius(&self) -> f64 {
        self.width.hypot(self.height) / 2.0
    }
}

/// Finds the box that holds nearly all edges of the reference.
pub fn find_detail(reference: &[Plane]) -> Detail {
    let (full_w, full_h) = (reference[0].width as f64, reference[0].height as f64);
    let small = &reference[reference.len() - 1];
    let (w, h) = (small.width, small.height);
    let whole = Detail { x: 0.0, y: 0.0, width: full_w, height: full_h };
    if w < 8 || h < 8 {
        return whole;
    }
    let mut energy = vec![0.0f32; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let at = |x: usize, y: usize| small.data[y * w + x];
            energy[y * w + x] = (at(x + 1, y) - at(x - 1, y)).powi(2) + (at(x, y + 1) - at(x, y - 1)).powi(2);
        }
    }
    // Noise has edges everywhere; whatever is typical of the frame is not detail.
    let mut sorted = energy.clone();
    sorted.sort_by(f32::total_cmp);
    let noise = sorted[sorted.len() / 2] * 6.0;
    let mut columns = vec![0.0f64; w];
    let mut rows = vec![0.0f64; h];
    for (i, e) in energy.iter().enumerate() {
        let e = f64::from((e - noise).max(0.0));
        columns[i % w] += e;
        rows[i / w] += e;
    }
    let span = |sums: &[f64]| {
        let total: f64 = sums.iter().sum();
        let mut seen = 0.0;
        let (mut first, mut last) = (0, sums.len() - 1);
        for (i, s) in sums.iter().enumerate() {
            if seen <= total * 0.005 {
                first = i;
            }
            if seen < total * 0.995 {
                last = i;
            }
            seen += s;
        }
        let margin = ((last - first) as f64 * 0.1).max(2.0);
        let len = sums.len() as f64;
        ((first as f64 - margin).max(0.0) / len, (last as f64 + 1.0 + margin).min(len) / len)
    };
    if columns.iter().sum::<f64>() <= 0.0 {
        return whole;
    }
    let ((x0, x1), (y0, y1)) = (span(&columns), span(&rows));
    if x1 - x0 > 0.8 && y1 - y0 > 0.8 {
        return whole;
    }
    Detail { x: x0 * full_w, y: y0 * full_h, width: (x1 - x0) * full_w, height: (y1 - y0) * full_h }
}

/// A turn by `angle` radians around `centre`, followed by a shift. Maps a
/// position in the reference to the same spot in the photo, in full-size
/// pixels counted from the corner of the frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Motion {
    pub angle: f64,
    pub dx: f64,
    pub dy: f64,
    pub centre: (f64, f64),
}

impl Motion {
    pub fn none(centre: (f64, f64)) -> Motion {
        Motion { angle: 0.0, dx: 0.0, dy: 0.0, centre }
    }

    #[inline]
    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        let (sin, cos) = self.angle.sin_cos();
        let (rx, ry) = (x - self.centre.0, y - self.centre.1);
        (cos * rx - sin * ry + self.centre.0 + self.dx, sin * rx + cos * ry + self.centre.1 + self.dy)
    }

    /// The same movement described by a turn around another point.
    fn around(&self, centre: (f64, f64)) -> Motion {
        let (x, y) = self.apply(centre.0, centre.1);
        Motion { angle: self.angle, dx: x - centre.0, dy: y - centre.1, centre }
    }
}

/// Steps tried while refining: turn, across, down.
const MOVES: [[f64; 3]; 6] =
    [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
/// The part of [`MOVES`] that only slides.
const SLIDES: usize = 4;

struct Search<'a> {
    reference: &'a [Plane],
    photo: &'a [Plane],
    detail: Detail,
    measure: Measure,
}

impl Search<'_> {
    /// How well the photo matches at `motion`, comparing the copies at `level`.
    fn score(&self, motion: &Motion, level: usize) -> f64 {
        let (a, b) = (&self.reference[level], &self.photo[level]);
        let scale = f64::from(1u32 << level);
        let x0 = (self.detail.x / scale).floor().max(0.0) as usize;
        let y0 = (self.detail.y / scale).floor().max(0.0) as usize;
        let x1 = (((self.detail.x + self.detail.width) / scale).ceil() as usize).min(a.width);
        let y1 = (((self.detail.y + self.detail.height) / scale).ceil() as usize).min(a.height);
        let pixels = ((x1 - x0) * (y1 - y0)) as f64;
        let step = (pixels / MAX_COMPARED).sqrt().ceil().max(1.0) as usize;
        let (sin, cos) = motion.angle.sin_cos();
        let row = |y: usize| {
            // Pixel centres sit at +0.5 in frame coordinates.
            let (px, py) = motion.apply((x0 as f64 + 0.5) * scale, (y as f64 + 0.5) * scale);
            let (mut bx, mut by) = (px / scale - 0.5, py / scale - 0.5);
            let (sx, sy) = (cos * step as f64, sin * step as f64);
            let mut n = 0u32;
            let mut t = [0.0f32; 7];
            for x in (x0..x1).step_by(step) {
                if let Some(q) = b.sample(bx, by) {
                    let p = a.data[y * a.width + x];
                    n += 1;
                    t[0] += (p - q).abs();
                    t[1] += (p - q) * (p - q);
                    t[2] += p;
                    t[3] += q;
                    t[4] += p * p;
                    t[5] += q * q;
                    t[6] += p * q;
                }
                bx += sx;
                by += sy;
            }
            let [difference, squared, a, b, aa, bb, ab] = t.map(f64::from);
            Sums { n: n.into(), difference, squared, a, b, aa, bb, ab }
        };
        let rows: Vec<usize> = (y0..y1).step_by(step).collect();
        let sums = if pixels > 40_000.0 {
            rows.into_par_iter().map(row).collect::<Vec<_>>().into_iter().fold(Sums::default(), Sums::add)
        } else {
            rows.into_iter().map(row).fold(Sums::default(), Sums::add)
        };
        // A position that leaves little to compare must not win by luck.
        if sums.n * (step * step) as f64 * 2.0 < pixels { f64::INFINITY } else { sums.score(self.measure) }
    }

    /// Moves `start` one step at a time while that helps, then halves the
    /// step, from `coarsest` down to `finest` pixels.
    fn refine(&self, start: Motion, level: usize, limits: &Limits, (coarsest, finest): (f64, f64), moves: &[[f64; 3]]) -> (Motion, f64) {
        let turn = 1.0 / self.detail.radius();
        let mut best = (start, self.score(&start, level));
        let mut step = coarsest;
        while step >= finest {
            let from = best.0;
            for [t, x, y] in moves {
                let next = limits.clamp(Motion {
                    angle: from.angle + t * step * turn,
                    dx: from.dx + x * step,
                    dy: from.dy + y * step,
                    ..from
                });
                if next != best.0 {
                    let score = self.score(&next, level);
                    if score < best.1 {
                        best = (next, score);
                    }
                }
            }
            if best.0 == from {
                step /= 2.0;
            }
        }
        best
    }
}

/// How far a photo may turn and move.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Radians either way.
    pub angle: f64,
    /// Full-size pixels either way.
    pub dx: f64,
    pub dy: f64,
}

impl Limits {
    fn clamp(&self, m: Motion) -> Motion {
        Motion {
            angle: m.angle.clamp(-self.angle, self.angle),
            dx: m.dx.clamp(-self.dx, self.dx),
            dy: m.dy.clamp(-self.dy, self.dy),
            ..m
        }
    }

    /// Whether `m` was stopped by a limit rather than by finding a match.
    pub fn stopped(&self, m: &Motion) -> bool {
        let at = |v: f64, limit: f64| limit > 0.0 && v.abs() >= limit * 0.999;
        at(m.angle, self.angle) || at(m.dx, self.dx) || at(m.dy, self.dy)
    }
}

/// Evenly spaced values from `-limit` to `limit`, at most `step` apart.
fn spread(limit: f64, step: f64) -> Vec<f64> {
    let n = (limit / step).ceil() as i32;
    (-n..=n).map(|i| if n == 0 { 0.0 } else { limit * f64::from(i) / f64::from(n) }).collect()
}

/// Keeps the best few of `tried` that are not close neighbours.
fn best_apart(mut tried: Vec<(Motion, f64)>, count: usize, radius: f64, apart: f64) -> Vec<Motion> {
    tried.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.angle.abs().total_cmp(&b.0.angle.abs())));
    let mut kept: Vec<Motion> = vec![];
    for (m, _) in tried {
        let far = |k: &Motion| {
            ((k.angle - m.angle).abs() * radius).max((k.dx - m.dx).abs()).max((k.dy - m.dy).abs()) > apart
        };
        if kept.iter().all(far) {
            kept.push(m);
            if kept.len() == count {
                break;
            }
        }
    }
    kept
}

/// The outcome of [`best_motion`].
#[derive(Debug, Clone, Copy)]
pub struct Match {
    pub motion: Motion,
    /// Turning did not make a clear difference, so the photo was only shifted.
    pub angle_unclear: bool,
    /// How much the whole photos resemble each other there, up to 1, on small
    /// copies.
    pub alike: f64,
}

/// Finds the turn and shift that make `photo` match `reference` best.
///
/// Both pyramids must have the same number of levels.
pub fn best_motion(reference: &[Plane], photo: &[Plane], detail: Detail, limits: &Limits, measure: Measure) -> Match {
    let coarse = reference.len() - 1;
    let scale = f64::from(1u32 << coarse);
    let frame = Detail { x: 0.0, y: 0.0, width: reference[0].width as f64, height: reference[0].height as f64 };

    // Every angle and offset, on the whole of the smallest copy.
    let whole = Search { reference, photo, detail: frame, measure };
    let mut grid = vec![];
    for angle in spread(limits.angle, 2.0 * scale / frame.radius()) {
        for dy in spread(limits.dy, 1.5 * scale) {
            for dx in spread(limits.dx, 1.5 * scale) {
                grid.push(Motion { angle, dx, dy, centre: frame.centre() });
            }
        }
    }
    let tried = grid.into_par_iter().map(|m| (m, whole.score(&m, coarse))).collect();
    let starts = best_apart(tried, CANDIDATES, frame.radius(), 3.0 * scale);

    // Every angle again, on the detailed part at a size that shows it.
    let search = Search { reference, photo, detail, measure };
    let longest = detail.width.max(detail.height);
    let level = ((longest / DETAIL_SIZE).log2().floor().max(0.0) as usize).min(coarse);
    let pixel = f64::from(1u32 << level);
    // Most starts turn out to lead to the same offset.
    let settled = starts
        .par_iter()
        .map(|start| {
            let start = limits.clamp(start.around(detail.centre()));
            let (found, score) = search.refine(start, coarse, limits, (scale, scale / 2.0), &MOVES[..SLIDES]);
            (Motion { angle: 0.0, ..found }, score)
        })
        .collect();
    let starts = best_apart(settled, STARTS, 0.0, 1.5 * scale);
    let tried: Vec<(Motion, f64)> = starts
        .par_iter()
        .flat_map_iter(|start| {
            spread(limits.angle, 1.5 * pixel / detail.radius()).into_iter().map(move |angle| Motion { angle, ..*start })
        })
        .map(|start| {
            // Sliding follows for each angle, since a wrong angle hides the
            // right offset and the other way around.
            search.refine(start, level, limits, (scale.max(pixel), pixel), &MOVES[..SLIDES])
        })
        .collect();
    let mut candidates = best_apart(tried, CANDIDATES, detail.radius(), 2.0 * pixel);

    let mut best = (Motion::none(detail.centre()), f64::INFINITY);
    for level in (0..=level).rev() {
        let pixel = f64::from(1u32 << level);
        let finest = if level == 0 { FINEST_STEP } else { pixel / 4.0 };
        let mut refined: Vec<(Motion, f64)> =
            candidates.par_iter().map(|m| search.refine(*m, level, limits, (pixel, finest), &MOVES)).collect();
        refined.sort_by(|a, b| a.1.total_cmp(&b.1));
        best = refined[0];
        refined.truncate((candidates.len() / 2).max(1));
        candidates = refined.into_iter().map(|(m, _)| m).collect();
    }

    let alike = |motion: &Motion| 1.0 - Search { measure: Measure::Correlation, ..whole }.score(motion, coarse);

    // Something always scores best, even when the angle cannot be seen, as with
    // a burnt-out Moon that is nothing but a white disc.
    let (found, score) = best;
    let straight = Motion { angle: 0.0, ..found };
    let (straight, unturned) = search.refine(straight, 0, limits, (4.0, FINEST_STEP), &MOVES[..SLIDES]);
    // Pixels the turn moves the corners by. Within the precision of the search
    // it is no turn at all.
    let reach = found.angle.abs() * detail.radius();
    if reach > 2.0 * FINEST_STEP && unturned - score > CLEARLY_BETTER * found.angle.abs().to_degrees() * score {
        return Match { motion: found, angle_unclear: false, alike: alike(&found) };
    }
    // An offset this close to whole pixels is one: the photo then keeps its
    // exact pixels and nothing has to be interpolated.
    let whole = |v: f64| if (v - v.round()).abs() <= FINEST_STEP { v.round() } else { v };
    let straight = Motion { dx: whole(straight.dx), dy: whole(straight.dy), ..straight };
    Match { motion: straight, angle_unclear: reach > 1.0, alike: alike(&straight) }
}

#[cfg(test)]
#[path = "rotation_tests.rs"]
mod tests;
