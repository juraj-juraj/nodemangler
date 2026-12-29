//! Sliding one photo over another and measuring how well they match.
//!
//! This is template matching with the whole photo as the template: at every
//! offset the overlapping pixels are compared, and the offset with the best
//! score wins. Trying each offset at full size would take minutes, so the full
//! range is searched on a small copy and the best few positions are then
//! followed through larger and larger copies.

use rayon::prelude::*;

use super::brightened;
use crate::color::color_spaces::rgb_linear::{linear_to_nonlinear_srgb, nonlinear_to_linear_rgb};
use crate::photos::Photo;

/// Longest edge of the copy on which every offset is tried.
const COARSE_SIZE: usize = 400;
/// Positions kept after the coarse search. A repeating pattern can make a
/// wrong one look best while the photo is still small.
const CANDIDATES: usize = 4;

/// What "match" means. Scores are always lower for a better match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Measure {
    /// SAD: mean absolute difference of the overlapping pixels.
    Difference,
    /// SSD: mean squared difference. Large errors count for more.
    SquaredDifference,
    /// NCC: normalised cross-correlation, turned around so 0 is a perfect match.
    /// Ignores overall brightness and contrast.
    Correlation,
}

pub const MEASURES: [&str; 3] = ["SAD (mean difference)", "SSD (squared difference)", "NCC (correlation)"];

impl Measure {
    pub fn from_label(label: &str) -> Measure {
        match MEASURES.iter().position(|m| *m == label) {
            Some(1) => Measure::SquaredDifference,
            Some(2) => Measure::Correlation,
            _ => Measure::Difference,
        }
    }
}

/// Sums over the compared pixels, from which any measure can be computed.
#[derive(Clone, Copy, Default)]
pub struct Sums {
    pub n: f64,
    pub difference: f64,
    pub squared: f64,
    pub a: f64,
    pub b: f64,
    pub aa: f64,
    pub bb: f64,
    pub ab: f64,
}

impl Sums {
    pub fn add(self, o: Sums) -> Sums {
        Sums {
            n: self.n + o.n,
            difference: self.difference + o.difference,
            squared: self.squared + o.squared,
            a: self.a + o.a,
            b: self.b + o.b,
            aa: self.aa + o.aa,
            bb: self.bb + o.bb,
            ab: self.ab + o.ab,
        }
    }

    pub fn score(&self, measure: Measure) -> f64 {
        if self.n == 0.0 {
            return f64::INFINITY;
        }
        match measure {
            Measure::Difference => self.difference / self.n,
            Measure::SquaredDifference => self.squared / self.n,
            Measure::Correlation => {
                let (ma, mb) = (self.a / self.n, self.b / self.n);
                let (va, vb) = (self.aa / self.n - ma * ma, self.bb / self.n - mb * mb);
                // A flat photo correlates with nothing.
                if va <= 1e-9 || vb <= 1e-9 { 1.0 } else { 1.0 - (self.ab / self.n - ma * mb) / (va * vb).sqrt() }
            }
        }
    }
}

/// An 8-bit grey picture.
#[derive(Clone)]
pub struct Plane {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl Plane {
    /// The photo as if exposed `gain` times longer.
    pub fn of(photo: &Photo, gain: f64) -> Plane {
        Plane {
            width: photo.width() as usize,
            height: photo.height() as usize,
            data: brightened(photo, gain).into_par_iter().map(|v| (v * 255.0).round() as u8).collect(),
        }
    }

    /// The same picture as if exposed `gain` times longer, for `gain` above 1.
    pub fn brightened(&self, gain: f64) -> Plane {
        let table: Vec<u8> = (0..=255u8)
            .map(|v| {
                let light = nonlinear_to_linear_rgb(f32::from(v) / 255.0) * gain.max(1.0) as f32;
                (linear_to_nonlinear_srgb(light.min(1.0)) * 255.0).round() as u8
            })
            .collect();
        Plane { data: self.data.iter().map(|v| table[usize::from(*v)]).collect(), ..*self }
    }

    /// Half the size, each pixel the average of four.
    fn halved(&self) -> Plane {
        let (width, height) = ((self.width / 2).max(1), (self.height / 2).max(1));
        let mut data = vec![0u8; width * height];
        data.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
            let top = &self.data[(2 * y).min(self.height - 1) * self.width..][..self.width];
            let bottom = &self.data[(2 * y + 1).min(self.height - 1) * self.width..][..self.width];
            for (x, d) in row.iter_mut().enumerate() {
                let (l, r) = ((2 * x).min(self.width - 1), (2 * x + 1).min(self.width - 1));
                let sum = u16::from(top[l]) + u16::from(top[r]) + u16::from(bottom[l]) + u16::from(bottom[r]);
                *d = ((sum + 2) / 4) as u8;
            }
        });
        Plane { width, height, data }
    }

    /// This picture followed by ever smaller copies, down to `smallest` pixels
    /// on the longer edge.
    pub fn pyramid(self, smallest: usize) -> Vec<Plane> {
        let mut levels = vec![self];
        while let Some(last) = levels.last().filter(|p| p.width.max(p.height) > smallest) {
            let next = last.halved();
            levels.push(next);
        }
        levels
    }
}

/// Compares `a` at (x, y) with `b` at (x + dx, y + dy) wherever both exist.
pub fn score(a: &Plane, b: &Plane, dx: i32, dy: i32, measure: Measure) -> f64 {
    let range = |shift: i32, len_a: usize, len_b: usize| {
        let start = (-shift).max(0) as usize;
        let end = (len_b as i32 - shift).clamp(0, len_a as i32) as usize;
        (start, end)
    };
    let (x0, x1) = range(dx, a.width, b.width);
    let (y0, y1) = range(dy, a.height, b.height);
    if x0 >= x1 || y0 >= y1 {
        return f64::INFINITY;
    }
    let sum_row = |y: usize| {
        let p = &a.data[y * a.width + x0..y * a.width + x1];
        let start = (y as i32 + dy) as usize * b.width + (x0 as i32 + dx) as usize;
        let q = &b.data[start..start + p.len()];
        let mut sums = Sums { n: p.len() as f64, ..Sums::default() };
        let pairs = p.iter().zip(q);
        match measure {
            Measure::Difference => {
                sums.difference = pairs.map(|(p, q)| u32::from(p.abs_diff(*q))).sum::<u32>().into();
            }
            Measure::SquaredDifference => {
                sums.squared = pairs.map(|(p, q)| u32::from(p.abs_diff(*q)).pow(2)).map(u64::from).sum::<u64>() as f64;
            }
            Measure::Correlation => {
                // u32 is enough for a row of 66 000 pixels.
                let mut t = [0u32; 5];
                for (p, q) in pairs {
                    let (p, q) = (u32::from(*p), u32::from(*q));
                    t[0] += p;
                    t[1] += q;
                    t[2] += p * p;
                    t[3] += q * q;
                    t[4] += p * q;
                }
                [sums.a, sums.b, sums.aa, sums.bb, sums.ab] = t.map(f64::from);
            }
        }
        sums
    };
    // Splitting a small picture between threads costs more than it saves.
    let sums = if (x1 - x0) * (y1 - y0) > 200_000 {
        // Summed in row order, so the result does not depend on scheduling.
        (y0..y1).into_par_iter().map(sum_row).collect::<Vec<_>>().into_iter().fold(Sums::default(), Sums::add)
    } else {
        (y0..y1).map(sum_row).fold(Sums::default(), Sums::add)
    };
    sums.score(measure)
}

/// Where the photo's content lies relative to the reference: a reference pixel
/// (x, y) is found at (x + dx, y + dy).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Slide {
    pub dx: i32,
    pub dy: i32,
    pub score: f64,
}

impl Slide {
    /// Better score first; of equal ones, the smaller movement.
    fn order(&self, other: &Slide) -> std::cmp::Ordering {
        let length = |s: &Slide| i64::from(s.dx).pow(2) + i64::from(s.dy).pow(2);
        self.score.total_cmp(&other.score).then(length(self).cmp(&length(other)))
    }
}

/// Finds the best offset within `max` pixels in each direction.
///
/// Both pyramids must have the same number of levels, largest first.
pub fn best_slide(reference: &[Plane], photo: &[Plane], max: (i32, i32), measure: Measure) -> Slide {
    let coarse = reference.len() - 1;
    let limit = |level: usize| {
        let scale = |m: i32| (f64::from(m) / f64::from(1u32 << level)).ceil() as i32;
        (scale(max.0), scale(max.1))
    };
    let (mx, my) = limit(coarse);
    let mut tried: Vec<Slide> = (-my..=my)
        .into_par_iter()
        .flat_map_iter(|dy| (-mx..=mx).map(move |dx| (dx, dy)))
        .map(|(dx, dy)| Slide { dx, dy, score: score(&reference[coarse], &photo[coarse], dx, dy, measure) })
        .collect();
    tried.sort_by(Slide::order);
    let mut candidates: Vec<Slide> = vec![];
    for slide in tried {
        // Neighbours of a candidate lead to the same place.
        if candidates.iter().all(|c| (c.dx - slide.dx).abs().max((c.dy - slide.dy).abs()) > 2) {
            candidates.push(slide);
            if candidates.len() == CANDIDATES {
                break;
            }
        }
    }
    for level in (0..coarse).rev() {
        let (mx, my) = limit(level);
        for c in &mut candidates {
            let at = |dx: i32, dy: i32| {
                let (dx, dy) = (dx.clamp(-mx, mx), dy.clamp(-my, my));
                Slide { dx, dy, score: score(&reference[level], &photo[level], dx, dy, measure) }
            };
            *c = at(c.dx * 2, c.dy * 2);
            // Walk downhill until no neighbour is better.
            loop {
                let here = *c;
                for (ox, oy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                    let next = at(here.dx + ox, here.dy + oy);
                    if next.order(c).is_lt() {
                        *c = next;
                    }
                }
                if (c.dx, c.dy) == (here.dx, here.dy) {
                    break;
                }
            }
        }
        candidates.sort_by(Slide::order);
        // Larger copies are slower and leave less doubt.
        candidates.truncate((candidates.len() / 2).max(1));
    }
    candidates.first().copied().unwrap_or(Slide { dx: 0, dy: 0, score: f64::INFINITY })
}

/// [`Plane::pyramid`] down to the size [`best_slide`] starts at.
pub fn slide_pyramid(photo: &Photo, gain: f64) -> Vec<Plane> {
    Plane::of(photo, gain).pyramid(COARSE_SIZE)
}

#[cfg(test)]
#[path = "matching_tests.rs"]
mod tests;
