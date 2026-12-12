//! Y-axis scale maths for the SVG line chart (pure Rust, natively testable).
//!
//! A [`YScale`] maps a data value to a fraction of plot height (0 = bottom,
//! 1 = top) and produces its own axis ticks. Three user-facing modes exist
//! ([`YScaleMode`]): one shared linear axis, one shared log axis (symlog when
//! the data reaches zero or below), or an independent linear axis per series so
//! series of wildly different magnitude can all be read at once.

use crate::axis_tick_labels::{fmt_decade_tick, fmt_nice_tick, nice_domain};
use crate::svg::fmt_value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YScaleMode {
    Linear,
    Log,
    Independent,
}

impl YScaleMode {
    pub const ALL: [YScaleMode; 3] = [YScaleMode::Linear, YScaleMode::Log, YScaleMode::Independent];

    pub fn label(self) -> &'static str {
        match self {
            YScaleMode::Linear => "Linear",
            YScaleMode::Log => "Log",
            YScaleMode::Independent => "Independent",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum YTransform {
    Linear,
    Log10,
    /// `sign(v) * log10(1 + |v| / linear_threshold)`: log-like far from zero,
    /// linear near it, so zero and negative values stay drawable.
    SymLog {
        linear_threshold: f64,
    },
}

impl YTransform {
    fn forward(self, v: f64) -> f64 {
        match self {
            YTransform::Linear => v,
            // Only reachable for out-of-domain marker values; pinned to the
            // bottom rather than -inf so the SVG stays valid.
            YTransform::Log10 => v.max(f64::MIN_POSITIVE).log10(),
            YTransform::SymLog { linear_threshold } => {
                v.signum() * (1.0 + v.abs() / linear_threshold).log10()
            }
        }
    }

    fn inverse(self, t: f64) -> f64 {
        match self {
            YTransform::Linear => t,
            YTransform::Log10 => 10f64.powf(t),
            YTransform::SymLog { linear_threshold } => {
                t.signum() * linear_threshold * (10f64.powf(t.abs()) - 1.0)
            }
        }
    }
}

/// A transform plus its domain, expressed in transformed space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YScale {
    pub transform: YTransform,
    t_lo: f64,
    t_hi: f64,
    /// Set by [`YScale::linear_nice`]: ticks fall on multiples of this step.
    nice_step: Option<f64>,
}

/// Above this many decade labels, keep only every 2nd/3rd/… decade.
const MAX_DECADE_TICKS: usize = 6;

impl YScale {
    pub fn linear(lo: f64, hi: f64) -> Self {
        YScale {
            transform: YTransform::Linear,
            t_lo: lo,
            t_hi: hi,
            nice_step: None,
        }
    }

    /// Linear axis widened to round bounds (e.g. 0–1.2B in 0.2B steps) so
    /// the labels are clean numbers. `edge_pad_fraction` of the data range is
    /// added on each side first, so a peak that is already round still clears
    /// the top gridline; the pad never crosses zero, so non-negative data keeps
    /// a 0 floor instead of a negative tick.
    pub fn linear_nice(lo: f64, hi: f64, edge_pad_fraction: f64) -> Self {
        let span = hi - lo;
        if !span.is_finite() || span <= 0.0 {
            return Self::linear(lo, hi);
        }
        let pad = span * edge_pad_fraction.max(0.0);
        let padded_lo = if lo >= 0.0 {
            (lo - pad).max(0.0)
        } else {
            lo - pad
        };
        let padded_hi = if hi <= 0.0 {
            (hi + pad).min(0.0)
        } else {
            hi + pad
        };
        let (nice_lo, nice_hi, step) = nice_domain(padded_lo, padded_hi);
        YScale {
            transform: YTransform::Linear,
            t_lo: nice_lo,
            t_hi: nice_hi,
            nice_step: Some(step),
        }
    }

    /// Log10 when everything is positive, symlog otherwise. The symlog
    /// threshold is the decade of the smallest nonzero magnitude in view,
    /// floored at `max_abs * 1e-8` so one tiny value cannot eat the axis.
    pub fn log(lo: f64, hi: f64, smallest_nonzero_abs: f64) -> Self {
        let transform = if lo > 0.0 {
            YTransform::Log10
        } else {
            let max_abs = lo.abs().max(hi.abs());
            let decade = if smallest_nonzero_abs.is_finite() && smallest_nonzero_abs > 0.0 {
                10f64.powf(smallest_nonzero_abs.log10().floor())
            } else {
                1.0
            };
            let floor = max_abs * 1e-8;
            let linear_threshold = if floor > 0.0 {
                decade.max(floor)
            } else {
                decade
            };
            YTransform::SymLog { linear_threshold }
        };
        YScale {
            transform,
            t_lo: transform.forward(lo),
            t_hi: transform.forward(hi),
            nice_step: None,
        }
    }

    fn is_degenerate(&self) -> bool {
        let span = self.t_hi - self.t_lo;
        !span.is_finite() || span.abs() < f64::EPSILON * self.t_hi.abs().max(1.0)
    }

    /// 0 = bottom of plot, 1 = top. A degenerate domain draws at mid-height.
    pub fn fraction_of_height(&self, v: f64) -> f64 {
        if self.is_degenerate() {
            return 0.5;
        }
        (self.transform.forward(v) - self.t_lo) / (self.t_hi - self.t_lo)
    }

    /// Axis ticks as (fraction of height, label), top first.
    pub fn ticks(&self) -> Vec<(f64, String)> {
        if self.is_degenerate() {
            return vec![(0.5, fmt_value(self.transform.inverse(self.t_lo)))];
        }
        match self.transform {
            YTransform::Linear => match self.nice_step {
                Some(step) => self.nice_ticks(step),
                None => self.even_ticks(),
            },
            YTransform::Log10 | YTransform::SymLog { .. } => {
                let decades = self.decade_values();
                let nonzero = decades.iter().filter(|&&v| v != 0.0).count();
                if nonzero < 2 {
                    return self.even_ticks();
                }
                let mut out: Vec<(f64, String)> = decades
                    .into_iter()
                    .map(|v| (self.fraction_of_height(v), fmt_decade_tick(v)))
                    .collect();
                out.sort_by(|a, b| b.0.total_cmp(&a.0));
                out
            }
        }
    }

    /// One tick per `step` from the (round) bottom to the (round) top.
    fn nice_ticks(&self, step: f64) -> Vec<(f64, String)> {
        let intervals = ((self.t_hi - self.t_lo) / step).round().max(1.0) as usize;
        let max_abs = self.t_lo.abs().max(self.t_hi.abs());
        (0..=intervals)
            .rev()
            .map(|i| {
                let v = self.t_lo + step * i as f64;
                (i as f64 / intervals as f64, fmt_nice_tick(v, step, max_abs))
            })
            .collect()
    }

    /// 5 ticks evenly spaced in transformed space, labelled with real values.
    fn even_ticks(&self) -> Vec<(f64, String)> {
        (0..=4)
            .map(|k| {
                let frac = 1.0 - k as f64 / 4.0;
                let t = self.t_lo + (self.t_hi - self.t_lo) * frac;
                (frac, fmt_value(self.transform.inverse(t)))
            })
            .collect()
    }

    /// In-range decade values (plus 0 under symlog), thinned to at most
    /// [`MAX_DECADE_TICKS`] nonzero labels per sign.
    fn decade_values(&self) -> Vec<f64> {
        let tol = 1e-9 * (self.t_hi - self.t_lo).abs().max(1.0);
        let in_range = |v: f64| {
            let t = self.transform.forward(v);
            t >= self.t_lo - tol && t <= self.t_hi + tol
        };
        let thin = |exps: Vec<i32>| -> Vec<i32> {
            let step = exps.len().div_ceil(MAX_DECADE_TICKS).max(1);
            exps.into_iter().step_by(step).collect()
        };
        match self.transform {
            YTransform::Linear => Vec::new(),
            YTransform::Log10 => {
                let exps: Vec<i32> = (self.t_lo.ceil() as i32..=self.t_hi.floor() as i32).collect();
                thin(exps).into_iter().map(|e| 10f64.powi(e)).collect()
            }
            YTransform::SymLog { linear_threshold } => {
                let lo_v = self.transform.inverse(self.t_lo);
                let hi_v = self.transform.inverse(self.t_hi);
                let max_abs = lo_v.abs().max(hi_v.abs());
                // The threshold decade itself sits only log10(2) ≈ 0.3 decades
                // above 0, so its label would collide with the "0" label.
                let e_lo = linear_threshold.log10().floor() as i32 + 1;
                let e_hi = max_abs.log10().ceil().max(e_lo as f64) as i32;
                let mut out = Vec::new();
                if in_range(0.0) {
                    out.push(0.0);
                }
                for sign in [1.0, -1.0] {
                    let exps: Vec<i32> = (e_lo..=e_hi)
                        .filter(|&e| in_range(sign * 10f64.powi(e)))
                        .collect();
                    out.extend(thin(exps).into_iter().map(|e| sign * 10f64.powi(e)));
                }
                out
            }
        }
    }
}

/// Plain finite min/max over several slices; `None` when nothing is finite.
fn finite_extent(slices: &[&[f64]]) -> Option<(f64, f64, f64)> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut smallest_nonzero_abs = f64::INFINITY;
    for s in slices {
        for &v in *s {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
                if v != 0.0 {
                    smallest_nonzero_abs = smallest_nonzero_abs.min(v.abs());
                }
            }
        }
    }
    (lo.is_finite() && hi.is_finite()).then_some((lo, hi, smallest_nonzero_abs))
}

/// Finite min/max; a constant range is widened by ±1 so it still has height.
pub fn finite_min_max(slices: &[&[f64]]) -> Option<(f64, f64)> {
    let (lo, hi, _) = finite_extent(slices)?;
    if (hi - lo).abs() < f64::EPSILON {
        return Some((lo - 1.0, hi + 1.0));
    }
    Some((lo, hi))
}

/// Like [`finite_min_max`] (unwidened) plus the smallest nonzero |v|, which
/// sets the symlog threshold. The third value is `INFINITY` when all are zero.
pub fn finite_min_max_with_smallest_nonzero(slices: &[&[f64]]) -> Option<(f64, f64, f64)> {
    finite_extent(slices)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn linear_fractions_match_old_mapping() {
        let s = YScale::linear(10.0, 30.0);
        assert!(close(s.fraction_of_height(10.0), 0.0));
        assert!(close(s.fraction_of_height(20.0), 0.5));
        assert!(close(s.fraction_of_height(30.0), 1.0));
        let ticks = s.ticks();
        assert_eq!(ticks.len(), 5);
        assert_eq!(ticks[0], (1.0, fmt_value(30.0)));
        assert_eq!(ticks[4], (0.0, fmt_value(10.0)));
    }

    #[test]
    fn nice_linear_rounds_out_with_clean_labels() {
        let s = YScale::linear_nice(0.0, 1.13e9, 0.0);
        let labels: Vec<String> = s.ticks().into_iter().map(|t| t.1).collect();
        assert_eq!(
            labels,
            ["1.2B", "1.0B", "0.8B", "0.6B", "0.4B", "0.2B", "0"]
        );
        assert!(close(s.fraction_of_height(0.0), 0.0));
        assert!(s.fraction_of_height(1.13e9) < 1.0);
    }

    #[test]
    fn nice_linear_pad_clears_a_round_peak_without_crossing_zero() {
        let s = YScale::linear_nice(0.0, 100.0, 0.03);
        assert!(s.fraction_of_height(100.0) < 0.99);
        assert!(close(s.fraction_of_height(0.0), 0.0)); // no negative floor
        let ticks = s.ticks();
        assert!(ticks.iter().all(|t| !t.1.starts_with('-')));
        assert!((4..=7).contains(&ticks.len()), "{ticks:?}");
    }

    #[test]
    fn nice_linear_handles_small_and_negative_ranges() {
        let s = YScale::linear_nice(0.12, 0.47, 0.0);
        let labels: Vec<String> = s.ticks().into_iter().map(|t| t.1).collect();
        assert_eq!(labels.first().map(String::as_str), Some("0.5"));
        assert_eq!(labels.last().map(String::as_str), Some("0.1"));
        let n = YScale::linear_nice(-37.0, 52.0, 0.02);
        assert!(n.fraction_of_height(-37.0) > 0.0 && n.fraction_of_height(52.0) < 1.0);
        assert!(n.ticks().iter().any(|t| t.1 == "0"));
    }

    #[test]
    fn log_decades_are_evenly_spaced() {
        let s = YScale::log(1e3, 1e9, 1e3);
        assert_eq!(s.transform, YTransform::Log10);
        let k = s.fraction_of_height(1e3);
        let m = s.fraction_of_height(1e6);
        let b = s.fraction_of_height(1e9);
        assert!(close(m - k, b - m));
        let labels: Vec<String> = s.ticks().into_iter().map(|t| t.1).collect();
        assert_eq!(
            labels,
            vec!["1B", "100M", "10M", "1M", "100K", "10K", "1K"]
                .into_iter()
                .step_by(2)
                .map(String::from)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn log_ticks_are_thinned_above_six() {
        let s = YScale::log(1e-3, 1e12, 1e-3); // 16 decades
        let n = s.ticks().len();
        assert!((2..=MAX_DECADE_TICKS).contains(&n), "{n} ticks");
    }

    #[test]
    fn narrow_log_range_falls_back_to_five_ticks() {
        let s = YScale::log(200.0, 800.0, 200.0);
        let ticks = s.ticks();
        assert_eq!(ticks.len(), 5);
        assert_eq!(ticks[0].1, fmt_value(800.0));
    }

    #[test]
    fn symlog_handles_zero_and_negatives() {
        let s = YScale::log(-50.0, 1e6, 0.5);
        assert!(matches!(s.transform, YTransform::SymLog { .. }));
        let vals = [-50.0, -1.0, 0.0, 0.5, 10.0, 1e3, 1e6];
        let fr: Vec<f64> = vals.iter().map(|&v| s.fraction_of_height(v)).collect();
        for f in &fr {
            assert!(f.is_finite() && (-1e-9..=1.0 + 1e-9).contains(f), "{f}");
        }
        assert!(fr.windows(2).all(|w| w[0] < w[1]));
        let ticks = s.ticks();
        assert!(ticks.iter().any(|t| t.1 == "0"));
        // Adjacent labels stay at least ~a decade apart (no 0/threshold pile-up).
        assert!(
            ticks.windows(2).all(|w| w[0].0 - w[1].0 > 0.08),
            "{ticks:?}"
        );
    }

    #[test]
    fn symlog_threshold_floor_holds_for_one_tiny_value() {
        let s = YScale::log(0.0, 1e9, 1e-30);
        match s.transform {
            YTransform::SymLog { linear_threshold } => assert!(close(linear_threshold, 1e9 * 1e-8)),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn degenerate_and_missing_inputs_do_not_panic() {
        assert!(finite_min_max(&[&[f64::NAN, f64::NAN]]).is_none());
        let flat = YScale::log(5.0, 5.0, 5.0);
        assert_eq!(flat.fraction_of_height(5.0), 0.5);
        assert_eq!(flat.ticks().len(), 1);
        let zeros = YScale::log(0.0, 0.0, f64::INFINITY);
        assert_eq!(zeros.fraction_of_height(0.0), 0.5);
        let lin = YScale::linear(3.0, 3.0);
        assert_eq!(lin.fraction_of_height(3.0), 0.5);
        assert_eq!(finite_min_max(&[&[2.0, 2.0]]), Some((1.0, 3.0)));
    }
}
