//! Which y-scale a freshly loaded dataset opens in.
//!
//! Evaluated once per load; after that the control belongs to the user.

use crate::chart_scale::{finite_min_max_with_smallest_nonzero, YScaleMode};

/// Below this share of plot height a series reads as a flat line.
const FLAT_SHARE_OF_HEIGHT: f64 = 0.05;

/// True when at least half the non-constant series would span under 5% of
/// the plot on a shared linear axis — the case where Linear hides most lines.
pub fn series_scales_are_mismatched(per_series_ranges: &[(f64, f64)]) -> bool {
    let ranges: Vec<(f64, f64)> = per_series_ranges
        .iter()
        .copied()
        .filter(|(lo, hi)| lo.is_finite() && hi.is_finite() && hi - lo > 0.0)
        .collect();
    if ranges.len() < 2 {
        return false;
    }
    let lo = ranges.iter().map(|r| r.0).fold(f64::INFINITY, f64::min);
    let hi = ranges.iter().map(|r| r.1).fold(f64::NEG_INFINITY, f64::max);
    let shared_span = hi - lo;
    if shared_span <= 0.0 {
        return false;
    }
    let flat = ranges
        .iter()
        .filter(|(l, h)| (h - l) / shared_span < FLAT_SHARE_OF_HEIGHT)
        .count();
    flat * 2 >= ranges.len()
}

/// Starting mode for a freshly loaded dataset: Independent when the selected
/// series are badly mismatched in scale, Linear otherwise.
pub fn starting_y_scale_mode(selected_series_values: &[&[f64]]) -> YScaleMode {
    let ranges: Vec<(f64, f64)> = selected_series_values
        .iter()
        .filter_map(|values| {
            finite_min_max_with_smallest_nonzero(&[values]).map(|(lo, hi, _)| (lo, hi))
        })
        .collect();
    if series_scales_are_mismatched(&ranges) {
        YScaleMode::Independent
    } else {
        YScaleMode::Linear
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mismatch_rule() {
        let mut one_big: Vec<(f64, f64)> = vec![(0.0, 1e9)];
        one_big.extend((0..26).map(|i| (10.0 + i as f64, 100.0 + i as f64)));
        assert!(series_scales_are_mismatched(&one_big));

        let similar: Vec<(f64, f64)> = (0..10)
            .map(|i| (90.0 + i as f64, 120.0 + i as f64))
            .collect();
        assert!(!series_scales_are_mismatched(&similar));

        let mut many_plus_quiet: Vec<(f64, f64)> = (0..100).map(|_| (0.0, 100.0)).collect();
        many_plus_quiet.push((50.0, 50.5));
        assert!(!series_scales_are_mismatched(&many_plus_quiet));

        // Constant series are ignored: they can't be "flat" in a fixable way.
        let mut with_constants: Vec<(f64, f64)> = (0..10).map(|_| (5.0, 5.0)).collect();
        with_constants.extend([(0.0, 100.0), (0.0, 90.0)]);
        assert!(!series_scales_are_mismatched(&with_constants));
    }

    #[test]
    fn starting_mode_uses_selected_values() {
        let big = [0.0, 1e9];
        let small = [1.0, 2.0];
        assert_eq!(
            starting_y_scale_mode(&[&big, &small]),
            YScaleMode::Independent
        );
        assert_eq!(starting_y_scale_mode(&[&small, &small]), YScaleMode::Linear);
    }
}
