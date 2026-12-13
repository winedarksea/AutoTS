//! Percent-change ramp: a linear % change from the *original* forecast across a
//! row range, applied to a set of series. Pure logic; the panel in
//! `forecast_ramp_panel.rs` only collects inputs and renders the summary.
//!
//! Always multiplying the original (never the current value) means repeated
//! ramps don't compound and existing manual edits in range are replaced.

use crate::forecast_edits::{CellChange, Overrides};
use crate::forecast_point_input::format_pct;
use crate::model::WideData;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PercentRamp {
    pub start_row: usize,
    pub end_row: usize,
    pub start_pct: f64,
    /// Ignored for a single-row range (the start % applies).
    pub end_pct: f64,
}

impl PercentRamp {
    pub fn is_single_row(&self) -> bool {
        self.start_row == self.end_row
    }

    /// Linear interpolation from start % to end % across the range.
    pub fn pct_at(&self, row: usize) -> f64 {
        if self.is_single_row() {
            return self.start_pct;
        }
        let progress = (row - self.start_row) as f64 / (self.end_row - self.start_row) as f64;
        self.start_pct + (self.end_pct - self.start_pct) * progress
    }

    /// Range/number checks shared by Apply and Restore range.
    pub fn validate_range(
        start_row: usize,
        end_row: usize,
        row_count: usize,
    ) -> Result<(), String> {
        if start_row > end_row {
            return Err("Start date is after end date.".into());
        }
        if end_row >= row_count {
            return Err("Date range is outside the forecast.".into());
        }
        Ok(())
    }

    fn validate(&self, row_count: usize) -> Result<(), String> {
        Self::validate_range(self.start_row, self.end_row, row_count)?;
        let end_pct_used = self.is_single_row() || self.end_pct.is_finite();
        if !self.start_pct.is_finite() || !end_pct_used {
            return Err("Percent changes must be finite numbers.".into());
        }
        Ok(())
    }
}

/// Counts shown above Apply.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RampSummary {
    pub date_count: usize,
    pub series_count: usize,
    pub points_affected: usize,
    pub edits_replaced: usize,
    pub skipped_missing: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RampPlan {
    pub changes: Vec<CellChange>,
    pub summary: RampSummary,
}

/// Every cell write the ramp makes over `series` (forecast indices). A result
/// equal to the original is stored as `None`; a missing original is skipped
/// and counted; any non-finite result rejects the whole ramp.
pub fn ramp_changes(
    forecast: &WideData,
    overrides: &Overrides,
    ramp: &PercentRamp,
    series: &[usize],
) -> Result<RampPlan, String> {
    ramp.validate(forecast.datetime.len())?;
    let mut summary = RampSummary {
        date_count: ramp.end_row - ramp.start_row + 1,
        series_count: series.len(),
        ..RampSummary::default()
    };
    let mut changes = Vec::with_capacity(summary.date_count * series.len());
    for &series_index in series {
        let Some(forecast_series) = forecast.series.get(series_index) else {
            continue;
        };
        for row in ramp.start_row..=ramp.end_row {
            let original = forecast_series.values.get(row).copied().unwrap_or(f64::NAN);
            if !original.is_finite() {
                summary.skipped_missing += 1;
                continue;
            }
            // `o + o·p/100` rather than `o·(1 + p/100)`: exact for round inputs
            // (100 at +10% is 110, not 110.00000000000001) and exactly `o` at 0%.
            let value = original + original * ramp.pct_at(row) / 100.0;
            if !value.is_finite() {
                return Err("The ramp produces a value too large to store.".into());
            }
            let existing = overrides
                .get(series_index)
                .and_then(|column| column.get(row))
                .copied()
                .flatten();
            if existing.is_some() {
                summary.edits_replaced += 1;
            }
            summary.points_affected += 1;
            changes.push(CellChange {
                series: series_index,
                row,
                value: (value != original).then_some(value),
            });
        }
    }
    Ok(RampPlan { changes, summary })
}

fn plural(count: usize, one: &str, many: &str) -> String {
    format!("{count} {}", if count == 1 { one } else { many })
}

/// The two summary lines above Apply. `hidden_included` counts series in scope
/// that are hidden on the chart (so their change is not previewed).
pub fn ramp_summary_lines(
    ramp: &PercentRamp,
    summary: &RampSummary,
    hidden_included: usize,
) -> (String, String) {
    let pct = if ramp.is_single_row() {
        format_pct(ramp.start_pct)
    } else {
        format!(
            "{} → {}",
            format_pct(ramp.start_pct),
            format_pct(ramp.end_pct)
        )
    };
    let headline = format!(
        "{} × {} · {pct} of original forecast",
        plural(summary.date_count, "date", "dates"),
        plural(summary.series_count, "series", "series"),
    );
    let mut details = vec![format!(
        "{} affected",
        plural(summary.points_affected, "point", "points")
    )];
    if summary.edits_replaced > 0 {
        details.push(format!(
            "{} replaced",
            plural(summary.edits_replaced, "existing edit", "existing edits")
        ));
    }
    if hidden_included > 0 {
        details.push(format!(
            "{} included",
            plural(hidden_included, "hidden series", "hidden series")
        ));
    }
    if summary.skipped_missing > 0 {
        details.push(format!(
            "{} skipped (no original value)",
            summary.skipped_missing
        ));
    }
    (headline, details.join(" · "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forecast_edits::{apply_cell_changes, restore_range_changes};
    use crate::model::SeriesData;

    fn forecast(values: Vec<Vec<f64>>) -> WideData {
        let rows = values.first().map(Vec::len).unwrap_or(0);
        WideData {
            datetime: (0..rows).map(|r| format!("2026-01-{:02}", r + 1)).collect(),
            series: values
                .into_iter()
                .enumerate()
                .map(|(i, values)| SeriesData {
                    name: format!("s{i}"),
                    values,
                })
                .collect(),
        }
    }

    fn ramp(start_row: usize, end_row: usize, start_pct: f64, end_pct: f64) -> PercentRamp {
        PercentRamp {
            start_row,
            end_row,
            start_pct,
            end_pct,
        }
    }

    fn values_of(plan: &RampPlan) -> Vec<Option<f64>> {
        plan.changes.iter().map(|c| c.value).collect()
    }

    #[test]
    fn ramp_is_linear_from_the_original() {
        let fc = forecast(vec![vec![100.0, 100.0, 100.0]]);
        let plan = ramp_changes(&fc, &vec![vec![None; 3]], &ramp(0, 2, 10.0, 30.0), &[0]).unwrap();
        assert_eq!(
            values_of(&plan),
            vec![Some(110.0), Some(120.0), Some(130.0)]
        );
    }

    #[test]
    fn start_after_end_is_rejected() {
        let fc = forecast(vec![vec![1.0, 2.0]]);
        assert!(ramp_changes(&fc, &vec![], &ramp(1, 0, 5.0, 5.0), &[0]).is_err());
        assert!(PercentRamp::validate_range(1, 0, 2).is_err());
    }

    #[test]
    fn single_row_uses_start_pct_and_ignores_end() {
        let fc = forecast(vec![vec![100.0, 100.0]]);
        let plan = ramp_changes(&fc, &vec![], &ramp(1, 1, 50.0, f64::NAN), &[0]).unwrap();
        assert_eq!(
            plan.changes,
            vec![CellChange {
                series: 0,
                row: 1,
                value: Some(150.0)
            }]
        );
    }

    #[test]
    fn zero_original_stays_zero_as_no_override() {
        let fc = forecast(vec![vec![0.0]]);
        let plan = ramp_changes(&fc, &vec![], &ramp(0, 0, 25.0, 25.0), &[0]).unwrap();
        assert_eq!(values_of(&plan), vec![None]);
    }

    #[test]
    fn negative_original_uses_the_same_formula() {
        let fc = forecast(vec![vec![-100.0]]);
        let plan = ramp_changes(&fc, &vec![], &ramp(0, 0, 10.0, 10.0), &[0]).unwrap();
        assert_eq!(values_of(&plan), vec![Some(-110.0)]);
    }

    #[test]
    fn missing_original_is_skipped_and_counted() {
        let fc = forecast(vec![vec![f64::NAN, 100.0]]);
        let plan = ramp_changes(&fc, &vec![], &ramp(0, 1, 10.0, 10.0), &[0]).unwrap();
        assert_eq!(plan.summary.skipped_missing, 1);
        assert_eq!(plan.summary.points_affected, 1);
        assert_eq!(plan.changes.len(), 1);
    }

    #[test]
    fn non_finite_pct_or_result_commits_nothing() {
        let fc = forecast(vec![vec![1e308, 1.0]]);
        assert!(ramp_changes(&fc, &vec![], &ramp(0, 1, f64::NAN, 5.0), &[0]).is_err());
        assert!(ramp_changes(&fc, &vec![], &ramp(0, 1, 5.0, f64::INFINITY), &[0]).is_err());
        assert!(ramp_changes(&fc, &vec![], &ramp(0, 0, 100.0, 100.0), &[0]).is_err());
    }

    #[test]
    fn result_equal_to_original_is_none() {
        let fc = forecast(vec![vec![42.0, 42.0]]);
        let plan = ramp_changes(
            &fc,
            &vec![vec![Some(50.0), None]],
            &ramp(0, 1, 0.0, 0.0),
            &[0],
        )
        .unwrap();
        assert_eq!(values_of(&plan), vec![None, None]);
        assert_eq!(plan.summary.edits_replaced, 1);
    }

    #[test]
    fn existing_manual_edit_is_replaced_from_the_original_and_undo_returns_it() {
        let fc = forecast(vec![vec![100.0, 100.0]]);
        let mut ovr: Overrides = vec![vec![Some(140.0), None]];
        let plan = ramp_changes(&fc, &ovr, &ramp(0, 1, 5.0, 5.0), &[0]).unwrap();
        assert_eq!(plan.summary.edits_replaced, 1);
        let undo = apply_cell_changes(&mut ovr, &plan.changes);
        assert_eq!(ovr, vec![vec![Some(105.0), Some(105.0)]]);
        let reversed: Vec<CellChange> = undo.into_iter().rev().collect();
        apply_cell_changes(&mut ovr, &reversed);
        // Undo returns the earlier manual edit (140), not the model's 100.
        assert_eq!(ovr, vec![vec![Some(140.0), None]]);
    }

    #[test]
    fn restore_range_clears_even_where_original_is_missing() {
        let ovr: Overrides = vec![vec![Some(5.0), Some(6.0)]];
        let changes = restore_range_changes(&ovr, 0..=1, &[0]);
        assert_eq!(changes.len(), 2);
    }

    #[test]
    fn summary_counts_and_text() {
        let fc = forecast(vec![
            vec![100.0, 100.0, f64::NAN],
            vec![100.0, 100.0, 100.0],
        ]);
        let ovr: Overrides = vec![vec![Some(1.0), None, None], vec![None; 3]];
        let r = ramp(0, 2, 5.0, 20.0);
        let plan = ramp_changes(&fc, &ovr, &r, &[0, 1]).unwrap();
        assert_eq!(
            plan.summary,
            RampSummary {
                date_count: 3,
                series_count: 2,
                points_affected: 5,
                edits_replaced: 1,
                skipped_missing: 1,
            }
        );
        let (headline, details) = ramp_summary_lines(&r, &plan.summary, 1);
        assert_eq!(
            headline,
            "3 dates × 2 series · +5% → +20% of original forecast"
        );
        assert_eq!(
            details,
            "5 points affected · 1 existing edit replaced · 1 hidden series included · 1 skipped (no original value)"
        );
    }
}
