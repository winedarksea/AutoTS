//! Pure forecast-edit logic: cell changes + undo records, edit counts, and the "displayed" value helpers that layer an unsaved ramp
//! preview over committed overrides.
//!
//! Every helper here is signal-free so the chart, tooltip, table and ramp
//! panel all read values through one code path and cannot disagree.

use std::collections::HashMap;

use crate::model::WideData;

/// Per-series, per-row manual overrides, indexed by *forecast* series index.
/// `None` = the model's original value.
pub type Overrides = Vec<Vec<Option<f64>>>;

/// One cell write: set `(series, row)` to `value` (`None` restores the original).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellChange {
    pub series: usize,
    pub row: usize,
    pub value: Option<f64>,
}

/// Size `raw` to the forecast's shape. Saved artifacts from older builds may
/// carry an empty or ragged matrix; edits to a missing cell must not be lost.
pub fn overrides_shaped_for(forecast: &WideData, mut raw: Overrides) -> Overrides {
    raw.resize_with(forecast.series.len(), Vec::new);
    for (column, series) in raw.iter_mut().zip(&forecast.series) {
        column.resize(series.values.len(), None);
        // A stored non-finite override would poison CSV export and the chart.
        for cell in column.iter_mut() {
            if cell.is_some_and(|value| !value.is_finite()) {
                *cell = None;
            }
        }
    }
    raw
}

/// True when at least one change would alter `overrides` (commit skips no-ops
/// so an untouched Enter neither redraws, saves, nor replaces the undo record).
pub fn changes_have_effect(overrides: &Overrides, changes: &[CellChange]) -> bool {
    changes
        .iter()
        .any(|change| current_cell(overrides, change.series, change.row) != change.value)
}

fn current_cell(overrides: &Overrides, series: usize, row: usize) -> Option<f64> {
    overrides
        .get(series)
        .and_then(|column| column.get(row))
        .copied()
        .flatten()
}

/// Apply `changes` in order and return the undo record: the previous value of
/// every cell that actually changed, in application order. Undo replays it in
/// reverse, so a cell touched twice returns to its first previous value.
pub fn apply_cell_changes(overrides: &mut Overrides, changes: &[CellChange]) -> Vec<CellChange> {
    let mut previous_values = Vec::new();
    for change in changes {
        if overrides.len() <= change.series {
            overrides.resize_with(change.series + 1, Vec::new);
        }
        let column = &mut overrides[change.series];
        if column.len() <= change.row {
            column.resize(change.row + 1, None);
        }
        let previous = column[change.row];
        if previous != change.value {
            column[change.row] = change.value;
            previous_values.push(CellChange {
                series: change.series,
                row: change.row,
                value: previous,
            });
        }
    }
    previous_values
}

/// Changes that restore every edited cell in `rows` of each series in `series`.
/// Clears overrides even where the original value is missing.
pub fn restore_range_changes(
    overrides: &Overrides,
    rows: std::ops::RangeInclusive<usize>,
    series: &[usize],
) -> Vec<CellChange> {
    let mut changes = Vec::new();
    for &series_index in series {
        let Some(column) = overrides.get(series_index) else {
            continue;
        };
        // Clamp to the column so an open-ended range never walks past it.
        let last_row = (*rows.end()).min(column.len().saturating_sub(1));
        if column.is_empty() || *rows.start() > last_row {
            continue;
        }
        let first_row = *rows.start();
        changes.extend(
            column[first_row..=last_row]
                .iter()
                .enumerate()
                .filter(|(_, cell)| cell.is_some())
                .map(|(offset, _)| CellChange {
                    series: series_index,
                    row: first_row + offset,
                    value: None,
                }),
        );
    }
    changes
}

/// Changes that restore every edited cell of one series.
pub fn restore_series_changes(overrides: &Overrides, series: usize) -> Vec<CellChange> {
    restore_range_changes(overrides, 0..=usize::MAX, &[series])
}

/// Changes that restore every edited cell of every series.
pub fn restore_all_changes(overrides: &Overrides) -> Vec<CellChange> {
    let all_series: Vec<usize> = (0..overrides.len()).collect();
    restore_range_changes(overrides, 0..=usize::MAX, &all_series)
}

/// Edit counts for the picker and the collapsed-section chip.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EditCounts {
    pub per_series: Vec<usize>,
    pub total_points: usize,
    pub series_edited: usize,
}

pub fn edit_counts(overrides: &Overrides) -> EditCounts {
    let per_series: Vec<usize> = overrides
        .iter()
        .map(|column| column.iter().filter(|cell| cell.is_some()).count())
        .collect();
    EditCounts {
        total_points: per_series.iter().sum(),
        series_edited: per_series.iter().filter(|&&count| count > 0).count(),
        per_series,
    }
}

/// "12 points · 3 series edited" (singulars handled), or `None` when clean.
pub fn edit_count_label(counts: &EditCounts) -> Option<String> {
    (counts.total_points > 0).then(|| {
        format!(
            "{} point{} · {} series edited",
            counts.total_points,
            if counts.total_points == 1 { "" } else { "s" },
            counts.series_edited
        )
    })
}

/// Saved overrides, read leniently: a malformed entry becomes `None` instead
/// of discarding the whole matrix (which the next save would then overwrite).
pub fn parse_saved_overrides(value: Option<&serde_json::Value>) -> Overrides {
    value
        .and_then(serde_json::Value::as_array)
        .map(|columns| {
            columns
                .iter()
                .map(|column| {
                    column
                        .as_array()
                        .map(|cells| cells.iter().map(serde_json::Value::as_f64).collect())
                        .unwrap_or_default()
                })
                .collect()
        })
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Displayed values (committed overrides + optional unsaved preview)
// ---------------------------------------------------------------------------

/// An unsaved ramp draft layered over the committed overrides, for display only.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PreviewLayer {
    cells: HashMap<(usize, usize), Option<f64>>,
}

impl PreviewLayer {
    pub fn from_changes<'a>(changes: impl IntoIterator<Item = &'a CellChange>) -> Self {
        PreviewLayer {
            cells: changes
                .into_iter()
                .map(|change| ((change.series, change.row), change.value))
                .collect(),
        }
    }

    /// `Some(value)` when the preview covers this cell (value may be `None`).
    pub fn cell(&self, series: usize, row: usize) -> Option<Option<f64>> {
        self.cells.get(&(series, row)).copied()
    }

    /// True when showing the preview would change anything on screen.
    pub fn changes_anything(&self, overrides: &Overrides) -> bool {
        self.cells
            .iter()
            .any(|(&(series, row), &value)| current_cell(overrides, series, row) != value)
    }
}

/// The override in effect for display: preview first, then committed.
pub fn displayed_override(
    overrides: &Overrides,
    preview: Option<&PreviewLayer>,
    series: usize,
    row: usize,
) -> Option<f64> {
    preview
        .and_then(|layer| layer.cell(series, row))
        .unwrap_or_else(|| current_cell(overrides, series, row))
}

pub fn displayed_value(
    forecast: &WideData,
    overrides: &Overrides,
    preview: Option<&PreviewLayer>,
    series: usize,
    row: usize,
) -> f64 {
    let original = forecast
        .series
        .get(series)
        .and_then(|s| s.values.get(row))
        .copied()
        .unwrap_or(f64::NAN);
    displayed_override(overrides, preview, series, row).unwrap_or(original)
}

pub fn displayed_series_values(
    forecast: &WideData,
    overrides: &Overrides,
    preview: Option<&PreviewLayer>,
    series: usize,
) -> Vec<f64> {
    let Some(forecast_series) = forecast.series.get(series) else {
        return Vec::new();
    };
    (0..forecast_series.values.len())
        .map(|row| displayed_value(forecast, overrides, preview, series, row))
        .collect()
}

/// Bounds shifted by the same per-point delta as the displayed forecast
/// (mirrors `model::effective_bound_values`, preview-aware).
pub fn displayed_bound_values(
    forecast: &WideData,
    bounds: &WideData,
    overrides: &Overrides,
    preview: Option<&PreviewLayer>,
    series: usize,
) -> Vec<f64> {
    let Some(forecast_series) = forecast.series.get(series) else {
        return Vec::new();
    };
    let Some(bound_index) = bounds.index_of(&forecast_series.name) else {
        return Vec::new();
    };
    let bound_values = &bounds.series[bound_index].values;
    forecast_series
        .values
        .iter()
        .enumerate()
        .map(|(row, &original)| {
            let delta = displayed_override(overrides, preview, series, row)
                .map(|adjusted| adjusted - original)
                .unwrap_or(0.0);
            bound_values
                .get(row)
                .map(|bound| bound + delta)
                .unwrap_or(f64::NAN)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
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

    fn set(series: usize, row: usize, value: Option<f64>) -> CellChange {
        CellChange { series, row, value }
    }

    #[test]
    fn shaping_grows_empty_saved_overrides_and_drops_non_finite() {
        let fc = forecast(vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
        let shaped = overrides_shaped_for(&fc, vec![vec![Some(f64::NAN)]]);
        assert_eq!(shaped, vec![vec![None, None], vec![None, None]]);
    }

    #[test]
    fn undo_record_restores_in_reverse_including_repeated_cells() {
        let mut ovr: Overrides = vec![vec![Some(140.0), None]];
        let undo = apply_cell_changes(
            &mut ovr,
            &[
                set(0, 0, Some(105.0)),
                set(0, 0, Some(110.0)),
                set(0, 1, None),
            ],
        );
        assert_eq!(ovr, vec![vec![Some(110.0), None]]);
        // The no-op on (0,1) is not recorded.
        assert_eq!(undo.len(), 2);
        let reversed: Vec<CellChange> = undo.iter().rev().copied().collect();
        apply_cell_changes(&mut ovr, &reversed);
        assert_eq!(ovr, vec![vec![Some(140.0), None]]);
    }

    #[test]
    fn no_op_changes_are_detected() {
        let ovr: Overrides = vec![vec![Some(1.0), None]];
        assert!(!changes_have_effect(
            &ovr,
            &[set(0, 0, Some(1.0)), set(0, 1, None)]
        ));
        assert!(changes_have_effect(&ovr, &[set(0, 1, Some(2.0))]));
    }

    #[test]
    fn restore_range_clears_only_edited_cells_in_scope() {
        let ovr: Overrides = vec![
            vec![Some(1.0), None, Some(3.0)],
            vec![Some(9.0), Some(9.0), Some(9.0)],
        ];
        let changes = restore_range_changes(&ovr, 1..=2, &[0]);
        assert_eq!(changes, vec![set(0, 2, None)]);
        assert_eq!(restore_all_changes(&ovr).len(), 5);
    }

    #[test]
    fn counts_and_label() {
        let counts = edit_counts(&vec![
            vec![Some(1.0), None],
            vec![None, None],
            vec![Some(2.0), Some(3.0)],
        ]);
        assert_eq!(counts.per_series, vec![1, 0, 2]);
        assert_eq!(
            edit_count_label(&counts).as_deref(),
            Some("3 points · 2 series edited")
        );
        assert_eq!(edit_count_label(&EditCounts::default()), None);
    }

    #[test]
    fn preview_layers_over_committed_values_and_bounds() {
        let fc = forecast(vec![vec![10.0, 20.0, 30.0]]);
        let ovr: Overrides = vec![vec![Some(11.0), Some(25.0), None]];
        let layer = PreviewLayer::from_changes(&[set(0, 1, None), set(0, 2, Some(33.0))]);
        assert_eq!(
            displayed_series_values(&fc, &ovr, Some(&layer), 0),
            vec![11.0, 20.0, 33.0]
        );
        assert_eq!(displayed_value(&fc, &ovr, None, 0, 1), 25.0);
        assert!(layer.changes_anything(&ovr));
        let bounds = forecast(vec![vec![12.0, 22.0, 32.0]]);
        assert_eq!(
            displayed_bound_values(&fc, &bounds, &ovr, Some(&layer), 0),
            vec![13.0, 22.0, 35.0]
        );
    }

    #[test]
    fn preview_matching_committed_changes_nothing() {
        let ovr: Overrides = vec![vec![Some(11.0), None]];
        let layer = PreviewLayer::from_changes(&[set(0, 0, Some(11.0)), set(0, 1, None)]);
        assert!(!layer.changes_anything(&ovr));
    }

    #[test]
    fn malformed_saved_overrides_keep_valid_cells() {
        let saved = serde_json::json!([[1.5, "bad", null], [2.0]]);
        assert_eq!(
            parse_saved_overrides(Some(&saved)),
            vec![vec![Some(1.5), None, None], vec![Some(2.0)]]
        );
        assert!(parse_saved_overrides(None).is_empty());
    }
}
