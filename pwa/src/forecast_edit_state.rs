//! Reactive state for the forecast editor, bundled as `Copy` signals (like
//! `ChartUi`) so view helpers can take it by value.
//!
//! Invariant: user edits reach `overrides` only through [`ForecastEditState::commit`]
//! or [`ForecastEditState::undo`], and only those two save. Loading or
//! generating a forecast goes through [`ForecastEditState::load`], which never
//! writes, so a forecast switch can no longer overwrite another artifact.

use std::collections::{HashMap, HashSet};

use leptos::*;
use serde_json::{json, Value};

use crate::forecast_edits::{
    apply_cell_changes, changes_have_effect, edit_counts, CellChange, EditCounts, Overrides,
    PreviewLayer,
};
use crate::forecast_ramp::{ramp_changes, PercentRamp, RampPlan};
use crate::model::{ChartSeriesLink, WideData};
use crate::storage;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EditMode {
    Points,
    Ramp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RampScope {
    /// The series open in the editor.
    This,
    /// Every series drawn on the chart.
    Visible,
    /// Every forecast series, hidden ones included.
    All,
}

/// Unapplied ramp inputs, kept as typed text so a half-typed "-" is not lost.
#[derive(Clone, Debug, PartialEq)]
pub struct RampDraft {
    pub start_row: usize,
    /// `None` = the last forecast row.
    pub end_row: Option<usize>,
    pub start_pct: String,
    pub end_pct: String,
    pub scope: RampScope,
}

impl Default for RampDraft {
    fn default() -> Self {
        RampDraft {
            start_row: 0,
            end_row: None,
            start_pct: String::new(),
            end_pct: String::new(),
            scope: RampScope::This,
        }
    }
}

fn parse_pct(text: &str) -> Option<Result<f64, String>> {
    let trimmed = text.trim().trim_end_matches('%').trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(
        trimmed
            .parse::<f64>()
            .ok()
            .filter(|pct| pct.is_finite())
            .ok_or_else(|| format!("“{}” is not a finite percent.", text.trim())),
    )
}

impl RampDraft {
    pub fn end_row_for(&self, row_count: usize) -> usize {
        self.end_row.unwrap_or(row_count.saturating_sub(1))
    }

    /// The ramp, or `None` while percent fields are still blank (Apply simply
    /// stays disabled, without an error).
    pub fn resolve(&self, row_count: usize) -> Option<Result<PercentRamp, String>> {
        let end_row = self.end_row_for(row_count);
        if let Err(message) = PercentRamp::validate_range(self.start_row, end_row, row_count) {
            return Some(Err(message));
        }
        let start_pct = match parse_pct(&self.start_pct)? {
            Ok(pct) => pct,
            Err(message) => return Some(Err(message)),
        };
        let end_pct = if self.start_row == end_row {
            start_pct
        } else {
            match parse_pct(&self.end_pct)? {
                Ok(pct) => pct,
                Err(message) => return Some(Err(message)),
            }
        };
        Some(Ok(PercentRamp {
            start_row: self.start_row,
            end_row,
            start_pct,
            end_pct,
        }))
    }
}

/// One level of undo: the previous value of every cell the last commit changed.
#[derive(Clone, Debug, PartialEq)]
pub struct UndoRecord {
    pub label: String,
    previous: Vec<CellChange>,
}

impl UndoRecord {
    pub fn button_label(&self) -> String {
        let count = self.previous.len();
        format!(
            "Undo: {} ({count} point{})",
            self.label,
            if count == 1 { "" } else { "s" }
        )
    }
}

#[derive(Clone, Copy)]
pub struct ForecastEditState {
    pub forecast: RwSignal<Option<WideData>>,
    /// Shared chart mapping (see `model::visible_series_links`).
    pub links: Memo<Vec<ChartSeriesLink>>,
    pub overrides: RwSignal<Overrides>,
    pub undo_record: RwSignal<Option<UndoRecord>>,
    pub editor_open: RwSignal<bool>,
    pub edit_mode: RwSignal<EditMode>,
    /// Forecast index of the series open in the editor.
    pub edit_series: RwSignal<Option<usize>>,
    pub edit_row: RwSignal<Option<usize>>,
    /// Row whose input should take focus once the table is rendered.
    pub pending_focus_row: RwSignal<Option<usize>>,
    pub ramp_draft: RwSignal<RampDraft>,
    pub edited_only: RwSignal<bool>,
    pub counts: Memo<EditCounts>,
    pub ramp_plan: Memo<Option<Result<RampPlan, String>>>,
    /// Draft ramp over *visible* series, present only while it changes something.
    pub preview: Memo<Option<PreviewLayer>>,
    active_forecast_artifact_id: RwSignal<Option<String>>,
    active_dataset_artifact_id: RwSignal<Option<String>>,
    error: RwSignal<Option<String>>,
    save_counter: StoredValue<u64>,
    latest_save_by_artifact: StoredValue<HashMap<String, u64>>,
}

impl ForecastEditState {
    pub fn new(
        forecast: RwSignal<Option<WideData>>,
        links: Memo<Vec<ChartSeriesLink>>,
        active_forecast_artifact_id: RwSignal<Option<String>>,
        active_dataset_artifact_id: RwSignal<Option<String>>,
        error: RwSignal<Option<String>>,
    ) -> Self {
        let overrides = create_rw_signal::<Overrides>(Vec::new());
        let editor_open = create_rw_signal(false);
        let edit_mode = create_rw_signal(EditMode::Points);
        let edit_series = create_rw_signal::<Option<usize>>(None);
        let ramp_draft = create_rw_signal(RampDraft::default());
        let undo_record = create_rw_signal::<Option<UndoRecord>>(None);
        let edit_row = create_rw_signal::<Option<usize>>(None);

        let counts = create_memo(move |_| overrides.with(edit_counts));
        let ramp_plan = create_memo(move |_| {
            if !editor_open.get() || edit_mode.get() != EditMode::Ramp {
                return None;
            }
            let draft = ramp_draft.get();
            forecast.with(|fc| {
                let fc = fc.as_ref()?;
                let ramp = match draft.resolve(fc.datetime.len())? {
                    Ok(ramp) => ramp,
                    Err(message) => return Some(Err(message)),
                };
                let series = match scope_series(draft.scope, fc, links, edit_series) {
                    Ok(series) => series,
                    Err(message) => return Some(Err(message)),
                };
                Some(overrides.with(|ovr| ramp_changes(fc, ovr, &ramp, &series)))
            })
        });
        let preview = create_memo(move |_| {
            ramp_plan.with(|plan| {
                let Some(Ok(plan)) = plan else {
                    return None;
                };
                let visible: HashSet<usize> =
                    links.with(|links| links.iter().filter_map(|l| l.forecast_index).collect());
                let layer = PreviewLayer::from_changes(
                    plan.changes.iter().filter(|c| visible.contains(&c.series)),
                );
                overrides
                    .with(|ovr| layer.changes_anything(ovr))
                    .then_some(layer)
            })
        });

        // A different forecast invalidates every row/series reference.
        create_effect(move |_| {
            forecast.track();
            undo_record.set(None);
            ramp_draft.set(RampDraft::default());
            edit_row.set(None);
            // Indices may mean different series now; the clamp effect below
            // re-picks the first visible one.
            edit_series.set(None);
        });
        // The editor follows the chart: keep it on a visible, forecast-backed series.
        create_effect(move |_| {
            let visible: Vec<usize> =
                links.with(|links| links.iter().filter_map(|l| l.forecast_index).collect());
            let current = edit_series.get();
            if current.is_none_or(|series| !visible.contains(&series)) {
                let next = visible.first().copied();
                if next != current {
                    edit_series.set(next);
                }
            }
        });

        ForecastEditState {
            forecast,
            links,
            overrides,
            undo_record,
            editor_open,
            edit_mode,
            edit_series,
            edit_row,
            pending_focus_row: create_rw_signal(None),
            ramp_draft,
            edited_only: create_rw_signal(false),
            counts,
            ramp_plan,
            preview,
            active_forecast_artifact_id,
            active_dataset_artifact_id,
            error,
            save_counter: store_value(0),
            latest_save_by_artifact: store_value(HashMap::new()),
        }
    }

    /// Forecast indices of series drawn on the chart (tracked read).
    pub fn visible_forecast_series(&self) -> Vec<usize> {
        self.links
            .with(|links| links.iter().filter_map(|l| l.forecast_index).collect())
    }

    /// Replace overrides for a newly loaded/generated/cleared forecast. Never
    /// saves: the caller owns the artifact this matrix came from.
    pub fn load(&self, overrides: Overrides) {
        self.overrides.set(overrides);
        self.undo_record.set(None);
    }

    /// The one write path for user edits: apply in a single update (one chart
    /// redraw), record undo, save. No-ops do nothing at all.
    pub fn commit(&self, label: &str, changes: Vec<CellChange>) {
        if !self
            .overrides
            .with_untracked(|ovr| changes_have_effect(ovr, &changes))
        {
            return;
        }
        let mut previous = Vec::new();
        self.overrides
            .update(|ovr| previous = apply_cell_changes(ovr, &changes));
        self.undo_record.set(Some(UndoRecord {
            label: label.to_string(),
            previous,
        }));
        self.save();
    }

    pub fn undo(&self) {
        let Some(record) = self.undo_record.get_untracked() else {
            return;
        };
        let reversed: Vec<CellChange> = record.previous.iter().rev().copied().collect();
        self.overrides.update(|ovr| {
            apply_cell_changes(ovr, &reversed);
        });
        self.undo_record.set(None);
        self.save();
    }

    /// Persist after the forecast artifact first gets its id (edits made while
    /// it was still being stored would otherwise be lost).
    pub fn save_if_edited(&self) {
        if self.counts.get_untracked().total_points > 0 {
            self.save();
        }
    }

    /// Save the current matrix to the artifact active *now*. Latest-wins per
    /// artifact: a save superseded while its artifact was being read is dropped.
    fn save(&self) {
        let Some(artifact_id) = self.active_forecast_artifact_id.get_untracked() else {
            return;
        };
        let snapshot = self.overrides.get_untracked();
        self.save_counter.update_value(|counter| *counter += 1);
        let generation = self.save_counter.get_value();
        self.latest_save_by_artifact.update_value(|latest| {
            latest.insert(artifact_id.clone(), generation);
        });
        let latest_save_by_artifact = self.latest_save_by_artifact;
        let protected: Vec<String> = self
            .active_dataset_artifact_id
            .get_untracked()
            .into_iter()
            .collect();
        let error = self.error;
        spawn_local(async move {
            let result: Result<(), String> = async {
                let mut artifact = storage::get_artifact(&artifact_id).await?;
                let superseded = latest_save_by_artifact
                    .with_value(|latest| latest.get(&artifact_id) != Some(&generation));
                if superseded {
                    return Ok(());
                }
                artifact
                    .get_mut("data")
                    .and_then(Value::as_object_mut)
                    .ok_or_else(|| "saved forecast has no data".to_string())?
                    .insert("overrides".into(), json!(snapshot));
                storage::put_artifact(artifact, &protected)
                    .await
                    .map(|_| ())
            }
            .await;
            if let Err(message) = result {
                error.set(Some(format!("Adjustments could not be saved: {message}")));
            }
        });
    }

    pub fn set_open(&self, open: bool) {
        if open != self.editor_open.get_untracked() {
            self.editor_open.set(open);
        }
        if !open {
            self.cancel_ramp();
        }
    }

    pub fn set_mode(&self, mode: EditMode) {
        if mode != self.edit_mode.get_untracked() {
            self.cancel_ramp();
            self.edit_mode.set(mode);
        }
    }

    pub fn cancel_ramp(&self) {
        if self.ramp_draft.get_untracked() != RampDraft::default() {
            self.ramp_draft.set(RampDraft::default());
        }
    }

    /// Chart click / Jump to date: open Points mode and focus that row.
    pub fn select_row(&self, row: usize) {
        self.edited_only.set(false);
        self.set_mode(EditMode::Points);
        self.set_open(true);
        self.edit_row.set(Some(row));
        self.pending_focus_row.set(Some(row));
    }
}

/// Forecast indices a ramp scope covers (tracked reads, for the plan memo).
fn scope_series(
    scope: RampScope,
    forecast: &WideData,
    links: Memo<Vec<ChartSeriesLink>>,
    edit_series: RwSignal<Option<usize>>,
) -> Result<Vec<usize>, String> {
    let visible: Vec<usize> =
        links.with(|links| links.iter().filter_map(|l| l.forecast_index).collect());
    let needs_visible = "Select a series on the chart, or choose All series.";
    match scope {
        RampScope::This => edit_series
            .get()
            .map(|series| vec![series])
            .ok_or_else(|| needs_visible.to_string()),
        RampScope::Visible if visible.is_empty() => Err(needs_visible.to_string()),
        RampScope::Visible => Ok(visible),
        RampScope::All => Ok((0..forecast.series.len()).collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draft(start_row: usize, end_row: Option<usize>, start: &str, end: &str) -> RampDraft {
        RampDraft {
            start_row,
            end_row,
            start_pct: start.into(),
            end_pct: end.into(),
            scope: RampScope::This,
        }
    }

    #[test]
    fn blank_percent_fields_are_incomplete_not_errors() {
        assert_eq!(draft(0, None, "", "").resolve(10), None);
        assert_eq!(draft(0, None, "5", "").resolve(10), None);
    }

    #[test]
    fn start_after_end_errors_before_percent_entry() {
        assert!(matches!(
            draft(5, Some(2), "", "").resolve(10),
            Some(Err(_))
        ));
    }

    #[test]
    fn single_row_needs_only_the_start_percent() {
        let ramp = draft(3, Some(3), "+5%", "").resolve(10).unwrap().unwrap();
        assert_eq!((ramp.start_pct, ramp.end_pct), (5.0, 5.0));
    }

    #[test]
    fn non_finite_percent_is_an_error() {
        assert!(matches!(
            draft(0, None, "abc", "5").resolve(10),
            Some(Err(_))
        ));
        assert!(matches!(
            draft(0, None, "5", "inf").resolve(10),
            Some(Err(_))
        ));
    }

    #[test]
    fn open_end_resolves_to_last_row() {
        let ramp = draft(0, None, "5", "20").resolve(30).unwrap().unwrap();
        assert_eq!(ramp.end_row, 29);
    }
}
