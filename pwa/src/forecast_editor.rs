//! Section IV editor shell: the collapsible "Edit forecast" expander (series
//! picker, Points | Percent ramp switch) and the always-visible action row
//! (Download, Undo, Reset series, Reset all series).
//!
//! The body renders only while the expander is open, so users who never edit
//! pay nothing for a 365-row table.

use leptos::*;

use crate::forecast_edit_state::{EditMode, ForecastEditState};
use crate::forecast_edits::{edit_count_label, restore_all_changes, restore_series_changes};
use crate::forecast_point_table::forecast_point_table;
use crate::forecast_ramp_panel::forecast_ramp_panel;

/// Visible, forecast-backed series as (forecast index, palette index, name).
fn editable_series(edits: ForecastEditState) -> Vec<(usize, usize, String)> {
    edits.links.with(|links| {
        links
            .iter()
            .filter_map(|link| Some((link.forecast_index?, link.history_index, link.name.clone())))
            .collect()
    })
}

fn series_picker(edits: ForecastEditState) -> impl IntoView {
    move || {
        let series = editable_series(edits);
        (series.len() > 1).then(|| {
            let swatch = {
                let series = series.clone();
                move || {
                    let active = edits.edit_series.get();
                    let color = series
                        .iter()
                        .find(|(forecast_index, _, _)| Some(*forecast_index) == active)
                        .map_or(0, |(_, color, _)| *color);
                    format!("background:var(--viz-s{})", color % 7)
                }
            };
            let options = series
                .into_iter()
                .map(|(forecast_index, _, name)| {
                    let label = move || {
                        let edited = edits
                            .counts
                            .with(|c| c.per_series.get(forecast_index).copied().unwrap_or(0));
                        if edited > 0 {
                            format!("{name} · {edited} edited")
                        } else {
                            name.clone()
                        }
                    };
                    view! { <option value=forecast_index.to_string()>{label}</option> }
                })
                .collect_view();
            view! {
                <label class="md-edit-inline-field md-edit-series-picker">
                    <span class="md-label">"Series"</span>
                    <span class="md-edit-picker-row">
                        <span class="md-series-chip-swatch" style=swatch aria-hidden="true"></span>
                        <select
                            prop:value=move || edits.edit_series.get().map(|s| s.to_string()).unwrap_or_default()
                            on:change=move |ev| {
                                if let Ok(series) = event_target_value(&ev).parse::<usize>() {
                                    edits.edit_row.set(None);
                                    edits.edit_series.set(Some(series));
                                }
                            }
                        >
                            {options}
                        </select>
                    </span>
                </label>
            }
        })
    }
}

fn mode_switch(edits: ForecastEditState) -> impl IntoView {
    let item = move |mode: EditMode, label: &'static str| {
        view! {
            <button
                type="button"
                class="md-segmented-item"
                class:active=move || edits.edit_mode.get() == mode
                aria-pressed=move || (edits.edit_mode.get() == mode).to_string()
                on:click=move |_| edits.set_mode(mode)
            >
                {label}
            </button>
        }
    };
    view! {
        <div class="md-segmented" role="group" aria-label="Edit mode">
            {item(EditMode::Points, "Points")}
            {item(EditMode::Ramp, "Percent ramp")}
        </div>
    }
}

fn editor_body(edits: ForecastEditState) -> impl IntoView {
    view! {
        <div class="md-edit-body">
            <div class="md-edit-toolbar">
                {series_picker(edits)}
                {mode_switch(edits)}
            </div>
            {move || match edits.edit_mode.get() {
                EditMode::Points => forecast_point_table(edits).into_view(),
                EditMode::Ramp => forecast_ramp_panel(edits).into_view(),
            }}
        </div>
    }
}

/// The expander plus the action row beneath it.
pub fn forecast_editor(edits: ForecastEditState, on_download: Callback<()>) -> impl IntoView {
    let count_label = move || edits.counts.with(edit_count_label);
    let reset_series_changes = move || {
        let Some(series) = edits.edit_series.get_untracked() else {
            return Vec::new();
        };
        edits
            .overrides
            .with_untracked(|ovr| restore_series_changes(ovr, series))
    };

    view! {
        <details
            class="md-expander md-edit"
            style="margin-top:12px"
            prop:open=move || edits.editor_open.get()
            on:toggle=move |ev| {
                let details: web_sys::Element = event_target(&ev);
                edits.set_open(details.has_attribute("open"));
            }
        >
            <summary>
                "Edit forecast"
                {move || (!edits.editor_open.get()).then(count_label).flatten()
                    .map(|label| view! { <span class="md-edit-count-chip">{label}</span> })}
            </summary>
            {move || edits.editor_open.get().then(|| editor_body(edits))}
        </details>

        <div class="md-btn-row md-edit-actions" style="margin-top:12px">
            <button class="md-btn filled" on:click=move |_| on_download.call(())>
                "Download forecast CSV"
            </button>
            {move || edits.preview.with(Option::is_some).then(|| view! {
                <span class="md-edit-note">"Downloads saved values; the ramp preview is not applied yet."</span>
            })}
            // One stable element: a blur commit fired by pressing this button
            // changes the record between mousedown and click, and a re-created
            // button would swallow the click.
            <button class="md-btn tonal" type="button"
                style:display=move || edits.undo_record.with(Option::is_none).then_some("none")
                on:click=move |_| edits.undo()>
                {move || edits.undo_record.with(|r| r.as_ref().map(|r| r.button_label()))}
            </button>
            <button class="md-btn text" type="button"
                disabled=move || {
                    let series = edits.edit_series.get();
                    edits.counts.with(|c| series.and_then(|s| c.per_series.get(s)).copied().unwrap_or(0) == 0)
                }
                title="Restore the series open in the editor to its original forecast"
                on:click=move |_| edits.commit("Reset series", reset_series_changes())>
                "Reset series"
            </button>
            <button class="md-btn text" type="button"
                disabled=move || edits.counts.with(|c| c.total_points == 0)
                title="Restore every series to its original forecast (undoable)"
                on:click=move |_| {
                    let changes = edits.overrides.with_untracked(restore_all_changes);
                    edits.commit("Reset all series", changes);
                }>
                "Reset all series"
            </button>
        </div>
    }
}
