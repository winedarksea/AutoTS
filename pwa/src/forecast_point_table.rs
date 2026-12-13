//! Points mode: one series as an editable table (Date | Original | Forecast |
//! Δ% | Restore).
//!
//! Performance contract for 365-row tables over hundreds of series: rows are
//! built once per (forecast, series); each row reads only its own cell through
//! a memo over `overrides.with(...)`, so a commit re-renders just the rows whose
//! value changed; typing stays in the input's DOM value (no per-keystroke signal).

use leptos::*;
use wasm_bindgen::JsCast;

use crate::dates::{fmt_date, infer_granularity};
use crate::forecast_edit_state::ForecastEditState;
use crate::forecast_edits::CellChange;
use crate::forecast_point_input::{
    delta_pct, format_input_value, format_pct, parse_point_input, PointInputOutcome,
};

fn input_id(row: usize) -> String {
    format!("fe-input-{row}")
}

fn row_input(row: usize) -> Option<web_sys::HtmlInputElement> {
    web_sys::window()?
        .document()?
        .get_element_by_id(&input_id(row))?
        .dyn_into()
        .ok()
}

/// Focus (and select) a row's input. Focusing scrolls it into view.
fn focus_row_input(row: usize) -> bool {
    match row_input(row) {
        Some(input) => {
            let _ = input.focus();
            input.select();
            true
        }
        None => false,
    }
}

/// Move focus to the nearest *rendered* row in `step` direction, skipping rows
/// hidden by the "Show edited only" filter (they have no offsetParent).
fn focus_neighbor(row: usize, step: isize, row_count: usize) {
    let mut candidate = row as isize + step;
    while candidate >= 0 && (candidate as usize) < row_count {
        if let Some(input) = row_input(candidate as usize) {
            if input.offset_parent().is_some() {
                let _ = input.focus();
                input.select();
                return;
            }
        }
        candidate += step;
    }
}

struct RowSpec {
    row: usize,
    date_label: String,
    original: f64,
}

pub fn forecast_point_table(edits: ForecastEditState) -> impl IntoView {
    let message = create_rw_signal::<Option<String>>(None);

    // Chart clicks and Jump-to-date land here once the rows exist.
    create_effect(move |_| {
        if let Some(row) = edits.pending_focus_row.get() {
            request_animation_frame(move || {
                if focus_row_input(row) {
                    edits.pending_focus_row.set(None);
                }
            });
        }
    });

    move || {
        let Some(series) = edits.edit_series.get() else {
            return view! {
                <p class="muted md-body">"Select a series on the chart to edit."</p>
            }
            .into_view();
        };
        // Tracks `forecast` and `edit_series` only; never `overrides`.
        let Some((series_name, rows)) = edits.forecast.with(|fc| {
            let fc = fc.as_ref()?;
            let forecast_series = fc.series.get(series)?;
            let granularity = infer_granularity(&fc.datetime);
            let rows: Vec<RowSpec> = fc
                .datetime
                .iter()
                .enumerate()
                .map(|(row, date)| RowSpec {
                    row,
                    date_label: fmt_date(date, granularity),
                    original: forecast_series.values.get(row).copied().unwrap_or(f64::NAN),
                })
                .collect();
            Some((forecast_series.name.clone(), rows))
        }) else {
            return ().into_view();
        };
        let row_count = rows.len();
        let jump_options = rows
            .iter()
            .map(|spec| {
                view! { <option value=spec.row.to_string()>{spec.date_label.clone()}</option> }
            })
            .collect_view();
        let row_views = rows
            .into_iter()
            .map(|spec| point_row(edits, series, &series_name, spec, row_count, message))
            .collect_view();

        view! {
            <div class="md-edit-toolbar">
                <label class="md-edit-inline-field">
                    <span class="md-label">"Jump to date"</span>
                    <select
                        prop:value=move || edits.edit_row.get().map(|r| r.to_string()).unwrap_or_default()
                        on:change=move |ev| {
                            if let Ok(row) = event_target_value(&ev).parse::<usize>() {
                                edits.select_row(row);
                            }
                        }
                    >
                        <option value="" disabled=true>"Choose…"</option>
                        {jump_options}
                    </select>
                </label>
                <button
                    type="button"
                    class="md-toggle-chip"
                    class:active=move || edits.edited_only.get()
                    aria-pressed=move || edits.edited_only.get().to_string()
                    on:click=move |_| edits.edited_only.update(|on| *on = !*on)
                >
                    <span class="md-toggle-chip-mark" aria-hidden="true"></span>
                    "Show edited only"
                </button>
            </div>
            <p class="md-edit-message" aria-live="polite">{move || message.get()}</p>
            {move || (edits.edited_only.get()
                && edits.counts.with(|c| c.per_series.get(series).copied().unwrap_or(0) == 0))
                .then(|| view! { <p class="muted md-body">"No edited points in this series."</p> })}
            <div class="md-edit-table-wrap" class:md-edit-only-edited=move || edits.edited_only.get()>
                <table class="md-table md-edit-table">
                    <thead>
                        <tr>
                            <th>"Date"</th>
                            <th>"Original"</th>
                            <th>"Forecast"</th>
                            <th class="md-edit-col-delta">"Δ%"</th>
                            <th><span class="sr-only">"Restore"</span></th>
                        </tr>
                    </thead>
                    <tbody>{row_views}</tbody>
                </table>
            </div>
        }
        .into_view()
    }
}

fn point_row(
    edits: ForecastEditState,
    series: usize,
    series_name: &str,
    spec: RowSpec,
    row_count: usize,
    message: RwSignal<Option<String>>,
) -> impl IntoView {
    let RowSpec {
        row,
        date_label,
        original,
    } = spec;
    // Only this row's cell: a commit elsewhere leaves this row's DOM untouched.
    let cell = create_memo(move |_| {
        edits.overrides.with(|ovr| {
            ovr.get(series)
                .and_then(|col| col.get(row))
                .copied()
                .flatten()
        })
    });
    let shown = move || format_input_value(cell.get().unwrap_or(original));
    let shown_untracked = move || format_input_value(cell.get_untracked().unwrap_or(original));
    // StoredValue keeps the closure `Copy` for both blur and keydown handlers.
    let label_for_message = store_value(date_label.clone());
    let commit_input = move |input: &web_sys::HtmlInputElement| match parse_point_input(
        &input.value(),
        original,
        cell.get_untracked(),
    ) {
        // Leaves any message alone: Enter's focus move fires a blur that
        // re-commits the reset text, which must not erase an Invalid notice.
        PointInputOutcome::Unchanged => input.set_value(&shown_untracked()),
        PointInputOutcome::Set(value) => {
            let label = if value.is_some() {
                "Point edit"
            } else {
                "Restore point"
            };
            edits.commit(label, vec![CellChange { series, row, value }]);
            input.set_value(&shown_untracked());
            message.set(None);
        }
        PointInputOutcome::Invalid(reason) => {
            input.set_value(&shown_untracked());
            message.set(Some(format!(
                "{}: {reason} Kept the previous value.",
                label_for_message.get_value()
            )));
        }
    };
    let input_label = format!("Forecast for {series_name} on {date_label}");
    let restore_label = format!("Restore {series_name} on {date_label} to the original");
    let original_text = match format_input_value(original) {
        text if text.is_empty() => "—".to_string(),
        text => text,
    };

    view! {
        <tr
            class="md-edit-row"
            class:md-edit-row-edited=move || cell.get().is_some()
            class:md-edit-row-selected=move || edits.edit_row.get() == Some(row)
        >
            <td>{date_label}</td>
            <td class="md-edit-original">{original_text}</td>
            <td>
                <input
                    id=input_id(row)
                    class="md-edit-input"
                    type="text"
                    inputmode="decimal"
                    autocomplete="off"
                    aria-label=input_label
                    prop:value=shown
                    on:focus=move |ev| {
                        let input: web_sys::HtmlInputElement = event_target(&ev);
                        input.select();
                        if edits.edit_row.get_untracked() != Some(row) {
                            edits.edit_row.set(Some(row));
                        }
                    }
                    on:blur=move |ev| commit_input(&event_target(&ev))
                    on:keydown=move |ev: leptos::ev::KeyboardEvent| {
                        if ev.is_composing() {
                            return; // IME candidate selection, not a commit
                        }
                        let input: web_sys::HtmlInputElement = event_target(&ev);
                        match ev.key().as_str() {
                            "Enter" => {
                                ev.prevent_default();
                                commit_input(&input);
                                focus_neighbor(row, if ev.shift_key() { -1 } else { 1 }, row_count);
                            }
                            "Escape" => {
                                input.set_value(&shown_untracked());
                                message.set(None);
                                let _ = input.blur();
                            }
                            _ => {}
                        }
                    }
                />
            </td>
            <td class="md-edit-col-delta">
                {move || match cell.get() {
                    None => String::new(),
                    Some(value) => delta_pct(original, value).map(format_pct).unwrap_or_else(|| "—".into()),
                }}
            </td>
            <td>
                <button
                    type="button"
                    class="md-btn text md-edit-restore"
                    aria-label=restore_label
                    title="Restore the original value"
                    disabled=move || cell.get().is_none()
                    on:click=move |_| edits.commit("Restore point", vec![CellChange { series, row, value: None }])
                >
                    "Restore"
                </button>
            </td>
        </tr>
    }
}
