//! Percent-ramp mode: date range + start/end % + scope, a live summary, and
//! Apply / Restore range / Cancel. The chart previews the draft through
//! `ForecastEditState::preview`; nothing is saved until Apply.

use leptos::*;

use crate::dates::{fmt_date, infer_granularity};
use crate::forecast_edit_state::{ForecastEditState, RampDraft, RampScope};
use crate::forecast_edits::restore_range_changes;
use crate::forecast_ramp::{ramp_summary_lines, PercentRamp};

fn scope_value(scope: RampScope) -> &'static str {
    match scope {
        RampScope::This => "this",
        RampScope::Visible => "visible",
        RampScope::All => "all",
    }
}

fn scope_from_value(value: &str) -> RampScope {
    match value {
        "visible" => RampScope::Visible,
        "all" => RampScope::All,
        _ => RampScope::This,
    }
}

fn update_draft(edits: ForecastEditState, change: impl FnOnce(&mut RampDraft)) {
    edits.ramp_draft.update(change);
}

pub fn forecast_ramp_panel(edits: ForecastEditState) -> impl IntoView {
    // Static per forecast: date labels for the two range selects.
    let date_labels = move || {
        edits.forecast.with(|fc| {
            fc.as_ref()
                .map(|fc| {
                    let granularity = infer_granularity(&fc.datetime);
                    fc.datetime
                        .iter()
                        .map(|d| fmt_date(d, granularity))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
        })
    };
    let row_count = move || {
        edits
            .forecast
            .with(|fc| fc.as_ref().map_or(0, |fc| fc.datetime.len()))
    };
    let total_series = move || {
        edits
            .forecast
            .with(|fc| fc.as_ref().map_or(0, |fc| fc.series.len()))
    };
    let visible_count = move || edits.visible_forecast_series().len();
    let end_row = move || edits.ramp_draft.with(|d| d.end_row_for(row_count()));
    let single_row = move || edits.ramp_draft.with(|d| d.start_row) == end_row();

    // Hidden series in scope are changed by Apply but not previewed.
    let hidden_included = move || match edits.ramp_draft.with(|d| d.scope) {
        RampScope::All => total_series().saturating_sub(visible_count()),
        _ => 0,
    };
    let scope_series = move || -> Vec<usize> {
        match edits.ramp_draft.with(|d| d.scope) {
            RampScope::This => edits.edit_series.get().into_iter().collect(),
            RampScope::Visible => edits.visible_forecast_series(),
            RampScope::All => (0..total_series()).collect(),
        }
    };
    let range_error = move || {
        let start = edits.ramp_draft.with(|d| d.start_row);
        PercentRamp::validate_range(start, end_row(), row_count()).err()
    };
    let restore_changes = move || {
        if range_error().is_some() {
            return Vec::new();
        }
        let start = edits.ramp_draft.with(|d| d.start_row);
        let series = scope_series();
        edits
            .overrides
            .with(|ovr| restore_range_changes(ovr, start..=end_row(), &series))
    };

    let apply = move |_| {
        let Some(Ok(plan)) = edits.ramp_plan.get_untracked() else {
            return;
        };
        edits.commit("Percent ramp", plan.changes);
        edits.cancel_ramp();
    };
    let restore_range = move |_| edits.commit("Restore range", restore_changes());

    let range_select = move |is_start: bool| {
        let options = date_labels()
            .into_iter()
            .enumerate()
            .map(|(row, label)| view! { <option value=row.to_string()>{label}</option> })
            .collect_view();
        view! {
            <select
                prop:value=move || {
                    if is_start { edits.ramp_draft.with(|d| d.start_row) } else { end_row() }.to_string()
                }
                on:change=move |ev| {
                    if let Ok(row) = event_target_value(&ev).parse::<usize>() {
                        update_draft(edits, |d| if is_start { d.start_row = row } else { d.end_row = Some(row) });
                    }
                }
            >
                {options}
            </select>
        }
    };

    view! {
        <div class="md-edit-ramp">
            <label class="md-edit-inline-field">
                <span class="md-label">"Start date"</span>
                {range_select(true)}
            </label>
            <label class="md-edit-inline-field">
                <span class="md-label">"End date"</span>
                {range_select(false)}
            </label>
            <label class="md-edit-inline-field">
                <span class="md-label">"Start % change"</span>
                <input type="text" inputmode="decimal" placeholder="+5" autocomplete="off"
                    prop:value=move || edits.ramp_draft.with(|d| d.start_pct.clone())
                    on:input=move |ev| {
                        let text = event_target_value(&ev);
                        update_draft(edits, |d| d.start_pct = text);
                    } />
            </label>
            <label class="md-edit-inline-field">
                <span class="md-label">"End % change"</span>
                <input type="text" inputmode="decimal" placeholder="+20" autocomplete="off"
                    disabled=single_row
                    title=move || single_row().then_some("A one-date range uses the start %")
                    prop:value=move || edits.ramp_draft.with(|d| d.end_pct.clone())
                    on:input=move |ev| {
                        let text = event_target_value(&ev);
                        update_draft(edits, |d| d.end_pct = text);
                    } />
            </label>
            <label class="md-edit-inline-field">
                <span class="md-label">"Apply to"</span>
                <select
                    prop:value=move || scope_value(edits.ramp_draft.with(|d| d.scope))
                    on:change=move |ev| {
                        let scope = scope_from_value(&event_target_value(&ev));
                        update_draft(edits, |d| d.scope = scope);
                    }
                >
                    <option value="this" disabled=move || visible_count() == 0>"This series"</option>
                    <option value="visible" disabled=move || visible_count() == 0>
                        {move || format!("Visible series ({})", visible_count())}
                    </option>
                    <option value="all">
                        {move || {
                            let hidden = total_series().saturating_sub(visible_count());
                            if hidden > 0 {
                                format!("All series ({}, including {hidden} hidden)", total_series())
                            } else {
                                format!("All series ({})", total_series())
                            }
                        }}
                    </option>
                </select>
            </label>
        </div>

        <div class="md-edit-summary" aria-live="polite">
            {move || edits.ramp_plan.with(|plan| match plan {
                None => view! {
                    <p class="muted">"Enter a start and end % to preview the ramp on the chart."</p>
                }.into_view(),
                Some(Err(message)) => view! { <p class="md-edit-error">{message.clone()}</p> }.into_view(),
                Some(Ok(plan)) => {
                    let ramp = edits.ramp_draft.with(|d| d.resolve(row_count()))
                        .and_then(Result::ok);
                    let Some(ramp) = ramp else { return ().into_view() };
                    let (headline, details) = ramp_summary_lines(&ramp, &plan.summary, hidden_included());
                    view! {
                        <p class="md-edit-summary-head">{headline}</p>
                        <p class="muted">{details}</p>
                    }.into_view()
                }
            })}
            {move || (edits.ramp_plan.with(Option::is_none)).then(range_error).flatten()
                .map(|message| view! { <p class="md-edit-error">{message}</p> })}
        </div>

        <div class="md-btn-row">
            <button type="button" class="md-btn filled"
                disabled=move || !edits.ramp_plan.with(|plan| matches!(plan, Some(Ok(_))))
                on:click=apply>
                "Apply ramp"
            </button>
            <button type="button" class="md-btn tonal"
                disabled=move || restore_changes().is_empty()
                title="Clear edits in this date range and scope"
                on:click=restore_range>
                "Restore range"
            </button>
            <button type="button" class="md-btn text" on:click=move |_| edits.cancel_ramp()>
                "Cancel"
            </button>
        </div>
    }
}
