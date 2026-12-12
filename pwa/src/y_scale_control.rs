//! Linear / Log / Independent y-scale selector shared by both charts.

use leptos::*;

use crate::chart_scale::YScaleMode;

/// Three-segment pill driving the shared `mode` signal. `independent_available`
/// is false with fewer than two series visible; the chart then renders as
/// Linear, so the Linear segment is shown active to match what is drawn.
pub fn y_scale_control(
    mode: RwSignal<YScaleMode>,
    independent_available: Signal<bool>,
) -> impl IntoView {
    let shown_mode = move || match mode.get() {
        YScaleMode::Independent if !independent_available.get() => YScaleMode::Linear,
        m => m,
    };
    let segments = YScaleMode::ALL
        .into_iter()
        .map(|option| {
            let is_independent = option == YScaleMode::Independent;
            let title = is_independent
                .then_some("Each series uses its own range. Compare shapes, not levels.");
            view! {
                <button
                    type="button"
                    class="md-segmented-item"
                    class:active=move || shown_mode() == option
                    aria-pressed=move || (shown_mode() == option).to_string()
                    disabled=move || is_independent && !independent_available.get()
                    title=title
                    on:click=move |_| mode.set(option)
                >
                    {option.label()}
                </button>
            }
        })
        .collect_view();
    view! {
        <div class="md-segmented" role="group" aria-label="Y-axis scale">
            {segments}
        </div>
    }
}
