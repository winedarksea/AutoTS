mod app;
mod axis_tick_labels;
mod cache_view;
mod chart_features;
mod chart_scale;
mod client;
mod dates;
mod forecast_chart;
mod forecast_edit_state;
mod forecast_editor;
mod forecast_edits;
mod forecast_point_input;
mod forecast_point_table;
mod forecast_ramp;
mod forecast_ramp_panel;
mod job;
mod model;
mod status_view;
mod storage;
mod svg;
mod svg_edit_overlay;
mod theme;
mod y_scale_control;
mod y_scale_start;

use leptos::*;

fn main() {
    console_error_panic_hook::set_once();
    mount_to_body(app::App);
}
