mod app;
mod axis_tick_labels;
mod cache_view;
mod chart_scale;
mod client;
mod dates;
mod job;
mod model;
mod status_view;
mod storage;
mod svg;
mod theme;
mod y_scale_control;
mod y_scale_start;

use leptos::*;

fn main() {
    console_error_panic_hook::set_once();
    mount_to_body(app::App);
}
