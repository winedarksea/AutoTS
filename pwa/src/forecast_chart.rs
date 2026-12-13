//! Forecast chart assembly: history + displayed forecast (committed edits
//! plus any ramp preview), shifted bounds, feature glyphs and the edit
//! overlay, all over the shared `visible_series_links` mapping.

use serde_json::Value;

use crate::chart_features::{date_index_map, markers_for_series};
use crate::chart_scale::YScaleMode;
use crate::dates::infer_granularity;
use crate::forecast_edits::{
    displayed_bound_values, displayed_override, displayed_series_values, Overrides, PreviewLayer,
};
use crate::model::{ChartSeriesLink, WideData};
use crate::svg::{self, ChartOutput, FeatureKindSet, FeatureMarker};
use crate::svg_edit_overlay::{EditOverlay, EditOverlaySeries};

/// Everything the forecast chart draws from, borrowed for one render.
pub struct ForecastChartInputs<'a> {
    pub history: &'a WideData,
    pub forecast: &'a WideData,
    pub links: &'a [ChartSeriesLink],
    pub overrides: &'a Overrides,
    pub preview: Option<&'a PreviewLayer>,
    pub upper: Option<&'a WideData>,
    pub lower: Option<&'a WideData>,
    pub features: Option<&'a Value>,
    pub show_bands: bool,
    pub enabled: FeatureKindSet,
    pub zoom: Option<(usize, usize)>,
    pub scale_mode: YScaleMode,
    pub editor_open: bool,
    pub active_series: Option<usize>,
    pub selected_row: Option<usize>,
    pub rendered_px: f64,
}

/// Forecast chart over the shared series links. A history series without a
/// same-named forecast draws history only (no positional fallback).
pub fn forecast_chart_output(inputs: ForecastChartInputs<'_>) -> ChartOutput {
    let ForecastChartInputs {
        history,
        forecast,
        links,
        overrides,
        preview,
        ..
    } = inputs;
    struct DisplayedSeries {
        forecast: Vec<f64>,
        upper: Vec<f64>,
        lower: Vec<f64>,
    }
    let displayed: Vec<DisplayedSeries> = links
        .iter()
        .map(|link| match link.forecast_index {
            Some(fi) => DisplayedSeries {
                forecast: displayed_series_values(forecast, overrides, preview, fi),
                upper: inputs
                    .upper
                    .map(|b| displayed_bound_values(forecast, b, overrides, preview, fi))
                    .unwrap_or_default(),
                lower: inputs
                    .lower
                    .map(|b| displayed_bound_values(forecast, b, overrides, preview, fi))
                    .unwrap_or_default(),
            },
            None => DisplayedSeries {
                forecast: Vec::new(),
                upper: Vec::new(),
                lower: Vec::new(),
            },
        })
        .collect();
    let editable_count = links.iter().filter(|l| l.forecast_index.is_some()).count();
    let is_active = |link: &ChartSeriesLink| {
        link.forecast_index.is_some() && link.forecast_index == inputs.active_series
    };

    let series: Vec<svg::ChartSeries<'_>> = links
        .iter()
        .zip(&displayed)
        .map(|(link, shown)| svg::ChartSeries {
            h: &history.series[link.history_index].values,
            f: &shown.forecast,
            upper: (!shown.upper.is_empty()).then_some(shown.upper.as_slice()),
            lower: (!shown.lower.is_empty()).then_some(shown.lower.as_slice()),
            color_idx: link.history_index,
            emphasized: inputs.editor_open && editable_count > 1 && is_active(link),
        })
        .collect();
    let dmap = date_index_map(&history.datetime);
    let markers: Vec<Vec<FeatureMarker>> = links
        .iter()
        .map(|link| {
            let values = &history.series[link.history_index].values;
            inputs
                .features
                .map(|f| markers_for_series(f, &link.name, &dmap, values))
                .unwrap_or_default()
        })
        .collect();
    let overlay = EditOverlay {
        series: links
            .iter()
            .enumerate()
            .filter_map(|(position, link)| {
                let fi = link.forecast_index?;
                let originals = &forecast.series[fi].values;
                let edited: Vec<bool> = (0..originals.len())
                    .map(|row| displayed_override(overrides, preview, fi, row).is_some())
                    .collect();
                let active = is_active(link);
                (active || edited.contains(&true)).then(|| EditOverlaySeries {
                    chart_position: position,
                    color_idx: link.history_index,
                    originals: originals.clone(),
                    displayed: displayed[position].forecast.clone(),
                    edited,
                    active,
                })
            })
            .collect(),
        selected_row: inputs.selected_row.filter(|_| inputs.editor_open),
        rendered_width_px: inputs.rendered_px,
    };
    svg::line_chart_ex(
        &series,
        &history.datetime,
        &forecast.datetime,
        inputs.zoom,
        inputs.show_bands,
        &markers,
        inputs.enabled,
        infer_granularity(&forecast.datetime),
        inputs.scale_mode,
        Some(&overlay),
    )
}
