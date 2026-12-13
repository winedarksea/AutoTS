//! Joins detected-feature dates (from `get_detected_features`) onto a chart's
//! axis. Shared by both charts and their tooltips so glyphs and hover labels
//! always agree.

use std::collections::HashMap;

use serde_json::Value;

use crate::svg::{FeatureKind, FeatureMarker};

fn norm_date(s: &str) -> String {
    s.chars().take(10).collect()
}

/// Map normalized (YYYY-MM-DD) date -> first axis index, for feature matching.
pub fn date_index_map(dates: &[String]) -> HashMap<String, usize> {
    let mut m = HashMap::new();
    for (i, d) in dates.iter().enumerate() {
        m.entry(norm_date(d)).or_insert(i);
    }
    m
}

/// Build detected-feature markers for one series by joining its feature dates to
/// the axis. `feats` is the full `get_detected_features` response. Unmatched
/// dates (sub-daily/irregular axes, or outside the data) are silently dropped.
pub fn markers_for_series(
    feats: &Value,
    name: &str,
    dmap: &HashMap<String, usize>,
    values: &[f64],
) -> Vec<FeatureMarker> {
    let mut out = Vec::new();
    let Some(sobj) = feats
        .get("features")
        .and_then(|f| f.get("series"))
        .and_then(|s| s.get(name))
    else {
        return out;
    };
    for kind in FeatureKind::ALL {
        let Some(arr) = sobj.get(kind.json_key()).and_then(|v| v.as_array()) else {
            continue;
        };
        for item in arr {
            // holiday_dates are bare strings; others are {date, ...} objects.
            let date = item.as_str().map(|s| s.to_string()).or_else(|| {
                item.get("date")
                    .and_then(|d| d.as_str())
                    .map(|s| s.to_string())
            });
            if let Some(date) = date {
                if let Some(&idx) = dmap.get(&norm_date(&date)) {
                    let value = values.get(idx).copied().unwrap_or(f64::NAN);
                    out.push(FeatureMarker { idx, kind, value });
                }
            }
        }
    }
    out
}

/// Return each detected feature kind once for the selected series at one axis
/// position. This uses the same marker join as the chart, so hover labels cannot
/// disagree with late-arriving feature markers.
pub fn feature_kinds_at_index(
    feats: &Value,
    selected_series: &[&crate::model::SeriesData],
    dates: &[String],
    idx: usize,
) -> Vec<FeatureKind> {
    let date_indices = date_index_map(dates);
    FeatureKind::ALL
        .into_iter()
        .filter(|kind| {
            selected_series.iter().any(|series| {
                markers_for_series(feats, &series.name, &date_indices, &series.values)
                    .iter()
                    .any(|marker| {
                        marker.idx == idx && marker.kind == *kind && marker.value.is_finite()
                    })
            })
        })
        .collect()
}
