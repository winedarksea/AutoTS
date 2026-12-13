//! Chart overlay that shows *where* the forecast was edited: a dashed "ghost"
//! of the original forecast over each edited run, plus per-point markers on
//! the active series when they are sparse enough to read.
//!
//! Drawn by `svg::line_chart_ex` with its own x/y mapping, so it follows the
//! zoom window and the Linear / Log / Independent scales.

use crate::svg::VB_W;

/// Rendered spacing (CSS px) between neighbouring points below which a long
/// edited run gets no per-point markers: they would merge into a smear.
const MARKER_MIN_SPACING_PX: f64 = 10.0;
/// Runs this short always get markers, so an isolated edit on a dense chart
/// stays visible.
const ALWAYS_MARKED_RUN_LEN: usize = 2;
/// Past this many markers the ghost line alone carries the information.
const MAX_MARKERS: usize = 60;

/// Edit state of one visible forecast series, in forecast-row coordinates.
pub struct EditOverlaySeries {
    /// Index into the chart's series list (selects its y scale).
    pub chart_position: usize,
    pub color_idx: usize,
    pub originals: Vec<f64>,
    pub displayed: Vec<f64>,
    /// True where a committed or previewed override is in effect.
    pub edited: Vec<bool>,
    /// The series open in the editor: bronze ghost, markers, selection ring.
    pub active: bool,
}

pub struct EditOverlay {
    pub series: Vec<EditOverlaySeries>,
    /// Forecast row selected in the editor (ringed on the active series).
    pub selected_row: Option<usize>,
    /// Rendered chart width in CSS px; density is judged in screen pixels.
    pub rendered_width_px: f64,
}

impl EditOverlay {
    /// Original values of edited, in-window points for one chart position, so
    /// a large edit cannot push its ghost outside the y range.
    pub fn originals_for_scale(
        &self,
        chart_position: usize,
        row_in_window: impl Fn(usize) -> bool,
    ) -> Vec<f64> {
        self.series
            .iter()
            .filter(|series| series.chart_position == chart_position)
            .flat_map(|series| {
                series
                    .edited
                    .iter()
                    .enumerate()
                    .filter(|(row, &edited)| edited && row_in_window(*row))
                    .filter_map(|(row, _)| series.originals.get(row).copied())
            })
            .collect()
    }
}

/// Maximal runs of consecutive edited rows, as inclusive (start, end).
pub fn edited_runs(edited: &[bool]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut start = None;
    for (row, &is_edited) in edited.iter().enumerate() {
        match (is_edited, start) {
            (true, None) => start = Some(row),
            (false, Some(s)) => {
                runs.push((s, row - 1));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        runs.push((s, edited.len() - 1));
    }
    runs
}

/// Rows that get point markers under the density rule (empty past the cap).
pub fn marker_rows(edited: &[bool], spacing_px: f64) -> Vec<usize> {
    let rows: Vec<usize> = edited_runs(edited)
        .into_iter()
        .filter(|(start, end)| {
            end - start < ALWAYS_MARKED_RUN_LEN || spacing_px >= MARKER_MIN_SPACING_PX
        })
        .flat_map(|(start, end)| start..=end)
        .collect();
    if rows.len() > MAX_MARKERS {
        Vec::new()
    } else {
        rows
    }
}

fn value_at(values: &[f64], row: usize) -> f64 {
    values.get(row).copied().unwrap_or(f64::NAN)
}

/// Polyline through `(x, y)` points, breaking the pen at `None`.
fn broken_path(points: impl Iterator<Item = Option<(f64, f64)>>) -> String {
    let mut path = String::new();
    let mut pen_down = false;
    for point in points {
        match point {
            Some((x, y)) => {
                path.push_str(&format!(
                    " {}{x:.1} {y:.1}",
                    if pen_down { "L" } else { "M" }
                ));
                pen_down = true;
            }
            None => pen_down = false,
        }
    }
    path
}

/// SVG fragment for the overlay. `x_of_row` maps a forecast row to viewBox x
/// (`None` outside the zoom window); `y_of` maps (chart position, value) to y.
pub fn render_edit_overlay(
    overlay: &EditOverlay,
    xstep_viewbox: f64,
    x_of_row: &dyn Fn(usize) -> Option<f64>,
    y_of: &dyn Fn(usize, f64) -> f64,
) -> String {
    let mut svg = String::new();
    let point = |position: usize, row: usize, value: f64| -> Option<(f64, f64)> {
        let x = x_of_row(row)?;
        value.is_finite().then(|| (x, y_of(position, value)))
    };

    // Ghost lines: inactive series first so the active one draws on top.
    let mut ordered: Vec<&EditOverlaySeries> = overlay.series.iter().collect();
    ordered.sort_by_key(|series| series.active);
    for series in &ordered {
        let last_row = series.originals.len().saturating_sub(1);
        for (start, end) in edited_runs(&series.edited) {
            // One point past each end rejoins the (unedited) forecast line, so
            // a single isolated edit reads as a notch even on a dense chart.
            let rows = start.saturating_sub(1)..=(end + 1).min(last_row);
            let path =
                broken_path(rows.map(|row| {
                    point(series.chart_position, row, value_at(&series.originals, row))
                }));
            if path.is_empty() {
                continue;
            }
            let style = if series.active {
                "stroke=\"var(--md-tertiary)\" stroke-width=\"1.5\" stroke-opacity=\"0.95\""
                    .to_string()
            } else {
                format!(
                    "stroke=\"var(--viz-s{})\" stroke-width=\"1.25\" stroke-opacity=\"0.45\"",
                    series.color_idx % 7
                )
            };
            svg.push_str(&format!(
                "<path class=\"edit-ghost\" d=\"{path}\" fill=\"none\" {style} \
                 stroke-dasharray=\"3 3\" stroke-linecap=\"round\"/>"
            ));
        }
    }

    let Some(active) = overlay.series.iter().find(|series| series.active) else {
        return svg;
    };
    let width = if overlay.rendered_width_px > 0.0 {
        overlay.rendered_width_px
    } else {
        VB_W
    };
    let spacing_px = xstep_viewbox * width / VB_W;
    let in_window: Vec<bool> = (0..active.edited.len())
        .map(|row| active.edited[row] && x_of_row(row).is_some())
        .collect();
    for row in marker_rows(&in_window, spacing_px) {
        let (Some((x, y_new)), Some((_, y_orig))) = (
            point(active.chart_position, row, value_at(&active.displayed, row)),
            point(active.chart_position, row, value_at(&active.originals, row)),
        ) else {
            continue;
        };
        let r = 4.0;
        svg.push_str(&format!(
            "<line class=\"edit-connector\" x1=\"{x:.1}\" y1=\"{y_orig:.1}\" x2=\"{x:.1}\" \
             y2=\"{y_new:.1}\" stroke=\"var(--md-tertiary)\" stroke-width=\"1\" \
             stroke-dasharray=\"2 2\"/>\
             <circle class=\"edit-original\" cx=\"{x:.1}\" cy=\"{y_orig:.1}\" r=\"3\" \
             fill=\"var(--md-surface)\" stroke=\"var(--md-tertiary)\" stroke-width=\"1.25\"/>\
             <path class=\"edit-marker\" d=\"M{x:.1} {:.1} L{:.1} {y_new:.1} L{x:.1} {:.1} \
             L{:.1} {y_new:.1} Z\" fill=\"var(--md-tertiary)\" stroke=\"var(--md-surface)\" \
             stroke-width=\"1\"/>",
            y_new - r,
            x + r,
            y_new + r,
            x - r,
        ));
    }

    if let Some((x, y)) = overlay
        .selected_row
        .and_then(|row| point(active.chart_position, row, *active.displayed.get(row)?))
    {
        svg.push_str(&format!(
            "<circle class=\"edit-selected\" cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"7\" fill=\"none\" \
             stroke=\"var(--md-primary)\" stroke-width=\"2\"/>"
        ));
    }
    svg
}

#[cfg(test)]
mod tests {
    use super::*;

    fn series(edited: Vec<bool>) -> EditOverlaySeries {
        let n = edited.len();
        EditOverlaySeries {
            chart_position: 0,
            color_idx: 0,
            originals: vec![100.0; n],
            displayed: edited
                .iter()
                .map(|&e| if e { 150.0 } else { 100.0 })
                .collect(),
            edited,
            active: true,
        }
    }

    fn render(overlay: &EditOverlay, n: usize) -> String {
        // A 365-point window over the 856-unit plot: ~2.3 viewBox units apart.
        let xstep = 856.0 / (n as f64 - 1.0);
        render_edit_overlay(
            overlay,
            xstep,
            &|row| Some(48.0 + row as f64 * xstep),
            &|_, v| 300.0 - v,
        )
    }

    #[test]
    fn runs_are_maximal_and_inclusive() {
        assert_eq!(
            edited_runs(&[true, true, false, true, false, false, true]),
            vec![(0, 1), (3, 3), (6, 6)]
        );
        assert!(edited_runs(&[false, false]).is_empty());
    }

    #[test]
    fn isolated_edit_on_dense_chart_gets_a_marker_and_a_ghost_notch() {
        let mut edited = vec![false; 365];
        edited[200] = true;
        let overlay = EditOverlay {
            series: vec![series(edited)],
            selected_row: None,
            rendered_width_px: 390.0,
        };
        let svg = render(&overlay, 365);
        assert_eq!(svg.matches("class=\"edit-marker\"").count(), 1);
        assert_eq!(svg.matches("class=\"edit-original\"").count(), 1);
        // Ghost spans rows 199..=201 (rejoins the line both sides).
        let ghost = svg.split("class=\"edit-ghost\" d=\"").nth(1).unwrap();
        let ghost = ghost.split('"').next().unwrap();
        assert_eq!(ghost.matches('L').count(), 2, "{ghost}");
    }

    #[test]
    fn long_ramp_on_dense_chart_keeps_only_the_ghost() {
        let overlay = EditOverlay {
            series: vec![series(vec![true; 365])],
            selected_row: None,
            rendered_width_px: 920.0,
        };
        let svg = render(&overlay, 365);
        assert!(svg.contains("edit-ghost"));
        assert!(!svg.contains("edit-marker"));
    }

    #[test]
    fn sparse_runs_are_marked_and_the_cap_drops_all_markers() {
        let edited = vec![true; 30];
        assert_eq!(marker_rows(&edited, 12.0).len(), 30);
        assert!(marker_rows(&edited, 4.0).is_empty());
        // 70 isolated edits: every run qualifies, but the cap drops them all.
        let scattered: Vec<bool> = (0..140).map(|row| row % 2 == 0).collect();
        assert!(marker_rows(&scattered, 1.0).is_empty());
        let three: Vec<bool> = (0..365).map(|row| matches!(row, 10 | 100 | 300)).collect();
        assert_eq!(marker_rows(&three, 1.0), vec![10, 100, 300]);
    }

    #[test]
    fn inactive_series_draw_a_faint_ghost_in_their_own_color_without_markers() {
        let mut other = series(vec![false, true, false]);
        other.active = false;
        other.color_idx = 3;
        let overlay = EditOverlay {
            series: vec![other],
            selected_row: Some(1),
            rendered_width_px: 920.0,
        };
        let svg = render(&overlay, 3);
        assert!(svg.contains("var(--viz-s3)"));
        assert!(!svg.contains("edit-marker"));
        assert!(!svg.contains("edit-selected"));
    }

    #[test]
    fn selected_row_is_ringed_on_the_active_series() {
        let overlay = EditOverlay {
            series: vec![series(vec![false; 5])],
            selected_row: Some(2),
            rendered_width_px: 920.0,
        };
        assert!(render(&overlay, 5).contains("edit-selected"));
    }

    #[test]
    fn scale_values_include_only_edited_in_window_originals() {
        let mut s = series(vec![true, false, true]);
        s.originals = vec![1.0, 2.0, 3.0];
        let overlay = EditOverlay {
            series: vec![s],
            selected_row: None,
            rendered_width_px: 920.0,
        };
        assert_eq!(overlay.originals_for_scale(0, |row| row < 2), vec![1.0]);
        assert!(overlay.originals_for_scale(1, |_| true).is_empty());
    }
}
