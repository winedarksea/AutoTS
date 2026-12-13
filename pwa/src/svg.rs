//! Minimal dependency-free SVG line chart.
//!
//! Rendered as an inline SVG string. Every chart is paired with an accessible
//! DOM table elsewhere, so the SVG is decorative (aria-hidden) — screen readers
//! and LLMs read the structured table instead.
//!
//! Interaction (hover tooltip, crosshair, drag-to-zoom) is NOT baked into the
//! SVG: the host (`app.rs`) overlays signal-driven elements and hit-tests the
//! cursor through the [`ChartGeom`] returned alongside the SVG string, so the
//! SVG can stay a static string injected via `inner_html`.

use crate::chart_scale::{
    finite_min_max, finite_min_max_with_smallest_nonzero, YScale, YScaleMode,
};
use crate::dates::{fmt_tick, spans_calendar_years, Granularity};
use crate::svg_edit_overlay::{render_edit_overlay, EditOverlay};

pub const VB_W: f64 = 920.0;
pub const VB_H: f64 = 340.0;
const W: f64 = VB_W;
const H: f64 = VB_H;
const PAD_L: f64 = 48.0;
const PAD_R: f64 = 16.0;
const PAD_T: f64 = 16.0;
const PAD_B: f64 = 38.0; // extra room for x-axis date labels

/// One line to draw: history portion (solid) + optional forecast portion (dashed),
/// optional uncertainty band — all in the same palette color. `color_idx` maps to
/// `--viz-s{n}` (wraps at 7). History and forecast slices align to a shared axis:
/// history occupies absolute indices `0..H`, forecast `H..H+F`.
pub struct ChartSeries<'a> {
    pub h: &'a [f64],
    pub f: &'a [f64],
    pub upper: Option<&'a [f64]>,
    pub lower: Option<&'a [f64]>,
    pub color_idx: usize,
    /// Draw the forecast portion heavier (the series open in the editor).
    pub emphasized: bool,
}

impl ChartSeries<'_> {
    fn color(&self) -> String {
        format!("var(--viz-s{})", self.color_idx % 7)
    }
}

/// A detected-feature glyph to draw at one data point. `idx` is an absolute
/// (history) axis index; `value` is the series value there.
#[derive(Clone, Copy)]
pub struct FeatureMarker {
    pub idx: usize,
    pub kind: FeatureKind,
    pub value: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FeatureKind {
    Anomaly,
    LevelShift,
    Changepoint,
    Holiday,
}

impl FeatureKind {
    pub const ALL: [FeatureKind; 4] = [
        FeatureKind::Anomaly,
        FeatureKind::LevelShift,
        FeatureKind::Changepoint,
        FeatureKind::Holiday,
    ];

    pub fn index(self) -> usize {
        match self {
            FeatureKind::Anomaly => 0,
            FeatureKind::LevelShift => 1,
            FeatureKind::Changepoint => 2,
            FeatureKind::Holiday => 3,
        }
    }

    /// JSON key in `features["series"][name]` (the per-feature date lists).
    pub fn json_key(self) -> &'static str {
        match self {
            FeatureKind::Anomaly => "anomalies",
            FeatureKind::LevelShift => "level_shifts",
            FeatureKind::Changepoint => "trend_changepoints",
            FeatureKind::Holiday => "holiday_dates",
        }
    }

    /// Key in the `detection_counts` summary (note: holidays differs from json_key).
    pub fn count_key(self) -> &'static str {
        match self {
            FeatureKind::Anomaly => "anomalies",
            FeatureKind::LevelShift => "level_shifts",
            FeatureKind::Changepoint => "trend_changepoints",
            FeatureKind::Holiday => "holidays",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            FeatureKind::Anomaly => "anomalies",
            FeatureKind::LevelShift => "level shifts",
            FeatureKind::Changepoint => "trend changes",
            FeatureKind::Holiday => "holidays",
        }
    }

    pub fn tooltip_label(self) -> &'static str {
        match self {
            FeatureKind::Anomaly => "ANOMALY",
            FeatureKind::LevelShift => "LEVEL SHIFT",
            FeatureKind::Changepoint => "TREND CHANGE",
            FeatureKind::Holiday => "HOLIDAY",
        }
    }

    /// Fixed per-kind color so the marker type is legible across series.
    fn color(self) -> &'static str {
        match self {
            FeatureKind::Anomaly => "var(--md-error)",
            FeatureKind::LevelShift => "var(--md-tertiary)",
            FeatureKind::Changepoint => "var(--md-secondary)",
            FeatureKind::Holiday => "var(--md-primary)",
        }
    }
}

/// Which feature kinds are currently shown (one bool per [`FeatureKind`]).
#[derive(Clone, Copy)]
pub struct FeatureKindSet(pub [bool; 4]);

impl FeatureKindSet {
    #[allow(dead_code)] // used by tests; the app now defaults to `all()`
    pub fn none() -> Self {
        FeatureKindSet([false; 4])
    }
    pub fn all() -> Self {
        FeatureKindSet([true; 4])
    }
    pub fn get(self, k: FeatureKind) -> bool {
        self.0[k.index()]
    }
    pub fn with_toggled(mut self, k: FeatureKind) -> Self {
        self.0[k.index()] = !self.0[k.index()];
        self
    }
}

/// Geometry of a rendered chart, shared between drawing and pointer hit-testing.
/// Coordinates are in the fixed 920×340 viewBox; `base_idx` is the absolute axis
/// index of local position 0 (non-zero when zoomed).
#[derive(Clone, Copy)]
pub struct ChartGeom {
    pub base_idx: usize,
    pub n_local: usize,
    pub xstep: f64,
}

impl ChartGeom {
    pub fn vbx_of_abs(&self, abs: usize) -> f64 {
        PAD_L + (abs as f64 - self.base_idx as f64) * self.xstep
    }
    /// Nearest absolute data index for a viewBox-space x coordinate.
    pub fn index_at_vbx(&self, vbx: f64) -> usize {
        if self.n_local == 0 {
            return self.base_idx;
        }
        let local = ((vbx - PAD_L) / self.xstep).round();
        let local = local.clamp(0.0, (self.n_local - 1) as f64) as usize;
        self.base_idx + local
    }
}

pub struct ChartOutput {
    pub svg: String,
    pub geom: ChartGeom,
}

/// Plot-height of the drawable area in viewBox units.
fn plot_h() -> f64 {
    H - PAD_T - PAD_B
}

/// Clearance kept between the data extremes and the top/bottom gridlines:
/// marker radius (4) + its stroke + half the line width, so a glyph on a peak
/// never sits on the frame line or its label.
const EDGE_CLEARANCE_PX: f64 = 8.0;

/// A y-scale placed in the plot. Log and Independent scales end exactly at
/// the data extremes, so they are drawn `inset_px` in from the frame; the
/// shared Linear scale already rounds its bounds outward past the data
/// (see `YScale::linear_nice`) and uses no inset.
#[derive(Clone, Copy)]
struct YPlacement {
    scale: YScale,
    inset_px: f64,
}

impl YPlacement {
    fn y_of_fraction(&self, frac: f64) -> f64 {
        PAD_T + self.inset_px + (plot_h() - 2.0 * self.inset_px) * (1.0 - frac)
    }
    fn y_of(&self, v: f64) -> f64 {
        self.y_of_fraction(self.scale.fraction_of_height(v))
    }
}

/// Compact numeric label that fits in the y-axis gutter / tooltip box.
pub fn fmt_value(v: f64) -> String {
    let abs = v.abs();
    if abs >= 1_000_000.0 {
        format!("{:.2}M", v / 1_000_000.0)
    } else if abs >= 10_000.0 {
        format!("{:.0}", v)
    } else if abs >= 1_000.0 {
        format!("{:.1}", v)
    } else if abs >= 10.0 {
        format!("{:.2}", v)
    } else {
        format!("{:.4}", v)
    }
}

/// Max local-x distance between consecutive finite points that we bridge with a
/// connecting line (≈ up to 3 missing points). Larger gaps break the pen so a
/// genuinely-absent stretch isn't drawn as a misleading flat segment.
const MAX_GAP_BRIDGE: f64 = 4.0;

/// Build an SVG path "M…L…" from (local-x-index, value) points. Short runs of
/// non-finite values are bridged with a connecting line (so the line doesn't
/// fragment when zoomed); gaps wider than [`MAX_GAP_BRIDGE`] break the pen.
fn path_from(points: &[(f64, f64)], xstep: f64, place: &YPlacement) -> String {
    let mut d = String::new();
    let mut prev_lx: Option<f64> = None;
    for &(lx, v) in points {
        if !v.is_finite() {
            continue; // skip missing data; decide below whether to bridge it
        }
        let x = PAD_L + lx * xstep;
        let y = place.y_of(v);
        let bridge = matches!(prev_lx, Some(p) if lx - p <= MAX_GAP_BRIDGE);
        if bridge {
            d.push_str(&format!(" L{x:.1} {y:.1}"));
        } else {
            d.push_str(&format!(" M{x:.1} {y:.1}"));
        }
        prev_lx = Some(lx);
    }
    d
}

/// Filled uncertainty-band polygon between `upper` and `lower` over the same
/// local-x points (forward along upper, back along lower). Only emitted over the
/// maximal contiguous finite run.
fn band_path(
    points_upper: &[(f64, f64)],
    points_lower: &[(f64, f64)],
    xstep: f64,
    place: &YPlacement,
) -> String {
    // Collect the contiguous prefix where both bounds are finite.
    let mut up = Vec::new();
    let mut lo = Vec::new();
    for (&(lx, u), &(_, l)) in points_upper.iter().zip(points_lower.iter()) {
        if u.is_finite() && l.is_finite() {
            up.push((lx, u));
            lo.push((lx, l));
        } else if !up.is_empty() {
            break;
        }
    }
    if up.len() < 2 {
        return String::new();
    }
    let mut d = String::new();
    for (i, &(lx, u)) in up.iter().enumerate() {
        let x = PAD_L + lx * xstep;
        let y = place.y_of(u);
        d.push_str(&format!("{}{x:.1} {y:.1}", if i == 0 { "M" } else { " L" }));
    }
    for &(lx, l) in lo.iter().rev() {
        let x = PAD_L + lx * xstep;
        let y = place.y_of(l);
        d.push_str(&format!(" L{x:.1} {y:.1}"));
    }
    d.push_str(" Z");
    d
}

/// A glyph marking one detected feature at viewBox (x, y).
fn marker_shape(kind: FeatureKind, x: f64, y: f64) -> String {
    let c = kind.color();
    let r = 4.0;
    let stroke = "stroke=\"var(--md-surface)\" stroke-width=\"1\"";
    match kind {
        FeatureKind::Anomaly => format!(
            "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" \
             fill=\"{c}\" {stroke}/>",
            x - r,
            y - r,
            r * 2.0,
            r * 2.0
        ),
        FeatureKind::LevelShift => format!(
            "<path d=\"M{x:.1} {:.1} L{:.1} {:.1} L{:.1} {:.1} Z\" fill=\"{c}\" {stroke}/>",
            y - r,
            x + r,
            y + r,
            x - r,
            y + r
        ),
        FeatureKind::Changepoint => format!(
            "<path d=\"M{x:.1} {:.1} L{:.1} {y:.1} L{x:.1} {:.1} L{:.1} {y:.1} Z\" \
             fill=\"{c}\" {stroke}/>",
            y - r,
            x + r,
            y + r,
            x - r
        ),
        FeatureKind::Holiday => {
            format!("<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"{r:.1}\" fill=\"{c}\" {stroke}/>")
        }
    }
}

/// A standalone 14×14 SVG of one feature kind's glyph, for the interactive legend.
pub fn legend_glyph(kind: FeatureKind) -> String {
    format!(
        "<svg viewBox=\"0 0 14 14\" width=\"13\" height=\"13\" \
         xmlns=\"http://www.w3.org/2000/svg\" aria-hidden=\"true\">{}</svg>",
        marker_shape(kind, 7.0, 7.0)
    )
}

/// Build an SVG for one or more series sharing a common date axis.
///
/// - `view_range` (absolute, inclusive) zooms to a window; `None` = full fit.
/// - History portions are solid lines; forecast portions dashed — same color.
/// - `show_bands` fills the upper/lower uncertainty band behind the lines.
/// - `markers` (per visible series, same order as `series`) draws detected-feature
///   glyphs for the kinds enabled in `enabled`.
/// - `y_scale_mode`: Linear / Log share one axis over everything visible;
///   Independent stretches each series to its own visible range (with 2+
///   series; a single series renders as Linear since the two are identical).
/// - `edit_overlay` draws ghosts/markers for edited forecast points; their
///   original values join the y range so a ghost is never clipped.
#[allow(clippy::too_many_arguments)]
pub fn line_chart_ex(
    series: &[ChartSeries<'_>],
    history_dates: &[String],
    forecast_dates: &[String],
    view_range: Option<(usize, usize)>,
    show_bands: bool,
    markers: &[Vec<FeatureMarker>],
    enabled: FeatureKindSet,
    gran: Granularity,
    y_scale_mode: YScaleMode,
    edit_overlay: Option<&EditOverlay>,
) -> ChartOutput {
    let empty_geom = ChartGeom {
        base_idx: 0,
        n_local: 0,
        xstep: 0.0,
    };
    if series.is_empty() {
        return ChartOutput {
            svg: String::new(),
            geom: empty_geom,
        };
    }

    let n_history = series.iter().map(|s| s.h.len()).max().unwrap_or(0);
    let n_forecast = series.iter().map(|s| s.f.len()).max().unwrap_or(0);
    let n_full = n_history + n_forecast;
    if n_full == 0 {
        return ChartOutput {
            svg: String::new(),
            geom: empty_geom,
        };
    }

    // Resolve the visible absolute window [a, b].
    let (a, b) = view_range
        .map(|(s, e)| (s.min(n_full - 1), e.min(n_full - 1)))
        .map(|(s, e)| if s <= e { (s, e) } else { (e, s) })
        .unwrap_or((0, n_full - 1));
    let n_local = b - a + 1;

    // Per-series windowed point lists (local-x, value).
    struct Win {
        hist: Vec<(f64, f64)>,
        fc: Vec<(f64, f64)>,
        up: Vec<(f64, f64)>,
        lo: Vec<(f64, f64)>,
        color: String,
        emphasized: bool,
        ghost_originals: Vec<f64>,
    }
    let mut wins: Vec<Win> = Vec::with_capacity(series.len());
    for (position, s) in series.iter().enumerate() {
        let mut hist = Vec::new();
        for i in a..=b.min(n_history.saturating_sub(1)) {
            if i < n_history && i < s.h.len() {
                hist.push(((i - a) as f64, s.h[i]));
            }
        }
        let mut fc = Vec::new();
        let mut up = Vec::new();
        let mut lo = Vec::new();
        if n_forecast > 0 && b >= n_history {
            // connector from the last history point if the boundary is in view
            if n_history > 0 && a < n_history {
                if let Some(&hv) = s.h.get(n_history - 1) {
                    fc.push(((n_history - 1 - a) as f64, hv));
                }
            }
            let j_lo = a.saturating_sub(n_history);
            let j_hi = b - n_history;
            for j in j_lo..=j_hi {
                let lx = (n_history + j - a) as f64;
                if let Some(&fv) = s.f.get(j) {
                    fc.push((lx, fv));
                }
                if show_bands {
                    if let Some(u) = s.upper.and_then(|u| u.get(j)) {
                        up.push((lx, *u));
                    }
                    if let Some(l) = s.lower.and_then(|l| l.get(j)) {
                        lo.push((lx, *l));
                    }
                }
            }
        }
        let ghost_originals = edit_overlay
            .map(|overlay| {
                overlay.originals_for_scale(position, |row| {
                    let abs = n_history + row;
                    abs >= a && abs <= b
                })
            })
            .unwrap_or_default();
        wins.push(Win {
            hist,
            fc,
            up,
            lo,
            color: s.color(),
            emphasized: s.emphasized,
            ghost_originals,
        });
    }

    // Y scale(s) over every visible value (incl. bands when shown).
    let visible_values = |w: &Win| -> Vec<Vec<f64>> {
        let mut out = vec![
            w.hist.iter().map(|p| p.1).collect::<Vec<f64>>(),
            w.fc.iter().map(|p| p.1).collect(),
            w.ghost_originals.clone(),
        ];
        if show_bands {
            out.push(w.up.iter().map(|p| p.1).collect());
            out.push(w.lo.iter().map(|p| p.1).collect());
        }
        out
    };
    let independent = y_scale_mode == YScaleMode::Independent && wins.len() > 1;
    // Preserve the chart frame and date axis for an all-missing selection.
    // An empty SVG makes the whole data card appear broken and hides the fact
    // that the chosen series simply has no observations in this window.
    let linear_range = |vals: &[Vec<f64>]| {
        let refs: Vec<&[f64]> = vals.iter().map(|v| v.as_slice()).collect();
        finite_min_max(&refs).unwrap_or((0.0, 1.0))
    };
    let linear_over = |vals: &[Vec<f64>]| {
        let (lo, hi) = linear_range(vals);
        YScale::linear(lo, hi)
    };
    // Independent with one series falls through to shared Linear (identical).
    let shared_linear = !independent && y_scale_mode != YScaleMode::Log;
    let inset_px = if shared_linear {
        0.0
    } else {
        EDGE_CLEARANCE_PX
    };
    let scales: Vec<YScale> = if independent {
        wins.iter()
            .map(|w| linear_over(&visible_values(w)))
            .collect()
    } else {
        let all: Vec<Vec<f64>> = wins.iter().flat_map(visible_values).collect();
        let shared = if y_scale_mode == YScaleMode::Log {
            let refs: Vec<&[f64]> = all.iter().map(|v| v.as_slice()).collect();
            match finite_min_max_with_smallest_nonzero(&refs) {
                Some((lo, hi, smallest)) => YScale::log(lo, hi, smallest),
                None => YScale::linear(0.0, 1.0),
            }
        } else {
            let (lo, hi) = linear_range(&all);
            YScale::linear_nice(lo, hi, EDGE_CLEARANCE_PX / plot_h())
        };
        vec![shared; wins.len()]
    };
    let scales: Vec<YPlacement> = scales
        .into_iter()
        .map(|scale| YPlacement { scale, inset_px })
        .collect();

    let plot_w = W - PAD_L - PAD_R;
    let xstep = if n_local > 1 {
        plot_w / (n_local as f64 - 1.0)
    } else {
        plot_w
    };
    let geom = ChartGeom {
        base_idx: a,
        n_local,
        xstep,
    };

    let mut svg = format!(
        "<svg viewBox=\"0 0 {W} {H}\" role=\"img\" aria-hidden=\"true\" \
         xmlns=\"http://www.w3.org/2000/svg\">"
    );

    // y gridlines + labels. Independent mode has no shared numeric axis, so it
    // keeps 5 plain gridlines and marks only the top/bottom as high/low.
    let ticks: Vec<(f64, String)> = if independent {
        (0..=4)
            .map(|k| {
                let frac = 1.0 - k as f64 / 4.0;
                let label = match k {
                    0 => "high".to_string(),
                    4 => "low".to_string(),
                    _ => String::new(),
                };
                (frac, label)
            })
            .collect()
    } else {
        scales[0].scale.ticks()
    };
    for (frac, label) in ticks {
        let y = scales[0].y_of_fraction(frac);
        svg.push_str(&format!(
            "<line x1=\"{PAD_L:.0}\" y1=\"{y:.1}\" x2=\"{:.0}\" y2=\"{y:.1}\" \
             stroke=\"var(--md-outline-variant)\" stroke-width=\"1\"/>",
            W - PAD_R
        ));
        if !label.is_empty() {
            svg.push_str(&format!(
                "<text x=\"4\" y=\"{:.1}\" font-size=\"11\" \
                 fill=\"var(--md-on-surface-variant)\">{label}</text>",
                y + 4.0,
            ));
        }
    }

    // x-axis date labels — up to 5 minimal ticks over the visible window
    let axis_y = H - PAD_B;
    let all_dates: Vec<&str> = history_dates
        .iter()
        .chain(forecast_dates.iter())
        .map(|s| s.as_str())
        .collect();
    if n_local > 0 {
        let with_year = match (all_dates.get(a), all_dates.get(b)) {
            (Some(first), Some(last)) => spans_calendar_years(first, last),
            _ => false,
        };
        let k = 5usize;
        let ticks: Vec<usize> = if n_local <= k {
            (0..n_local).collect()
        } else {
            (0..k).map(|i| i * (n_local - 1) / (k - 1)).collect()
        };
        for local in ticks {
            let abs = a + local;
            let Some(&date_str) = all_dates.get(abs) else {
                continue;
            };
            if date_str.is_empty() {
                continue;
            }
            let x = PAD_L + local as f64 * xstep;
            let lx = x.clamp(PAD_L + 30.0, W - PAD_R - 30.0);
            let label = fmt_tick(date_str, gran, with_year);
            svg.push_str(&format!(
                "<line x1=\"{x:.1}\" y1=\"{axis_y:.1}\" x2=\"{x:.1}\" y2=\"{:.1}\" \
                 stroke=\"var(--md-outline-variant)\" stroke-width=\"1\"/>",
                axis_y + 4.0
            ));
            svg.push_str(&format!(
                "<text x=\"{lx:.1}\" y=\"{:.1}\" font-size=\"11\" \
                 fill=\"var(--md-on-surface-variant)\" text-anchor=\"middle\">{label}</text>",
                axis_y + 18.0,
            ));
        }
    }

    // Uncertainty bands first (behind everything).
    if show_bands {
        for (w, scale) in wins.iter().zip(&scales) {
            if w.up.len() >= 2 && w.lo.len() >= 2 {
                let d = band_path(&w.up, &w.lo, xstep, scale);
                if !d.is_empty() {
                    svg.push_str(&format!(
                        "<path d=\"{d}\" fill=\"var(--viz-uncertainty-fill)\" stroke=\"none\"/>"
                    ));
                    let upper_path = path_from(&w.up, xstep, scale);
                    let lower_path = path_from(&w.lo, xstep, scale);
                    svg.push_str(&format!(
                        "<path d=\"{upper_path}\" fill=\"none\" \
                         stroke=\"var(--viz-uncertainty-line)\" stroke-width=\"1.25\"/>"
                    ));
                    svg.push_str(&format!(
                        "<path d=\"{lower_path}\" fill=\"none\" \
                         stroke=\"var(--viz-uncertainty-line)\" stroke-width=\"1.25\"/>"
                    ));
                }
            }
        }
    }

    // history/forecast boundary marker (once, if the boundary is in view)
    if n_history > 0 && n_forecast > 0 && a < n_history && b >= n_history {
        let xb = PAD_L + (n_history as f64 - 0.5 - a as f64) * xstep;
        svg.push_str(&format!(
            "<line x1=\"{xb:.1}\" y1=\"{PAD_T:.0}\" x2=\"{xb:.1}\" y2=\"{axis_y:.1}\" \
             stroke=\"var(--md-outline)\" stroke-dasharray=\"4 4\" stroke-width=\"1\"/>",
        ));
    }

    // Lines (history solid, forecast dashed — same color each).
    for (w, scale) in wins.iter().zip(&scales) {
        if !w.hist.is_empty() {
            let d = path_from(&w.hist, xstep, scale);
            svg.push_str(&format!(
                "<path d=\"{d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"2\" \
                 stroke-linecap=\"round\" stroke-linejoin=\"round\"/>",
                w.color
            ));
        }
        if !w.fc.is_empty() {
            let d = path_from(&w.fc, xstep, scale);
            svg.push_str(&format!(
                "<path d=\"{d}\" fill=\"none\" stroke=\"{}\" \
                 stroke-width=\"{}\" stroke-dasharray=\"7 3\" \
                 stroke-linecap=\"round\" stroke-linejoin=\"round\"/>",
                w.color,
                if w.emphasized { "3.5" } else { "2.5" }
            ));
        }
    }

    // Edit ghosts/markers over the forecast lines, under feature glyphs.
    if let Some(overlay) = edit_overlay {
        let x_of_row = |row: usize| {
            let abs = n_history + row;
            (abs >= a && abs <= b).then(|| PAD_L + (abs - a) as f64 * xstep)
        };
        let y_of = |position: usize, value: f64| {
            scales
                .get(position)
                .map(|place| place.y_of(value))
                .unwrap_or(f64::NAN)
        };
        svg.push_str(&render_edit_overlay(overlay, xstep, &x_of_row, &y_of));
    }

    // Detected-feature markers (on top of the lines).
    // Each glyph follows its own series' scale (matters in Independent mode).
    for (si, marks) in markers.iter().enumerate() {
        let Some(scale) = scales.get(si) else {
            continue;
        };
        for m in marks {
            if !enabled.get(m.kind) || !m.value.is_finite() {
                continue;
            }
            if m.idx < a || m.idx > b {
                continue;
            }
            let x = PAD_L + (m.idx - a) as f64 * xstep;
            let y = scale.y_of(m.value);
            svg.push_str(&marker_shape(m.kind, x, y));
        }
    }

    svg.push_str("</svg>");
    ChartOutput { svg, geom }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dates::Granularity;

    fn s(h: &'static [f64], f: &'static [f64]) -> ChartSeries<'static> {
        ChartSeries {
            h,
            f,
            upper: None,
            lower: None,
            color_idx: 0,
            emphasized: false,
        }
    }

    fn plain(series: &[ChartSeries<'_>], hd: &[String], fd: &[String]) -> ChartOutput {
        line_chart_ex(
            series,
            hd,
            fd,
            None,
            false,
            &[],
            FeatureKindSet::none(),
            Granularity::Day,
            YScaleMode::Linear,
            None,
        )
    }

    #[test]
    fn chart_distinguishes_history_and_forecast() {
        let out = plain(&[s(&[1.0, 2.0], &[3.0, 4.0])], &[], &[]);
        assert!(out.svg.contains("stroke-dasharray=\"7 3\"")); // dashed forecast
        assert!(out.svg.contains("stroke-linecap=\"round\""));
        assert!(out.svg.contains("stroke-dasharray=\"4 4\"")); // boundary marker
    }

    #[test]
    fn short_gap_is_bridged_into_one_subpath() {
        // A single interior NaN must not fragment the line: one move command.
        let out = plain(&[s(&[1.0, f64::NAN, 3.0], &[])], &[], &[]);
        assert_eq!(out.svg.matches(" M").count(), 1);
    }

    #[test]
    fn long_gap_breaks_the_pen() {
        // A run of NaNs wider than MAX_GAP_BRIDGE breaks into two subpaths.
        let out = plain(
            &[s(&[1.0, f64::NAN, f64::NAN, f64::NAN, f64::NAN, 6.0], &[])],
            &[],
            &[],
        );
        assert_eq!(out.svg.matches(" M").count(), 2);
    }

    #[test]
    fn multi_series_renders_both_colors() {
        let a = s(&[1.0, 2.0], &[]);
        let mut b = s(&[3.0, 4.0], &[]);
        b.color_idx = 1;
        let out = plain(&[a, b], &[], &[]);
        assert!(out.svg.contains("var(--viz-s0)"));
        assert!(out.svg.contains("var(--viz-s1)"));
    }

    #[test]
    fn all_missing_series_keeps_chart_frame_visible() {
        let dates = vec!["2024-01-01".to_string(), "2024-01-02".to_string()];
        let out = plain(&[s(&[f64::NAN, f64::NAN], &[])], &dates, &[]);

        assert!(out.svg.starts_with("<svg"));
        assert!(out.svg.contains("Jan"));
        assert_eq!(out.geom.n_local, 2);
    }

    #[test]
    fn history_lines_are_solid() {
        let out = plain(&[s(&[1.0, 2.0, 3.0], &[])], &[], &[]);
        // the only dasharray present should be absent (no forecast, no boundary)
        assert!(!out.svg.contains("stroke-dasharray=\"6 4\""));
    }

    #[test]
    fn renders_date_ticks_with_granularity() {
        let dates = vec!["2024-01-01".to_string(), "2024-06-01".to_string()];
        let out = line_chart_ex(
            &[s(&[1.0, 2.0], &[])],
            &dates,
            &[],
            None,
            false,
            &[],
            FeatureKindSet::none(),
            Granularity::Month,
            YScaleMode::Linear,
            None,
        );
        assert!(out.svg.contains("Jan '24"));
    }

    #[test]
    fn geom_hit_test_maps_pixels_to_indices() {
        let out = plain(&[s(&[1.0, 2.0, 3.0, 4.0], &[])], &[], &[]);
        let g = out.geom;
        assert_eq!(g.index_at_vbx(PAD_L), 0);
        assert_eq!(g.index_at_vbx(W - PAD_R), 3);
    }

    #[test]
    fn view_range_zooms_and_sets_base_idx() {
        let out = line_chart_ex(
            &[s(&[1.0, 2.0, 3.0, 4.0, 5.0], &[])],
            &[],
            &[],
            Some((2, 4)),
            false,
            &[],
            FeatureKindSet::none(),
            Granularity::Day,
            YScaleMode::Linear,
            None,
        );
        assert_eq!(out.geom.base_idx, 2);
        assert_eq!(out.geom.n_local, 3);
    }

    #[test]
    fn band_is_emitted_when_enabled() {
        let series = [ChartSeries {
            h: &[1.0, 2.0],
            f: &[3.0, 4.0],
            upper: Some(&[3.5, 4.5]),
            lower: Some(&[2.5, 3.5]),
            color_idx: 0,
            emphasized: false,
        }];
        let out = line_chart_ex(
            &series,
            &[],
            &[],
            None,
            true,
            &[],
            FeatureKindSet::none(),
            Granularity::Day,
            YScaleMode::Linear,
            None,
        );
        assert!(out.svg.contains("fill=\"var(--viz-uncertainty-fill)\""));
        assert_eq!(
            out.svg
                .matches("stroke=\"var(--viz-uncertainty-line)\"")
                .count(),
            2
        );
    }

    #[test]
    fn markers_drawn_only_for_enabled_kinds() {
        let marks = vec![vec![
            FeatureMarker {
                idx: 0,
                kind: FeatureKind::Anomaly,
                value: 1.0,
            },
            FeatureMarker {
                idx: 1,
                kind: FeatureKind::Holiday,
                value: 2.0,
            },
        ]];
        let mut en = FeatureKindSet::none();
        en = en.with_toggled(FeatureKind::Anomaly);
        let out = line_chart_ex(
            &[s(&[1.0, 2.0, 3.0], &[])],
            &[],
            &[],
            None,
            false,
            &marks,
            en,
            Granularity::Day,
            YScaleMode::Linear,
            None,
        );
        assert!(out.svg.contains("<rect")); // anomaly square shown
        assert!(!out.svg.contains("<circle")); // holiday circle hidden
    }

    fn chart_with_mode(
        series: &[ChartSeries<'_>],
        markers: &[Vec<FeatureMarker>],
        mode: YScaleMode,
    ) -> ChartOutput {
        line_chart_ex(
            series,
            &[],
            &[],
            None,
            false,
            markers,
            FeatureKindSet::all(),
            Granularity::Day,
            mode,
            None,
        )
    }

    /// (min, max) viewBox y over every coordinate of the line paths in `svg`
    /// stroked with `color`.
    fn path_y_extent(svg: &str, color: &str) -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for chunk in svg.split("<path d=\"").skip(1) {
            let (d, rest) = chunk.split_once('"').unwrap();
            if !rest.contains(&format!("stroke=\"{color}\"")) {
                continue;
            }
            for cmd in d.split(['M', 'L']).map(str::trim).filter(|c| !c.is_empty()) {
                let y: f64 = cmd.split_whitespace().nth(1).unwrap().parse().unwrap();
                lo = lo.min(y);
                hi = hi.max(y);
            }
        }
        (lo, hi)
    }

    #[test]
    fn independent_mode_stretches_each_series_to_full_height() {
        let big = s(&[1e9, 2e9, 1.5e9], &[]);
        let mut small = s(&[100.0, 300.0, 200.0], &[]);
        small.color_idx = 1;
        let out = chart_with_mode(&[big, small], &[], YScaleMode::Independent);
        let top = PAD_T + EDGE_CLEARANCE_PX;
        let bottom = H - PAD_B - EDGE_CLEARANCE_PX;
        for color in ["var(--viz-s0)", "var(--viz-s1)"] {
            let (lo, hi) = path_y_extent(&out.svg, color);
            assert!(
                (lo - top).abs() < 0.1 && (hi - bottom).abs() < 0.1,
                "{color}: {lo}..{hi}"
            );
        }
        assert!(out.svg.contains(">high</text>"));
        assert!(out.svg.contains(">low</text>"));
    }

    #[test]
    fn independent_with_one_series_matches_linear() {
        let a = [s(&[1.0, 5.0, 3.0], &[])];
        let ind = chart_with_mode(&a, &[], YScaleMode::Independent);
        let lin = chart_with_mode(&a, &[], YScaleMode::Linear);
        assert_eq!(ind.svg, lin.svg);
    }

    #[test]
    fn log_mode_with_zero_still_draws_path_and_markers() {
        let marks = vec![vec![FeatureMarker {
            idx: 0,
            kind: FeatureKind::Anomaly,
            value: 0.0,
        }]];
        let out = chart_with_mode(&[s(&[0.0, 10.0, 1e6], &[])], &marks, YScaleMode::Log);
        assert!(out.svg.contains(" M"));
        assert!(out.svg.contains("<rect"));
        assert!(!out.svg.contains("NaN") && !out.svg.contains("inf"));
        assert!(out.svg.contains(">1M</text>"));
    }

    #[test]
    fn marker_follows_its_own_series_in_independent_mode() {
        let big = s(&[1e9, 2e9], &[]);
        let mut small = s(&[100.0, 300.0], &[]);
        small.color_idx = 1;
        let marks = vec![
            vec![],
            vec![FeatureMarker {
                idx: 1,
                kind: FeatureKind::Anomaly,
                value: 300.0,
            }],
        ];
        let out = chart_with_mode(&[big, small], &marks, YScaleMode::Independent);
        // The small series' max sits at the top of its range: the anomaly square
        // is centred there (y = top - r), not on the bottom row.
        let top = PAD_T + EDGE_CLEARANCE_PX;
        assert!(
            out.svg.contains(&format!("y=\"{:.1}\"", top - 4.0)),
            "{}",
            out.svg
        );
    }

    #[test]
    fn linear_mode_rounds_axis_and_clears_the_peak() {
        let out = chart_with_mode(&[s(&[0.0, 50.0, 100.0], &[])], &[], YScaleMode::Linear);
        assert!(out.svg.contains(">120</text>"), "{}", out.svg);
        assert!(out.svg.contains(">0</text>"));
        let (peak_y, _) = path_y_extent(&out.svg, "var(--viz-s0)");
        assert!(peak_y >= PAD_T + 4.0, "peak at {peak_y}");
    }

    #[test]
    fn ghost_originals_join_the_y_range_under_every_scale() {
        use crate::svg_edit_overlay::{EditOverlay, EditOverlaySeries};
        // Forecast edited from 1000 down to 10: the ghost (1000) must stay in view.
        let overlay = EditOverlay {
            series: vec![EditOverlaySeries {
                chart_position: 0,
                color_idx: 0,
                originals: vec![1000.0, 1000.0],
                displayed: vec![10.0, 1000.0],
                edited: vec![true, false],
                active: true,
            }],
            selected_row: None,
            rendered_width_px: 920.0,
        };
        for mode in [YScaleMode::Linear, YScaleMode::Log, YScaleMode::Independent] {
            let out = line_chart_ex(
                &[
                    s(&[10.0, 12.0], &[10.0, 1000.0]),
                    s(&[5.0, 8.0], &[6.0, 7.0]),
                ],
                &[],
                &[],
                None,
                false,
                &[],
                FeatureKindSet::none(),
                Granularity::Day,
                mode,
                Some(&overlay),
            );
            let ghost = out.svg.split("class=\"edit-ghost\" d=\"").nth(1).unwrap();
            let ghost = ghost.split('"').next().unwrap();
            for cmd in ghost
                .split(['M', 'L'])
                .map(str::trim)
                .filter(|c| !c.is_empty())
            {
                let y: f64 = cmd.split_whitespace().nth(1).unwrap().parse().unwrap();
                assert!((PAD_T..=H - PAD_B).contains(&y), "{mode:?}: ghost y {y}");
            }
            assert!(out.svg.contains("edit-marker"));
        }
    }

    #[test]
    fn emphasized_series_draws_a_heavier_forecast_line() {
        let mut active = s(&[1.0], &[2.0, 3.0]);
        active.emphasized = true;
        let out = plain(&[active], &[], &[]);
        assert!(out
            .svg
            .contains("stroke-width=\"3.5\" stroke-dasharray=\"7 3\""));
    }

    #[test]
    fn multi_year_daily_window_labels_carry_the_year() {
        let dates: Vec<String> = ["2017-01-01", "2019-06-01", "2022-03-01", "2024-11-08"]
            .iter()
            .map(|d| d.to_string())
            .collect();
        let out = plain(&[s(&[1.0, 2.0, 3.0, 4.0], &[])], &dates, &[]);
        assert!(out.svg.contains(">1 Jan '17</text>"), "{}", out.svg);
        assert!(out.svg.contains(">8 Nov '24</text>"));
    }
}
