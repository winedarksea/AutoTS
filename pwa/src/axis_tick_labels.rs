//! Y-axis number formatting and round-bound selection for [`crate::chart_scale`].
//!
//! Kept apart from the scale maths: these decide what a tick *says*, the scale
//! decides where it goes.

/// Allowed interval counts for a nice linear axis: fewer looks empty, more
/// crowds the 300px-tall plot.
const NICE_INTERVALS: std::ops::RangeInclusive<f64> = 3.0..=6.0;

/// Round `[lo, hi]` outward to multiples of a 1/2/2.5/5×10^k step, choosing
/// the step whose rounded domain wastes the least height. Returns
/// (nice_lo, nice_hi, step).
pub fn nice_domain(lo: f64, hi: f64) -> (f64, f64, f64) {
    let span = hi - lo;
    // Relative tolerance so 0.3/0.1 = 2.9999… doesn't add a whole extra step.
    let snap = |x: f64| -> f64 {
        if (x - x.round()).abs() < 1e-9 {
            x.round()
        } else {
            x
        }
    };
    let round_out = |step: f64| -> (f64, f64) {
        (
            snap(lo / step).floor() * step,
            snap(hi / step).ceil() * step,
        )
    };
    let base = 10f64.powf((span / *NICE_INTERVALS.end()).log10().floor());
    let mut best: Option<(f64, f64, f64)> = None;
    for magnitude in [base, base * 10.0] {
        for multiple in [1.0, 2.0, 2.5, 5.0] {
            let step = multiple * magnitude;
            let (nice_lo, nice_hi) = round_out(step);
            if !NICE_INTERVALS.contains(&((nice_hi - nice_lo) / step).round()) {
                continue;
            }
            // Tightest domain wins; on a tie the later (larger) step wins,
            // since the same coverage with fewer ticks reads more cleanly.
            let better = match best {
                None => true,
                Some((b_lo, b_hi, _)) => nice_hi - nice_lo <= (b_hi - b_lo) * (1.0 + 1e-12),
            };
            if better {
                best = Some((nice_lo, nice_hi, step));
            }
        }
    }
    best.unwrap_or_else(|| {
        let step = span / 4.0;
        (lo, hi, step)
    })
}

/// Tick label for a nice linear axis: one suffix and one decimal count for the
/// whole axis (taken from the largest tick and the step), so labels line up
/// as `1.2B, 1.0B, 0.8B …` rather than mixing formats.
pub fn fmt_nice_tick(v: f64, step: f64, max_abs_tick: f64) -> String {
    let (base, suffix) = if max_abs_tick >= 1e12 {
        (1e12, "T")
    } else if max_abs_tick >= 1e9 {
        (1e9, "B")
    } else if max_abs_tick >= 1e6 {
        (1e6, "M")
    } else if max_abs_tick >= 1e4 {
        (1e3, "K")
    } else {
        (1.0, "")
    };
    let scaled_step = step / base;
    let decimals = (0..=6usize)
        .find(|&d| {
            let x = scaled_step * 10f64.powi(d as i32);
            (x - x.round()).abs() < 1e-6 * x.abs().max(1.0)
        })
        .unwrap_or(6);
    let x = v / base;
    if x.abs() < scaled_step * 1e-9 {
        return "0".to_string();
    }
    format!("{x:.decimals$}{suffix}")
}

/// Decade label: `0`, `1K`, `10K`, `1M`, `1B`, `0.01`, with sign.
pub fn fmt_decade_tick(v: f64) -> String {
    if v == 0.0 {
        return "0".to_string();
    }
    let sign = if v < 0.0 { "-" } else { "" };
    let abs = v.abs();
    let suffixes = [(1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")];
    for (base, suffix) in suffixes {
        if abs >= base * (1.0 - 1e-9) {
            let mantissa = abs / base;
            return if (mantissa - mantissa.round()).abs() < 1e-6 {
                format!("{sign}{}{suffix}", mantissa.round() as i64)
            } else {
                format!("{sign}{mantissa:.1}{suffix}")
            };
        }
    }
    if abs >= 1.0 {
        return format!("{sign}{}", abs.round() as i64);
    }
    if abs < 1e-4 {
        return format!("{sign}{abs:.0e}");
    }
    let decimals = (-abs.log10()).ceil().max(0.0) as usize;
    format!("{sign}{abs:.decimals$}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decade_tick_labels() {
        assert_eq!(fmt_decade_tick(0.0), "0");
        assert_eq!(fmt_decade_tick(1e3), "1K");
        assert_eq!(fmt_decade_tick(1e4), "10K");
        assert_eq!(fmt_decade_tick(1e6), "1M");
        assert_eq!(fmt_decade_tick(1e9), "1B");
        assert_eq!(fmt_decade_tick(0.01), "0.01");
        assert_eq!(fmt_decade_tick(-1e6), "-1M");
        assert_eq!(fmt_decade_tick(10.0), "10");
    }

    #[test]
    fn nice_tick_labels_share_suffix_and_decimals() {
        assert_eq!(fmt_nice_tick(1.0e9, 2.0e8, 1.2e9), "1.0B");
        assert_eq!(fmt_nice_tick(0.0, 2.0e8, 1.2e9), "0");
        assert_eq!(fmt_nice_tick(2500.0, 500.0, 3000.0), "2500");
        assert_eq!(fmt_nice_tick(25_000.0, 5_000.0, 30_000.0), "25K");
        assert_eq!(fmt_nice_tick(0.125, 0.025, 0.2), "0.125");
    }

    #[test]
    fn nice_domain_stays_within_interval_budget() {
        for (lo, hi) in [
            (0.0, 102.0),
            (3.0, 7.0),
            (-37.0, 52.0),
            (0.0, 1.13e9),
            (0.12, 0.47),
        ] {
            let (nlo, nhi, step) = nice_domain(lo, hi);
            assert!(nlo <= lo && nhi >= hi, "{lo}..{hi} -> {nlo}..{nhi}");
            let n = ((nhi - nlo) / step).round();
            assert!(NICE_INTERVALS.contains(&n), "{lo}..{hi}: {n} intervals");
        }
    }
}
