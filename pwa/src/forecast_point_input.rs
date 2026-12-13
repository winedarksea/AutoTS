//! Point-input text for the editable table: display formatting, parsing of
//! committed text (no-op / restore / set / invalid), and Δ% labels.

/// Text shown in a forecast input. Rounded to 4 decimals with trailing zeros
/// trimmed; missing values show empty.
pub fn format_input_value(value: f64) -> String {
    if !value.is_finite() {
        return String::new();
    }
    // At least 4 decimals, more for small magnitudes so ~1e-5 series keep
    // three significant digits instead of collapsing to "0".
    let decimals = if value == 0.0 || value.abs() >= 1e-3 {
        4
    } else {
        ((-value.abs().log10()).ceil() as usize + 2).min(12)
    };
    let text = format!("{value:.decimals$}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text == "-0" {
        "0".to_string()
    } else {
        text.to_string()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum PointInputOutcome {
    /// Nothing to commit (untouched or equal to the current value).
    Unchanged,
    /// Commit this override (`None` restores the original).
    Set(Option<f64>),
    /// Rejected; keep the old value and show the message.
    Invalid(String),
}

/// Interpret committed input text. The input shows a *rounded* value, so text
/// equal to the current display must be a no-op (otherwise an untouched Enter
/// would store the rounded number as an edit), and text equal to the
/// original's display clears the override.
pub fn parse_point_input(text: &str, original: f64, current: Option<f64>) -> PointInputOutcome {
    let trimmed = text.trim();
    if trimmed == format_input_value(current.unwrap_or(original)) {
        return PointInputOutcome::Unchanged;
    }
    let restore = || {
        if current.is_some() {
            PointInputOutcome::Set(None)
        } else {
            PointInputOutcome::Unchanged
        }
    };
    if trimmed == format_input_value(original) {
        return restore();
    }
    // Clearing the cell restores the original.
    if trimmed.is_empty() {
        return restore();
    }
    let Some(cleaned) = strip_thousands_separators(trimmed) else {
        return PointInputOutcome::Invalid(format!(
            "“{trimmed}”: use “.” for decimals (commas only group thousands)."
        ));
    };
    match cleaned.parse::<f64>() {
        Ok(value) if value.is_finite() => {
            if value == original {
                restore()
            } else if Some(value) == current {
                PointInputOutcome::Unchanged
            } else {
                PointInputOutcome::Set(Some(value))
            }
        }
        _ => PointInputOutcome::Invalid(format!("“{trimmed}” is not a finite number.")),
    }
}

/// Remove thousands separators. A comma is accepted only between digit groups
/// of exactly three ("1,250.5"); "0,5" is rejected rather than read as 5, a
/// silent 10x error for decimal-comma locales.
fn strip_thousands_separators(text: &str) -> Option<String> {
    let text: String = text.chars().filter(|c| !matches!(c, '_' | ' ')).collect();
    if !text.contains(',') {
        return Some(text);
    }
    let (integer, fraction) = match text.split_once('.') {
        Some((integer, fraction)) => (integer, Some(fraction)),
        None => (text.as_str(), None),
    };
    if fraction.is_some_and(|f| f.contains(',')) {
        return None;
    }
    let mut groups = integer.split(',');
    let first = groups.next()?.trim_start_matches(['-', '+']);
    let grouped = !first.is_empty()
        && first.len() <= 3
        && first.chars().all(|c| c.is_ascii_digit())
        && groups.all(|g| g.len() == 3 && g.chars().all(|c| c.is_ascii_digit()));
    grouped.then(|| text.replace(',', ""))
}

/// Percent change of `value` from `original`; `None` when undefined (zero or
/// missing original), which the table shows as "—".
pub fn delta_pct(original: f64, value: f64) -> Option<f64> {
    (original.is_finite() && original != 0.0 && value.is_finite())
        .then(|| (value / original - 1.0) * 100.0)
}

/// "+12.5%", "-3%", "0%".
pub fn format_pct(pct: f64) -> String {
    let rounded = (pct * 10.0).round() / 10.0;
    let text = format!("{rounded:.1}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    match text {
        "0" | "-0" => "0%".to_string(),
        t if rounded > 0.0 => format!("+{t}%"),
        t => format!("{t}%"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn untouched_rounded_text_is_a_no_op() {
        // Displayed "100.1235" must not become an override of 100.1235.
        let original = 100.123_456_7;
        let shown = format_input_value(original);
        assert_eq!(shown, "100.1235");
        assert_eq!(
            parse_point_input(&shown, original, None),
            PointInputOutcome::Unchanged
        );
        assert_eq!(
            parse_point_input(" 150.5 ", original, Some(150.5)),
            PointInputOutcome::Unchanged
        );
    }

    #[test]
    fn original_display_text_clears_the_override() {
        assert_eq!(
            parse_point_input("100", 100.0, Some(140.0)),
            PointInputOutcome::Set(None)
        );
        assert_eq!(
            parse_point_input("100.0", 100.0, Some(140.0)),
            PointInputOutcome::Set(None)
        );
    }

    #[test]
    fn new_values_parse_with_separators_and_invalid_text_is_rejected() {
        assert_eq!(
            parse_point_input("1,250", 100.0, None),
            PointInputOutcome::Set(Some(1250.0))
        );
        assert!(matches!(
            parse_point_input("abc", 100.0, None),
            PointInputOutcome::Invalid(_)
        ));
        assert!(matches!(
            parse_point_input("inf", 100.0, None),
            PointInputOutcome::Invalid(_)
        ));
        assert!(matches!(
            parse_point_input("0,5", 100.0, None),
            PointInputOutcome::Invalid(_)
        ));
    }

    #[test]
    fn delta_pct_is_undefined_for_zero_original() {
        assert_eq!(delta_pct(0.0, 5.0), None);
        assert_eq!(
            delta_pct(100.0, 112.5).map(format_pct).as_deref(),
            Some("+12.5%")
        );
        assert_eq!(
            delta_pct(-100.0, -90.0).map(format_pct).as_deref(),
            Some("-10%")
        );
        assert_eq!(format_pct(0.04), "0%");
    }

    #[test]
    fn decimal_comma_is_rejected_but_grouping_is_accepted() {
        assert!(matches!(
            parse_point_input("1,5", 100.0, None),
            PointInputOutcome::Invalid(_)
        ));
        assert!(matches!(
            parse_point_input("12,50", 100.0, None),
            PointInputOutcome::Invalid(_)
        ));
        assert_eq!(
            parse_point_input("-1,234,567.5", 100.0, None),
            PointInputOutcome::Set(Some(-1_234_567.5))
        );
    }

    #[test]
    fn empty_text_restores_the_original() {
        assert_eq!(
            parse_point_input("", 100.0, Some(140.0)),
            PointInputOutcome::Set(None)
        );
        assert_eq!(
            parse_point_input("  ", 100.0, None),
            PointInputOutcome::Unchanged
        );
    }

    #[test]
    fn tiny_magnitudes_keep_significant_digits() {
        assert_eq!(format_input_value(0.00002), "0.00002");
        assert_eq!(format_input_value(1.234_56e-5), "0.0000123");
        assert_eq!(
            parse_point_input(&format_input_value(0.00002), 0.00001, Some(0.00002)),
            PointInputOutcome::Unchanged
        );
    }
}
