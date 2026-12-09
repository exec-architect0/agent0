//! "Quiet Ember" design tokens for the ratatui TUI.
//!
//! One place for every color and reusable [`Style`]/[`Block`] recipe. Colors are
//! exact R/G/B values from the Quiet Ember palette; nothing here depends on
//! terminal color capabilities. Pure text helpers (`char_len`,
//! `truncate_silent`, `wrap_text`, `shorten_context`, `format_price`) are shared
//! by chat rendering, popups and status lines and stay free of ratatui state so
//! they can be unit-tested in isolation.

use ratatui::style::{Color, Modifier, Style};
use ratatui::widgets::{Block, BorderType, Borders};
use ratatui::Frame;

/// Exact color palette. All accessors are `const` and return
/// [`Color::Rgb`] with the literal bytes from the design spec.
pub struct Palette;

impl Palette {
    /// Background `#14161A`.
    pub const fn bg() -> Color {
        Color::Rgb(0x14, 0x16, 0x1A)
    }

    /// Raised surface `#1B1E24`.
    pub const fn surface() -> Color {
        Color::Rgb(0x1B, 0x1E, 0x24)
    }

    /// Secondary raised surface `#23272F`.
    pub const fn surface_alt() -> Color {
        Color::Rgb(0x23, 0x27, 0x2F)
    }

    /// Default border `#2E333C`.
    pub const fn border() -> Color {
        Color::Rgb(0x2E, 0x33, 0x3C)
    }

    /// Recessed border `#242832`.
    pub const fn border_dim() -> Color {
        Color::Rgb(0x24, 0x28, 0x32)
    }

    /// Primary foreground `#E6E8EC`.
    pub const fn fg() -> Color {
        Color::Rgb(0xE6, 0xE8, 0xEC)
    }

    /// Secondary foreground `#9BA3AF`.
    pub const fn fg_muted() -> Color {
        Color::Rgb(0x9B, 0xA3, 0xAF)
    }

    /// Tertiary foreground `#6B7280`.
    pub const fn fg_subtle() -> Color {
        Color::Rgb(0x6B, 0x72, 0x80)
    }

    /// Ember accent `#D7875B`.
    pub const fn accent() -> Color {
        Color::Rgb(0xD7, 0x87, 0x5B)
    }

    /// Muted accent wash `#33251E` (behind highlighted text).
    pub const fn accent_soft() -> Color {
        Color::Rgb(0x33, 0x25, 0x1E)
    }

    /// Success green `#7FB08A`.
    pub const fn success() -> Color {
        Color::Rgb(0x7F, 0xB0, 0x8A)
    }

    /// Warning amber `#C9A96A`.
    pub const fn warn() -> Color {
        Color::Rgb(0xC9, 0xA9, 0x6A)
    }

    /// Error red `#C96F68`.
    pub const fn error() -> Color {
        Color::Rgb(0xC9, 0x6F, 0x68)
    }

    /// Error wash `#3A2422` (behind error messages).
    pub const fn error_soft() -> Color {
        Color::Rgb(0x3A, 0x24, 0x22)
    }

    /// Error foreground `#E08A82` (legible on `error_soft`).
    pub const fn error_fg() -> Color {
        Color::Rgb(0xE0, 0x8A, 0x82)
    }

    /// Info blue `#7FA8C9`.
    pub const fn info() -> Color {
        Color::Rgb(0x7F, 0xA8, 0xC9)
    }
}

/// Normal body text.
pub fn body() -> Style {
    Style::default().fg(Palette::fg())
}

/// Secondary text.
pub fn muted() -> Style {
    Style::default().fg(Palette::fg_muted())
}

/// Tertiary/decorative text.
pub fn subtle() -> Style {
    Style::default().fg(Palette::fg_subtle())
}

/// Accent-colored text (links, numbers, highlights).
pub fn accent_text() -> Style {
    Style::default().fg(Palette::accent())
}

/// Generic per-cell horizontal gradient: column `x` of a `width`-cell row
/// lerps background from `from` (left edge) to `to` (right edge). Text stays
/// primary fg. Non-RGB colours lerp from/to black (same fallback the
/// original selection gradient used).
pub fn grad_row(x: usize, width: usize, from: Color, to: Color) -> Style {
    fn rgb_of(c: Color) -> (i32, i32, i32) {
        match c {
            Color::Rgb(r, g, b) => (i32::from(r), i32::from(g), i32::from(b)),
            _ => (0, 0, 0),
        }
    }
    let (r0, g0, b0) = rgb_of(from);
    let (r1, g1, b1) = rgb_of(to);
    let t = if width <= 1 {
        0.0
    } else {
        (x.min(width - 1) as f64) / (width - 1) as f64
    };
    let lerp = |a: i32, b: i32| -> u8 {
        let v = (a as f64 + (b - a) as f64 * t).round();
        v.clamp(0.0, 255.0) as u8
    };
    Style::default()
        .fg(Palette::fg())
        .bg(Color::Rgb(lerp(r0, r1), lerp(g0, g1), lerp(b0, b1)))
}

/// Per-cell style for a horizontal `accent_soft -> bg` selection gradient:
/// column `x` of a `width`-cell row lerps from the accent wash at the left
/// edge to the base background at the right edge. Text stays primary fg.
pub fn gradient_span(x: usize, width: usize) -> Style {
    grad_row(x, width, Palette::accent_soft(), Palette::bg())
}

/// Running-bar gradient: amber `#C9A96A` at the left edge lerping to the
/// base background at the right edge.
pub fn grad_amber(x: usize, width: usize) -> Style {
    grad_row(x, width, Palette::warn(), Palette::bg())
}

/// Ember gradient: accent `#D7875B` at the left edge lerping to the base
/// background at the right edge.
pub fn grad_ember(x: usize, width: usize) -> Style {
    grad_row(x, width, Palette::accent(), Palette::bg())
}

/// Animation frame index for `tick` (advances every two ticks, 5 frames).
pub fn anim_frame(tick: u64) -> usize {
    ((tick / 2) % 5) as usize
}

/// Spinner glyph for `tick` (advances every two ticks, 6 frames).
pub fn spin_glyph(tick: u64) -> &'static str {
    const SPINS: [&str; 6] = ["◌", "◍", "◐", "◑", "◒", "◓"];
    SPINS[((tick / 2) % 6) as usize]
}

/// Highlighted list/table row.
pub fn selected_row() -> Style {
    Style::default()
        .fg(Palette::fg())
        .bg(Palette::surface_alt())
        .add_modifier(Modifier::BOLD)
}

/// Currently active tab.
pub fn active_tab() -> Style {
    Style::default()
        .fg(Palette::accent())
        .add_modifier(Modifier::BOLD)
}

/// Success/status text.
pub fn success_text() -> Style {
    Style::default().fg(Palette::success())
}

/// Warning/status text.
pub fn warn_text() -> Style {
    Style::default().fg(Palette::warn())
}

/// Error/status text.
pub fn error_text() -> Style {
    Style::default().fg(Palette::error())
}

/// Normal border.
pub fn border_style() -> Style {
    Style::default().fg(Palette::border())
}

/// Recessed border (inactive panels, dividers).
pub fn border_dim_style() -> Style {
    Style::default().fg(Palette::border_dim())
}

/// Accent border for the focused widget.
pub fn focused_border() -> Style {
    Style::default()
        .fg(Palette::accent())
        .add_modifier(Modifier::BOLD)
}

/// Rounded, surface-filled block with an ember border. The title is copied so
/// the returned block owns it and carries no borrow from the caller.
pub fn popup_block(title: &str) -> Block<'static> {
    Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(Palette::accent()))
        .style(Style::default().bg(Palette::surface()))
        .title(title.to_string())
}

/// Thin bottom-only divider with an optional title (owned, `'static`).
pub fn hairline_bottom(title: Option<&str>) -> Block<'static> {
    let block = Block::default()
        .borders(Borders::BOTTOM)
        .border_type(BorderType::Plain)
        .border_style(border_dim_style())
        .style(Style::default().bg(Palette::bg()));
    match title {
        Some(t) if !t.is_empty() => block.title(t.to_string()),
        _ => block,
    }
}

/// Paint the whole frame background with one buffer write. Call this first in
/// a draw pass; widgets rendered afterwards keep their own styles.
pub fn apply_base(frame: &mut Frame<'_>) {
    let area = frame.area();
    frame
        .buffer_mut()
        .set_style(area, Style::default().bg(Palette::bg()));
}

/// Character count (not bytes) — safe for CJK, emoji and combining marks.
pub fn char_len(s: &str) -> usize {
    s.chars().count()
}

/// Truncate to `max` characters, appending a single `…` when text is longer.
/// The ellipsis counts toward `max`; no verbose truncation marker is added.
pub fn truncate_silent(s: &str, max: usize) -> String {
    if char_len(s) <= max {
        return s.to_string();
    }
    if max == 0 {
        return String::new();
    }
    let mut out: String = s.chars().take(max - 1).collect();
    out.push('…');
    out
}

/// Hard-split a word into `cap`-character chunks. Used for tokens longer than
/// a line; never returns an empty chunk list for non-empty input.
fn hard_split(word: &str, cap: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut current = String::with_capacity(cap);
    let mut count = 0usize;
    for ch in word.chars() {
        if count == cap {
            chunks.push(current);
            current = String::with_capacity(cap);
            count = 0;
        }
        current.push(ch);
        count += 1;
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Greedy word wrap preserving explicit newlines.
///
/// * `width` is the total physical line width in characters; `indent` spaces
///   are added to every emitted line, leaving `width - indent` for content.
/// * Runs of whitespace collapse to a single space; newlines are preserved
///   (empty logical lines become indent-only lines).
/// * Words longer than the content width are hard-split across lines.
/// * No trailing padding is added to short lines.
pub fn wrap_text(text: &str, indent: usize, width: usize) -> Vec<String> {
    let prefix = " ".repeat(indent);
    // Guarantee forward progress even when indent >= width.
    let cap = width.saturating_sub(indent).max(1);
    let mut out = Vec::new();

    for logical in text.split('\n') {
        if logical.is_empty() {
            out.push(prefix.clone());
            continue;
        }

        let mut line = String::new();
        let mut line_len = 0usize;
        for word in logical.split_whitespace() {
            let word_len = char_len(word);
            if line_len == 0 {
                if word_len <= cap {
                    line.push_str(word);
                    line_len = word_len;
                    continue;
                }
                // Oversized word on an empty line: emit all but the last chunk.
                let chunks = hard_split(word, cap);
                let last = chunks.len() - 1;
                for (i, chunk) in chunks.into_iter().enumerate() {
                    if i == last {
                        line_len = char_len(&chunk);
                        line = chunk;
                    } else {
                        out.push(format!("{prefix}{chunk}"));
                    }
                }
                continue;
            }

            if line_len + 1 + word_len <= cap {
                line.push(' ');
                line.push_str(word);
                line_len += 1 + word_len;
                continue;
            }

            // Word doesn't fit: flush, then place it from a clean line. Both
            // branches below set `line_len` before it is read again.
            out.push(format!("{prefix}{line}"));
            line.clear();
            if word_len <= cap {
                line.push_str(word);
                line_len = word_len;
            } else {
                let chunks = hard_split(word, cap);
                let last = chunks.len() - 1;
                for (i, chunk) in chunks.into_iter().enumerate() {
                    if i == last {
                        line_len = char_len(&chunk);
                        line = chunk;
                    } else {
                        out.push(format!("{prefix}{chunk}"));
                    }
                }
            }
        }
        if !line.is_empty() {
            out.push(format!("{prefix}{line}"));
        }
    }

    out
}

/// Compact context-window size: `0 -> "—"`, `200000 -> "200K"`,
/// `1200000 -> "1.2M"`.
pub fn shorten_context(n: u64) -> String {
    if n == 0 {
        return "—".to_string();
    }
    const K: u64 = 1_000;
    const M: u64 = 1_000_000;
    const B: u64 = 1_000_000_000;
    let (unit, suffix) = if n >= B {
        (B, "B")
    } else if n >= M {
        (M, "M")
    } else if n >= K {
        (K, "K")
    } else {
        return n.to_string();
    };
    if n.is_multiple_of(unit) {
        format!("{}{suffix}", n / unit)
    } else {
        format!("{:.1}{suffix}", n as f64 / unit as f64)
    }
}

/// Compact token count: `0 -> "0"`, `999 -> "999"`, `521500 -> "521.5K"`,
/// `1200000 -> "1.2M"`. Identical to [`shorten_context`] except zero renders
/// as `"0"` rather than `"—"`.
pub fn format_tokens(n: u64) -> String {
    if n == 0 {
        return "0".to_string();
    }
    shorten_context(n)
}

/// Model price per million tokens: `Some(1.5) -> "$1.50/M"`,
/// `None -> "—"`.
pub fn format_price(v: Option<f64>) -> String {
    match v {
        Some(v) => format!("${v:.2}/M"),
        None => "—".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_rgb(color: Color, r: u8, g: u8, b: u8) {
        match color {
            Color::Rgb(rr, gg, bb) => assert_eq!((rr, gg, bb), (r, g, b)),
            other => panic!("expected Rgb, got {other:?}"),
        }
    }

    fn lines(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn palette_colors_are_exact() {
        assert_rgb(Palette::bg(), 0x14, 0x16, 0x1A);
        assert_rgb(Palette::surface(), 0x1B, 0x1E, 0x24);
        assert_rgb(Palette::surface_alt(), 0x23, 0x27, 0x2F);
        assert_rgb(Palette::border(), 0x2E, 0x33, 0x3C);
        assert_rgb(Palette::border_dim(), 0x24, 0x28, 0x32);
        assert_rgb(Palette::fg(), 0xE6, 0xE8, 0xEC);
        assert_rgb(Palette::fg_muted(), 0x9B, 0xA3, 0xAF);
        assert_rgb(Palette::fg_subtle(), 0x6B, 0x72, 0x80);
        assert_rgb(Palette::accent(), 0xD7, 0x87, 0x5B);
        assert_rgb(Palette::accent_soft(), 0x33, 0x25, 0x1E);
        assert_rgb(Palette::success(), 0x7F, 0xB0, 0x8A);
        assert_rgb(Palette::warn(), 0xC9, 0xA9, 0x6A);
        assert_rgb(Palette::error(), 0xC9, 0x6F, 0x68);
        assert_rgb(Palette::error_soft(), 0x3A, 0x24, 0x22);
        assert_rgb(Palette::error_fg(), 0xE0, 0x8A, 0x82);
        assert_rgb(Palette::info(), 0x7F, 0xA8, 0xC9);
    }

    #[test]
    fn gradient_span_lerps_across_row() {
        let left = gradient_span(0, 11);
        let mid = gradient_span(5, 11);
        let right = gradient_span(10, 11);
        assert_eq!(left.bg, Some(Palette::accent_soft()));
        assert_eq!(right.bg, Some(Palette::bg()));
        // Midpoint sits strictly between the two endpoint colours.
        match mid.bg {
            Some(Color::Rgb(mr, _, _)) => {
                assert!(mr > 0x14 && mr < 0x33, "mid red {mr:#x} not between ends");
            }
            other => panic!("expected Rgb bg, got {other:?}"),
        }
        assert_eq!(gradient_span(3, 1).bg, Some(Palette::accent_soft()));
        assert_eq!(gradient_span(99, 11).bg, Some(Palette::bg()));
    }

    #[test]
    fn char_len_counts_chars_not_bytes() {
        assert_eq!(char_len(""), 0);
        assert_eq!(char_len("hello"), 5);
        assert_eq!(char_len("héllo"), 5);
        assert_eq!(char_len("日本語"), 3);
        assert_eq!(char_len("…"), 1);
    }

    #[test]
    fn truncate_silent_handles_unicode_and_limits() {
        assert_eq!(truncate_silent("hello world", 20), "hello world");
        assert_eq!(truncate_silent("hello world", 5), "hell…");
        assert_eq!(truncate_silent("héllo wörld", 6), "héllo…");
        assert_eq!(truncate_silent("日本語テキスト", 4), "日本語…");
        assert_eq!(truncate_silent("abc", 1), "…");
        assert_eq!(truncate_silent("abc", 0), "");
    }

    #[test]
    fn wrap_text_greedily_wraps_words() {
        assert_eq!(
            wrap_text("alpha beta gamma", 0, 11),
            lines(&["alpha beta", "gamma"])
        );
        assert_eq!(wrap_text("a", 0, 10), lines(&["a"]));
    }

    #[test]
    fn wrap_text_applies_indent_to_every_line() {
        assert_eq!(
            wrap_text("alpha beta gamma", 2, 11),
            lines(&["  alpha", "  beta", "  gamma"])
        );
    }

    #[test]
    fn wrap_text_hard_splits_long_tokens() {
        assert_eq!(
            wrap_text("abcdefghij", 0, 4),
            lines(&["abcd", "efgh", "ij"])
        );
        assert_eq!(
            wrap_text("hi abcdefghij", 0, 4),
            lines(&["hi", "abcd", "efgh", "ij"])
        );
    }

    #[test]
    fn wrap_text_preserves_newlines() {
        assert_eq!(wrap_text("a\nb\nc", 1, 10), lines(&[" a", " b", " c"]));
        assert_eq!(wrap_text("a\n\nc", 0, 10), lines(&["a", "", "c"]));
    }

    #[test]
    fn shorten_context_formats_sizes() {
        assert_eq!(shorten_context(0), "—");
        assert_eq!(shorten_context(999), "999");
        assert_eq!(shorten_context(1_000), "1K");
        assert_eq!(shorten_context(1_500), "1.5K");
        assert_eq!(shorten_context(200_000), "200K");
        assert_eq!(shorten_context(1_000_000), "1M");
        assert_eq!(shorten_context(1_200_000), "1.2M");
        assert_eq!(shorten_context(1_000_000_000), "1B");
    }

    #[test]
    fn gradient_helpers_hit_endpoints() {
        // Generic helper: exact endpoints, clamped past the right edge.
        assert_eq!(
            grad_row(0, 11, Palette::warn(), Palette::bg()).bg,
            Some(Palette::warn())
        );
        assert_eq!(
            grad_row(10, 11, Palette::warn(), Palette::bg()).bg,
            Some(Palette::bg())
        );
        assert_eq!(
            grad_row(99, 11, Palette::warn(), Palette::bg()).bg,
            Some(Palette::bg())
        );
        assert_eq!(
            grad_row(3, 1, Palette::warn(), Palette::bg()).bg,
            Some(Palette::warn())
        );
        // Amber running bar: #C9A96A -> bg.
        assert_eq!(grad_amber(0, 11).bg, Some(Palette::warn()));
        assert_eq!(grad_amber(10, 11).bg, Some(Palette::bg()));
        // Ember: accent -> bg.
        assert_eq!(grad_ember(0, 11).bg, Some(Palette::accent()));
        assert_eq!(grad_ember(10, 11).bg, Some(Palette::bg()));
        // Midpoint of amber lerp sits strictly between the endpoints.
        match grad_amber(5, 11).bg {
            Some(Color::Rgb(mr, _, _)) => {
                assert!(mr > 0x14 && mr < 0xC9, "mid red {mr:#x} not between ends");
            }
            other => panic!("expected Rgb bg, got {other:?}"),
        }
    }

    #[test]
    fn anim_frame_and_spin_glyph_cycle() {
        assert_eq!(anim_frame(0), 0);
        assert_eq!(anim_frame(1), 0);
        assert_eq!(anim_frame(2), 1);
        assert_eq!(anim_frame(8), 4);
        assert_eq!(anim_frame(10), 0);
        assert_eq!(spin_glyph(0), "◌");
        assert_eq!(spin_glyph(2), "◍");
        assert_eq!(spin_glyph(4), "◐");
        assert_eq!(spin_glyph(6), "◑");
        assert_eq!(spin_glyph(8), "◒");
        assert_eq!(spin_glyph(10), "◓");
        assert_eq!(spin_glyph(12), "◌");
    }

    #[test]
    fn format_tokens_compact_counts() {
        assert_eq!(format_tokens(0), "0");
        assert_eq!(format_tokens(999), "999");
        assert_eq!(format_tokens(521_500), "521.5K");
        assert_eq!(format_tokens(1_200_000), "1.2M");
        assert_eq!(format_tokens(200_000), "200K");
    }

    #[test]
    fn format_price_formats_per_million() {
        assert_eq!(format_price(None), "—");
        assert_eq!(format_price(Some(0.0)), "$0.00/M");
        assert_eq!(format_price(Some(1.5)), "$1.50/M");
        assert_eq!(format_price(Some(12.0)), "$12.00/M");
    }
}
