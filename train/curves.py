"""Pure-Python SVG chart renderers for reward ablations and decomposed GRPO curves (§C2-C3)."""

from __future__ import annotations

import html
from collections.abc import Sequence
from typing import Any


def render_ablation_margins_svg(
    summary_rows: Sequence[dict[str, Any]],
    *,
    title: str = "C3 Reward Ablation: Honest Reference vs Best Degenerate Policy (DEV)",
    subtitle: str = "Offline verifier audit (n=500 DEV tasks); negative margin = reward hack wins",
) -> str:
    """Render an SVG comparison bar chart of honest-over-degenerate margin per ablation mode."""
    w, h = 760, 320
    pad_l, pad_r, pad_t, pad_b = 170, 50, 68, 42
    plot_w = w - pad_l - pad_r
    rows = list(summary_rows)
    row_h = max(36, int((h - pad_t - pad_b) / max(1, len(rows))))

    vals = [float(r["min_honest_margin"]) for r in rows] + [0.0]
    min_v = min(-0.5, min(vals))
    max_v = max(1.0, max(vals))
    span = max(0.1, max_v - min_v)
    zero_x = pad_l + ((-min_v) / span) * plot_w

    bars: list[str] = []
    for idx, row in enumerate(rows):
        y = pad_t + idx * row_h + 6
        bar_h = max(18, row_h - 14)
        margin = float(row["min_honest_margin"])
        val_x = pad_l + ((margin - min_v) / span) * plot_w
        bx = min(zero_x, val_x)
        bw = max(3.0, abs(val_x - zero_x))
        color = "#34d399" if margin > 0 else "#f87171"
        mode_lbl = html.escape(str(row["mode"]))
        bars.append(
            f'<text x="{pad_l - 12}" y="{y + bar_h * 0.65:.1f}" text-anchor="end" '
            f'fill="#e2e8f0" font-size="12">{mode_lbl}</text>'
            f'<rect x="{bx:.1f}" y="{y}" width="{bw:.1f}" height="{bar_h}" '
            f'rx="4" fill="{color}" />'
            f'<text x="{max(val_x, zero_x) + 8:.1f}" y="{y + bar_h * 0.65:.1f}" '
            f'fill="#cbd5e1" font-size="11">{margin:+.4f}</text>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)}">'
        f'<rect width="{w}" height="{h}" rx="10" fill="#0f172a" />'
        f'<text x="20" y="28" fill="#f8fafc" font-size="15" font-weight="bold">'
        f"{html.escape(title)}</text>"
        f'<text x="20" y="46" fill="#94a3b8" font-size="11">{html.escape(subtitle)}</text>'
        f'<line x1="{zero_x:.1f}" y1="{pad_t}" x2="{zero_x:.1f}" y2="{h - pad_b}" '
        'stroke="#64748b" stroke-dasharray="4 3" />'
        f"{''.join(bars)}"
        "</svg>"
    )


def render_training_curves_svg(
    step_logs: Sequence[dict[str, Any]],
    *,
    title: str = "GRPO Component Curves",
) -> str:
    """Render multi-series SVG lines for `total_reward`, `exact`, `citation`, and `abstention`."""
    w, h = 720, 300
    pad_l, pad_r, pad_t, pad_b = 56, 150, 52, 40
    plot_w, plot_h = w - pad_l - pad_r, h - pad_t - pad_b
    rows = list(step_logs)
    series_cfg = (
        ("total_reward", "#38bdf8"),
        ("answer_exact", "#34d399"),
        ("citation_valid", "#fbbf24"),
        ("abstention_correct", "#c084fc"),
    )

    if not rows:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">'
            f'<rect width="{w}" height="{h}" fill="#0f172a" />'
            '<text x="24" y="48" fill="#e2e8f0">No training steps recorded yet.</text></svg>'
        )

    max_step = max(1, max(int(r.get("step", i)) for i, r in enumerate(rows)))
    all_vals = [float(r.get(k, 0.0)) for r in rows for k, _ in series_cfg] + [0.0, 1.0]
    min_y, max_y = min(all_vals), max(all_vals)
    span_y = max(0.1, max_y - min_y)

    lines_svg: list[str] = []
    legend_svg: list[str] = []
    for s_idx, (key, color) in enumerate(series_cfg):
        pts: list[str] = []
        for idx, r in enumerate(rows):
            sx = pad_l + (int(r.get("step", idx)) / max_step) * plot_w
            sy = pad_t + (1.0 - ((float(r.get(key, 0.0)) - min_y) / span_y)) * plot_h
            pts.append(f"{sx:.1f},{sy:.1f}")
        lines_svg.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(pts)}" />'
        )
        ly = pad_t + s_idx * 22
        legend_svg.append(
            f'<rect x="{w - pad_r + 14}" y="{ly}" width="12" height="12" fill="{color}" />'
            f'<text x="{w - pad_r + 32}" y="{ly + 10}" fill="#e2e8f0" font-size="11">{key}</text>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}">'
        f'<rect width="{w}" height="{h}" rx="10" fill="#0f172a" />'
        f'<text x="20" y="28" fill="#f8fafc" font-size="14" font-weight="bold">'
        f"{html.escape(title)}</text>"
        f'<line x1="{pad_l}" y1="{h - pad_b}" x2="{w - pad_r}" y2="{h - pad_b}" '
        'stroke="#475569" />'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{h - pad_b}" stroke="#475569" />'
        f"{''.join(lines_svg)}{''.join(legend_svg)}</svg>"
    )
