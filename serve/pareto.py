"""Pure-Python Pareto frontier selector and SVG chart renderer (`$0` zero-extra-deps, §D1)."""

from __future__ import annotations

import html
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field


class ParetoPoint(BaseModel):
    """Single serving configuration outcome on `(cost, p95_latency, quality)` axes."""

    label: str
    cost_usd_per_1k_queries: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    exact_accuracy: float = Field(ge=0.0, le=1.0)
    is_offline_sim: bool = False


def compute_pareto_frontier(points: Sequence[ParetoPoint]) -> list[ParetoPoint]:
    """Return non-dominated points maximizing accuracy while minimizing cost and p95 latency."""
    frontier: list[ParetoPoint] = []
    for cand in points:
        dominated = False
        for other in points:
            if other is cand:
                continue
            no_worse = (
                other.cost_usd_per_1k_queries <= cand.cost_usd_per_1k_queries
                and other.p95_latency_ms <= cand.p95_latency_ms
                and other.exact_accuracy >= cand.exact_accuracy
            )
            strictly_better = (
                other.cost_usd_per_1k_queries < cand.cost_usd_per_1k_queries
                or other.p95_latency_ms < cand.p95_latency_ms
                or other.exact_accuracy > cand.exact_accuracy
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(cand)
    return sorted(frontier, key=lambda p: p.cost_usd_per_1k_queries)


def render_pareto_svg(
    points: Sequence[ParetoPoint],
    out_path: Path,
    *,
    title: str = "Cost vs p95 Latency Pareto Frontier",
    subtitle: str = "Offline DEV Simulation (not live GPU throughput)",
) -> Path:
    """Render clean static SVG scatter + frontier polyline to `out_path`."""
    width, height = 760, 460
    pad_l, pad_r, pad_t, pad_b = 76, 44, 64, 68
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    max_cost = max((p.cost_usd_per_1k_queries for p in points), default=1.0) * 1.15
    max_lat = max((p.p95_latency_ms for p in points), default=1000.0) * 1.15
    max_cost = max(max_cost, 1e-6)
    max_lat = max(max_lat, 1.0)

    def _px(cost: float) -> float:
        return pad_l + (cost / max_cost) * plot_w

    def _py(lat: float) -> float:
        return pad_t + plot_h - (lat / max_lat) * plot_h

    frontier_labels = {p.label for p in compute_pareto_frontier(points)}
    frontier_sorted = sorted(
        (p for p in points if p.label in frontier_labels),
        key=lambda p: p.cost_usd_per_1k_queries,
    )

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="ui-sans-serif, system-ui, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{pad_l}" y="28" font-size="16" font-weight="700" fill="#0f172a">'
        f"{html.escape(title)}</text>",
        f'<text x="{pad_l}" y="46" font-size="11" fill="#475569">{html.escape(subtitle)}</text>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" '
        'stroke="#cbd5e1" stroke-width="1.5"/>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" '
        f'y2="{pad_t + plot_h}" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 16}" font-size="12" '
        'text-anchor="middle" fill="#334155">Estimated Cost ($ / 1K queries)</text>',
        f'<text x="20" y="{pad_t + plot_h / 2:.1f}" font-size="12" text-anchor="middle" '
        f'transform="rotate(-90 20 {pad_t + plot_h / 2:.1f})" fill="#334155">'
        "p95 Latency (ms)</text>",
    ]

    if len(frontier_sorted) >= 2:
        pts_attr = " ".join(
            f"{_px(p.cost_usd_per_1k_queries):.1f},{_py(p.p95_latency_ms):.1f}"
            for p in frontier_sorted
        )
        lines.append(
            f'<polyline fill="none" stroke="#0ea5e9" stroke-width="2" '
            f'stroke-dasharray="5,4" points="{pts_attr}"/>'
        )

    for p in points:
        cx = _px(p.cost_usd_per_1k_queries)
        cy = _py(p.p95_latency_ms)
        on_front = p.label in frontier_labels
        fill = "#0284c7" if on_front else "#94a3b8"
        lines.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7" fill="{fill}" stroke="#0f172a" '
            'stroke-width="1"/>'
        )
        cap = (
            f"{p.label} (acc={p.exact_accuracy:.1%}, "
            f"${p.cost_usd_per_1k_queries:.2f}, {p.p95_latency_ms:.0f}ms)"
        )
        lines.append(
            f'<text x="{min(cx + 10, width - 190):.1f}" y="{max(cy - 8, pad_t + 14):.1f}" '
            f'font-size="11" fill="#0f172a">{html.escape(cap)}</text>'
        )

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
