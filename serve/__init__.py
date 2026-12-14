"""Phase D serving benchmark, prefix caching, constrained decoding, and offline cascade sim."""

from serve.constrained import build_citation_response_schema, build_openai_structured_payload
from serve.pareto import ParetoPoint, compute_pareto_frontier, render_pareto_svg
from serve.prompt_prefix import build_prefix_cached_messages, measure_prefix_reuse

__all__ = [
    "ParetoPoint",
    "build_citation_response_schema",
    "build_openai_structured_payload",
    "build_prefix_cached_messages",
    "compute_pareto_frontier",
    "measure_prefix_reuse",
    "render_pareto_svg",
]
