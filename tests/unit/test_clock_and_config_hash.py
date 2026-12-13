"""Unit tests for deterministic `Clock` anchoring (Z2.1)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pytest

from gdelt_intel.agent.compaction import maybe_compact_thread
from gdelt_intel.agent.nodes import plan_tools_node
from gdelt_intel.agent.state import AgentDeps, AgentState
from gdelt_intel.auth.context import RequestAuthContext
from gdelt_intel.clock import FixedClock, SystemClock, build_eval_clock
from gdelt_intel.config import Settings
from gdelt_intel.retrieval.query_parser import parse_query_filters


@pytest.mark.unit
def test_clock_and_query_parser_anchoring() -> None:
    anchor = dt.date(2026, 12, 9)
    fixed = FixedClock(anchor)
    assert fixed.today() == anchor
    assert fixed.now() == dt.datetime(2026, 12, 9, 23, 59, 59, tzinfo=dt.UTC)

    parsed_fixed = parse_query_filters("Protests in the last 48 hours in Spain", clock=fixed)
    assert parsed_fixed.date_from == dt.date(2026, 12, 7)
    assert parsed_fixed.date_to == dt.date(2026, 12, 9)
    assert parsed_fixed.countries == ["ES"]

    alt = FixedClock(dt.date(2027, 4, 15))
    parsed_alt = parse_query_filters("Protests in the last 48 hours in Spain", clock=alt)
    assert parsed_alt.date_from == dt.date(2027, 4, 13)
    assert parsed_alt.date_to == dt.date(2027, 4, 15)

    sys_clock = SystemClock()
    parsed_sys = parse_query_filters("Events yesterday in Brazil", clock=sys_clock)
    expected_yday = sys_clock.today() - dt.timedelta(days=1)
    assert parsed_sys.date_from == expected_yday
    assert parsed_sys.date_to == expected_yday


@pytest.mark.unit
def test_build_eval_clock_fails_fast_without_reference_date() -> None:
    cfg_none = Settings(_env_file=None, eval_reference_date=None)
    with pytest.raises(ValueError, match="EVAL_REFERENCE_DATE"):
        build_eval_clock(cfg_none)

    cfg_env = Settings(_env_file=None, eval_reference_date=dt.date(2026, 12, 9))
    assert build_eval_clock(cfg_env).today() == dt.date(2026, 12, 9)
    assert build_eval_clock(cfg_none, cli_date="2026-12-08").today() == dt.date(2026, 12, 8)


@pytest.mark.unit
async def test_plan_tools_metrics_fallback_uses_active_clock_seven_day_window() -> None:
    auth_ctx = RequestAuthContext(tenant_id="global_public", role="public", user_id="u-clk")
    fixed_eval = FixedClock(dt.date(2026, 12, 9))
    deps_eval = AgentDeps(
        auth_ctx=auth_ctx,
        mcp_client=object(),
        settings=Settings(_env_file=None),
        clock=fixed_eval,
        reference_date=fixed_eval.today(),
    )
    state: AgentState = {
        "question": "How many events occurred in India?",
        "intent": {
            "task": "metrics",
            "query_rewrite": "How many events in India?",
            "countries": ["IN"],
        },
        "budgets": {},
        "flags": {},
    }
    res_eval: dict[str, Any] = await plan_tools_node(state, {"configurable": {"deps": deps_eval}})
    args_eval = res_eval["plan"][0]["arguments"]
    assert args_eval["date_from"] == "2026-12-03"
    assert args_eval["date_to"] == "2026-12-09"

    fixed_prod = FixedClock(dt.date(2027, 2, 10))
    deps_prod = AgentDeps(
        auth_ctx=auth_ctx,
        mcp_client=object(),
        settings=Settings(_env_file=None),
        clock=fixed_prod,
    )
    res_prod: dict[str, Any] = await plan_tools_node(state, {"configurable": {"deps": deps_prod}})
    args_prod = res_prod["plan"][0]["arguments"]
    assert args_prod["date_from"] == "2027-02-04"
    assert args_prod["date_to"] == "2027-02-10"


@pytest.mark.unit
async def test_compaction_respects_clock_reference_date() -> None:
    turns = [
        {"role": "user", "content": "Protests in Kenya in the last 48 hours " + ("detail " * 180)},
        {"role": "assistant", "content": "Summary " * 120},
        {"role": "user", "content": "Follow up?"},
        {"role": "assistant", "content": "Done."},
    ]
    summary, _recent, compacted = await maybe_compact_thread(
        turns,
        max_tokens=100,
        keep_recent=2,
        reference_date=dt.date(2027, 5, 10),
    )
    assert compacted is True
    assert summary["date_window"]["from"] == "2027-05-08"
    assert summary["date_window"]["to"] == "2027-05-10"


@pytest.mark.unit
def test_date_literal_lint_blocking_on_repo() -> None:
    from scripts.date_literal_lint import lint_date_literals

    repo_root = Path(__file__).resolve().parents[2]
    assert lint_date_literals(repo_root) == []
