"""Unit tests for Part A: crash-safe checkpoint/resume, Gemini judge transport retries,
and v2.5 `config_summary` preservation.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from evals.run_v03_eval import _run_pass1_queries, _run_pass2_judging
from evals.schemas import GoldenItem, ItemAuth

from gdelt_intel.auth.tokens import ensure_keypair
from gdelt_intel.config import Settings
from gdelt_intel.llm import GeminiLLMClient, LLMUsage, PricingCatalog


def _make_items(n: int = 4) -> list[GoldenItem]:
    return [
        GoldenItem(
            qid=f"q{i}",
            split="dev",
            category="doc_fact",
            question=f"Question number {i}?",
            auth=ItemAuth(tenant_id="acme_corp", role="analyst"),
            expected_behavior="answer",
            expected_claims=[f"Claim {i}"],
            created_by="test",
        )
        for i in range(1, n + 1)
    ]


@pytest.mark.unit
async def test_gemini_retries_transport_and_timeout_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_mock = AsyncMock(return_value=None)
    monkeypatch.setattr("gdelt_intel.llm.gemini.asyncio.sleep", sleep_mock)

    calls = 0

    class _FlakyModels:
        async def generate_content(self, **_kwargs: object) -> object:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise httpx.RemoteProtocolError("Server disconnected")
            if calls == 2:
                raise TimeoutError("Read timed out")
            return SimpleNamespace(
                text="ok",
                candidates=[],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=10,
                    cached_content_token_count=0,
                    candidates_token_count=5,
                    thoughts_token_count=0,
                ),
            )

    fake_genai = SimpleNamespace(aio=SimpleNamespace(models=_FlakyModels()))
    cli = GeminiLLMClient(model="gemini-3.1-flash-lite", max_retries=4, client=fake_genai)
    text, usage = await cli.generate_text(prompt="hello")
    assert text == "ok"
    assert usage.input_tokens == 10
    assert calls == 3
    assert sleep_mock.await_count == 2

    class _AlwaysDownModels:
        async def generate_content(self, **_kwargs: object) -> object:
            raise ConnectionResetError("connection dropped")

    cli_down = GeminiLLMClient(
        model="gemini-3.1-flash-lite",
        max_retries=2,
        client=SimpleNamespace(aio=SimpleNamespace(models=_AlwaysDownModels())),
    )
    with pytest.raises(ConnectionResetError):
        await cli_down.generate_text(prompt="hello")


@pytest.mark.unit
async def test_pass1_checkpoint_and_resume_never_calls_model_twice(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    priv = tmp_path / "k.pem"
    jwks = tmp_path / "j.json"
    ensure_keypair(priv, jwks)
    monkeypatch.setattr("evals.run_v03_eval._hydrate_eval_chunks", AsyncMock(return_value=[]))

    ckpt = tmp_path / "ckpt.pass1.jsonl"
    calls: list[str] = []
    fail_on_first_q3 = True

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal fail_on_first_q3
        body = json.loads(req.content.decode("utf-8"))
        qid = str(body["conversation_id"])
        calls.append(qid)
        if qid == "q3" and fail_on_first_q3:
            fail_on_first_q3 = False
            raise httpx.RemoteProtocolError("lost connection mid-pass1")
        return httpx.Response(
            200,
            json={
                "thread_id": f"t-{qid}",
                "retrieved": [],
                "abstained": False,
                "answer": {"rendered_text": f"ans-{qid}", "citations": []},
                "budgets": {
                    "input_tokens": 1000,
                    "output_tokens": 100,
                    "thinking_tokens": 0,
                    "cached_input_tokens": 0,
                },
                "flags": {"last_stop_reason": "stop"},
            },
        )

    items = _make_items(4)
    cfg = Settings(
        _env_file=None,
        llm_provider="openai",
        llm_model="gpt-6.2-sol",
        auth_private_key_path=priv,
        auth_jwks_path=jwks,
    )
    catalog = PricingCatalog.load(Path("config/pricing.yaml"))

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_handler), base_url="http://api.test"
    ) as hc:
        with pytest.raises(httpx.RemoteProtocolError):
            await _run_pass1_queries(
                items=items,
                client=hc,
                cfg=cfg,
                priv_path=priv,
                jwks_path=jwks,
                rconn=object(),  # type: ignore[arg-type]
                catalog=catalog,
                gen_model_name="gpt-6.2-sol",
                created_threads=[],
                max_cost_usd=None,
                checkpoint_path=ckpt,
                resume=False,
            )
        assert calls == ["q1", "q2", "q3"]
        saved_lines = [
            line for line in ckpt.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        assert len(saved_lines) == 2

        rows, cost, stopped, _ = await _run_pass1_queries(
            items=items,
            client=hc,
            cfg=cfg,
            priv_path=priv,
            jwks_path=jwks,
            rconn=object(),  # type: ignore[arg-type]
            catalog=catalog,
            gen_model_name="gpt-6.2-sol",
            created_threads=[],
            max_cost_usd=None,
            checkpoint_path=ckpt,
            resume=True,
        )
    # q1 and q2 were reused from disk; only q3 and q4 were requested on resume.
    assert calls == ["q1", "q2", "q3", "q3", "q4"]
    assert [r[0].qid for r in rows] == ["q1", "q2", "q3", "q4"]
    assert stopped is False
    expected_single = 0.001 * 2.00 + 0.0001 * 10.00
    assert cost == pytest.approx(4 * expected_single)


@pytest.mark.unit
async def test_pass2_judge_checkpoint_and_resume_skips_already_judged(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    items = _make_items(4)
    pass1_rows = [
        (
            it,
            {
                "answer": {"rendered_text": f"ans-{it.qid}", "citations": []},
                "abstained": False,
                "retrieved": [],
                "flags": {},
            },
            [],
            100.0,
            LLMUsage(model="gpt-6.2-sol", input_tokens=100, output_tokens=20),
            0.0004,
        )
        for it in items
    ]
    ckpt = tmp_path / "ckpt.pass2.jsonl"
    faith_calls: list[str] = []
    corr_calls: list[str] = []
    drop_q3 = True

    async def _fake_faith(_llm: object, *, question: str, **_kw: object) -> tuple[object, LLMUsage]:
        nonlocal drop_q3
        faith_calls.append(question)
        if "3" in question and drop_q3:
            drop_q3 = False
            raise httpx.RemoteProtocolError("judge dropped")
        return (
            SimpleNamespace(supported=True, reason="ok", unsupported_claims=[]),
            LLMUsage(model="gemini-3.1-flash-lite", input_tokens=100, output_tokens=10),
        )

    async def _fake_corr(_llm: object, *, question: str, **_kw: object) -> tuple[object, LLMUsage]:
        corr_calls.append(question)
        return (
            SimpleNamespace(correct=True, reason="ok"),
            LLMUsage(model="gemini-3.1-flash-lite", input_tokens=100, output_tokens=10),
        )

    monkeypatch.setattr("evals.run_v03_eval.judge_faithfulness", _fake_faith)
    monkeypatch.setattr("evals.run_v03_eval.judge_answer_correctness", _fake_corr)

    cfg = Settings(_env_file=None, judge_provider="vertex", judge_model="gemini-3.1-flash-lite")
    catalog = PricingCatalog.load(Path("config/pricing.yaml"))

    with pytest.raises(httpx.RemoteProtocolError):
        await _run_pass2_judging(
            pass1_rows=pass1_rows,
            cfg=cfg,
            judge_llm=object(),
            catalog=catalog,
            secrets=[],
            max_cost_usd=None,
            pass1_cost_usd=0.0016,
            stopped_early_cost_cap=False,
            cost_cap_stopped_at_qid=None,
            checkpoint_path=ckpt,
            resume=False,
        )
    saved_lines = [line for line in ckpt.read_text(encoding="utf-8").splitlines() if line.strip()]
    saved_qids = {json.loads(line)["qid"] for line in saved_lines}
    assert saved_qids
    faith_calls.clear()
    corr_calls.clear()

    records, total_cost, stopped, _ = await _run_pass2_judging(
        pass1_rows=pass1_rows,
        cfg=cfg,
        judge_llm=object(),
        catalog=catalog,
        secrets=[],
        max_cost_usd=None,
        pass1_cost_usd=0.0016,
        stopped_early_cost_cap=False,
        cost_cap_stopped_at_qid=None,
        checkpoint_path=ckpt,
        resume=True,
    )
    assert [r.qid for r in records] == ["q1", "q2", "q3", "q4"]
    assert stopped is False
    # Saved qids were NOT re-judged on resume.
    for q in saved_qids:
        idx = q.removeprefix("q")
        assert all(idx not in fq for fq in faith_calls)
        assert all(idx not in cq for cq in corr_calls)
    assert len(corr_calls) == 4 - len(saved_qids)
    assert total_cost > 0.0016


@pytest.mark.unit
def test_score_v25_preserves_config_summary_and_checkpoints_gitignored(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import asyncio

    from scripts.score_v25_with_v26_rules import _rescore_async

    monkeypatch.setattr(
        "scripts.score_v25_with_v26_rules.Settings",
        lambda: Settings(
            _env_file=None, judge_provider="vertex", judge_model="gemini-3.1-flash-lite"
        ),
    )
    monkeypatch.setattr(
        "scripts.score_v25_with_v26_rules.build_judge_llm_client",
        lambda _cfg: SimpleNamespace(model_name="gemini-3.1-flash-lite"),
    )

    # Verify .cache/eval_checkpoints/ is ignored by git.
    git_bin = shutil.which("git")
    assert git_bin is not None
    ig = subprocess.run(  # noqa: S603
        [git_bin, "check-ignore", ".cache/eval_checkpoints/test.pass1.jsonl"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ig.returncode == 0

    raw_pq = tmp_path / "raw.jsonl"
    raw_pq.write_text("", encoding="utf-8")
    ds = tmp_path / "ds.jsonl"
    ds.write_text("", encoding="utf-8")
    raw_rep = tmp_path / "raw.json"
    expected_summary = {"embedding_model": "BAAI/bge-small-en-v1.5", "prompt_version": "v2.0-z3.1"}
    raw_rep.write_text(
        json.dumps(
            {
                "run_id": "v2.5_test",
                "version": "v2.5",
                "git_sha": "c469acb",
                "config_hash": "deadbeef",
                "config_summary": expected_summary,
                "dataset": {"name": "golden_v2", "version": "2.0.0", "split": "dev", "sha256": "x"},
                "corpus": {"snapshot_id": "snap_v2", "documents": 10, "chunks": 10},
                "environment": {"llm_model": "gemini-3.5-flash-lite"},
                "per_query_file": str(raw_pq),
                "agent_stats": {},
            }
        ),
        encoding="utf-8",
    )
    args = SimpleNamespace(
        raw_report=raw_rep,
        raw_per_query=raw_pq,
        dataset=ds,
        out_dir=tmp_path / "out",
        database_name="gdelt_rag_v2",
        max_judge_cost_usd=0.25,
        db_statement_timeout_ms=15000,
        mcp_tool_timeout_sec=20.0,
        llm_timeout_sec=120,
        harness_run_timeout_sec=180,
    )
    res = asyncio.run(_rescore_async(args))
    assert res["report"]["config_summary"] == expected_summary
    assert res["report"]["git_sha"] == "c469acb"
