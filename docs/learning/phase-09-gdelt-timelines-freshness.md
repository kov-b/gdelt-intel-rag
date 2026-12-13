# Learning Note #9 — GDELT Specialization: Timelines, Freshness SLO & Real-Use Traces

**Phase:** 9 (`v1.1.0`) · **Date:** 2026-12-13

---

## 1. Why Kendall Tau Is the Right Metric for Timeline Ordering

Exact-match accuracy on an ordered list of dates over-penalizes small transpositions (e.g., swapping two adjacent days in a 6-day sequence drops exact sequence match to `0` while five of six steps are informative), whereas Kendall rank correlation ($\tau \in [-1, 1]$) measures pairwise chronological concordance across all $\binom{n}{2}$ date pairs:

$$\tau = \frac{C - D}{\frac{1}{2}n(n-1)}$$

- $\tau = 1.0$: every emitted pair $(e_i, e_j)$ with $i < j$ obeys $e_i.\text{date} \le e_j.\text{date}$.
- $\tau = -1.0$: completely reversed chronology.
- Combined with per-entry `date_accuracy` ($\pm 1$ day against SQL gold event dates) and `verify_citations` sorting/filtering in `src/gdelt_intel/agent/guardrails.py`, Kendall tau prevents a model from achieving high prose fluency while scrambling event causality.

---

## 2. Why Freshness Must Be Measured From `DATEADDED` (`events.date_added`) Instead of `SQLDATE` (`events.event_date`)

- **`SQLDATE` (`event_date`)** is the *narrative occurrence date* extracted from the news article text. Retroactive analyses, anniversaries, or historical background references frequently carry `SQLDATE` values months or years earlier than publication (our 72-hour snapshot includes `event_date` rows back to `2025-12-06`!). Measuring pipeline latency against `SQLDATE` conflates reporting hindsight with ingestion delay.
- **`DATEADDED` (`date_added`)** is the exact UTC timestamp (`YYYYMMDDHHMMSS`) when GDELT published the event row into the 15-minute feed. Measuring `events.ingested_at - events.date_added` isolates true pipeline freshness lag: source publish $\to$ zip fetch $\to$ MD5 verify $\to$ ONNX embed $\to$ PostgreSQL `UPSERT`.
- Separately, comparing `TimelineEntry.date` to cited chunk `event_date` uses an explicit `±1 day` (`TIMELINE_DATE_LAG_DAYS=1`) UTC rollover rule because an event reported late in UTC often shifts one calendar day between article dateline and `SQLDATE`.

---

## 3. What 105 Real-Use L3 Traces Revealed That `golden_v1.0.0` Missed

1. **Polymorphic Output Schema Coupling (`53/105` traces impacted):** Static single-task `golden_v1.0.0` lookups never exposed that adding `timeline_entries` to the same `CitationResponse` schema used for `lookup`/`compare` caused `gemini-3.5-flash-lite` to populate *both* `sentences` and `timeline_entries` simultaneously. That doubled serialized JSON size and caused `23/105` (`21.9%`) hard `Invalid JSON: EOF` truncations (`provider_unavailable`), plus `30/105` (`28.6%`) non-timeline queries rendering unexpected timeline bullets.
2. **Mutual-Exclusion Prompting + Guardrail Task Scope:** Explicitly instructing `timeline_entries=[]` for non-timeline prompts, `sentences=[]` for `timeline` prompts, raising `max_output_tokens` (`1000`/`1600`), and restricting `verify_citations` auto-timeline fallback to `not response.sentences` eliminated the truncation spike without breaking checkpoint or schema compatibility.
3. **Follow-Up Intent Brittle Keyword Boundaries:** Real multi-turn follow-up phrasing (*"And how many total events were recorded..."*) slipped past exact `"how many events"` keyword detection, highlighting the need for token-gap regexes rather than rigid substring matches.
4. **Operational Verification (`verify_citations` + Fail-Closed Abstention Works):** Despite `23` truncated JSON generations and `5` adversarial RBAC/injection probes across 105 live queries, zero hallucinated citations, zero unverified `timeline_entry` SSE events, and zero cross-tenant leaks escaped `verify_citations` or RLS.
