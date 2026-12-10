"""FastAPI gateway with health checks, JWT identity, /query, AG-UI /stream, and local Demo UI."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import redis.asyncio as aioredis
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from gdelt_intel.agent.checkpoint import assert_thread_tenant, make_thread_id, open_checkpointer
from gdelt_intel.agent.graph import build_agent_graph
from gdelt_intel.agent.state import AgentDeps, AgentState
from gdelt_intel.api.agui_stream import stream_agent_run
from gdelt_intel.auth.context import RequestAuthContext, Role
from gdelt_intel.auth.exchange import exchange_api_to_mcp_token
from gdelt_intel.auth.tokens import AuthError, TokenVerifier, ensure_keypair, mint_token
from gdelt_intel.config import Settings
from gdelt_intel.db.pool import DatabasePools
from gdelt_intel.llm import build_llm_client
from gdelt_intel.logging import configure_logging, get_logger
from gdelt_intel.mcp_client.client import MCPClient

_DEMO_IDENTITIES: dict[str, tuple[str, Role, str]] = {
    "global_public:public": ("global_public", "public", "demo-public"),
    "acme_corp:public": ("acme_corp", "public", "demo-acme-public"),
    "acme_corp:analyst": ("acme_corp", "analyst", "demo-acme-analyst"),
    "acme_corp:restricted": ("acme_corp", "restricted", "demo-acme-restricted"),
    "beta_bank:analyst": ("beta_bank", "analyst", "demo-beta-analyst"),
    "beta_bank:restricted": ("beta_bank", "restricted", "demo-beta-restricted"),
}

_DEFAULT_UI_PATH = Path(__file__).resolve().parents[3] / "web" / "index.html"


class HealthResponse(BaseModel):
    """Dependency health response with zero secret or DSN leakage."""

    status: str
    dependencies: dict[str, str]


class WhoAmIResponse(BaseModel):
    """Verified identity claims returned by /whoami."""

    tenant_id: str
    role: Role
    user_id: str


class QueryRequest(BaseModel):
    """Request body accepted by `/query` and `/stream`."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=1000)
    conversation_id: str = Field(default="default", min_length=1, max_length=128)
    thread_id: str | None = Field(default=None, max_length=256)


class QueryResponse(BaseModel):
    """Structured JSON output returned by `/query`."""

    run_id: str
    thread_id: str
    answer: dict[str, Any]
    abstained: bool
    abstain_reason: str
    data_as_of: str
    budgets: dict[str, Any]
    retrieved: list[dict[str, Any]]
    artifact_handles: list[str] = Field(default_factory=list)
    flags: dict[str, Any]


class DevTokenRequest(BaseModel):
    """Local-only demo identity selector (`APP_ENV=local`)."""

    model_config = ConfigDict(extra="forbid")

    identity: str = "acme_corp:analyst"


async def _check_postgres(pools: DatabasePools) -> str:
    try:
        async with asyncio.timeout(1.0):
            async with pools.reader.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("SELECT 1")
                    await cur.fetchone()
        return "ok"
    except Exception:
        return "unavailable"


async def _check_redis(redis_client: aioredis.Redis) -> str:
    try:
        async with asyncio.timeout(1.0):
            pong = await redis_client.ping()
        return "ok" if pong else "unavailable"
    except Exception:
        return "unavailable"


def _extract_raw_bearer(authorization: str | None) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return authorization.removeprefix("Bearer ").strip()


def get_auth_context(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> RequestAuthContext:
    """Extract and verify the Bearer JWT exclusively from the Authorization header (S1)."""
    token = _extract_raw_bearer(authorization)
    verifier: TokenVerifier = request.app.state.token_verifier
    try:
        return verifier.verify(token)
    except AuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def create_app(
    settings: Settings | None = None,
    *,
    llm_client: Any = None,
    mcp_client_factory: Callable[[str, RequestAuthContext], Any] | None = None,
    reranker: Any = None,
    checkpointer: Any = None,
    max_concurrent_runs: int = 8,
    keepalive_interval_sec: float = 15.0,
    ui_path: Path | None = None,
) -> FastAPI:
    """Construct the FastAPI app with Postgres/Redis health, `/query`, `/stream`, and `/ui`."""
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        configure_logging(cfg.log_level)
        logger = get_logger("gdelt_intel.api")

        if cfg.app_env in ("local", "ci") and not cfg.auth_jwks_path.exists():
            ensure_keypair(cfg.auth_private_key_path, cfg.auth_jwks_path)

        application.state.settings = cfg
        application.state.token_verifier = TokenVerifier(
            jwks_path=cfg.auth_jwks_path,
            expected_issuer=cfg.auth_issuer,
            expected_audience=cfg.auth_audience_api,
        )
        pools = DatabasePools(cfg)
        await pools.open()
        redis_client = aioredis.from_url(
            cfg.redis_url.get_secret_value(),
            socket_connect_timeout=1.0,
            socket_timeout=1.0,
            decode_responses=True,
        )
        application.state.db_pools = pools
        application.state.redis = redis_client
        application.state.llm_client = llm_client
        application.state.mcp_client_factory = mcp_client_factory
        application.state.reranker = reranker
        application.state.checkpointer = checkpointer
        application.state.active_runs = 0
        application.state.max_concurrent_runs = max_concurrent_runs
        application.state.keepalive_interval_sec = keepalive_interval_sec
        logger.info("api_started", app_env=cfg.app_env)
        try:
            yield
        finally:
            await redis_client.aclose()
            await pools.close()
            logger.info("api_stopped")

    app = FastAPI(
        title="gdelt-intel-rag",
        version="0.3.0",
        lifespan=lifespan,
    )

    def _try_acquire_slot() -> Callable[[], None]:
        active = int(app.state.active_runs)
        limit = int(app.state.max_concurrent_runs)
        if active >= limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Agent concurrency limit reached; retry shortly.",
                headers={"Retry-After": "5"},
            )
        app.state.active_runs = active + 1

        released = False

        def _release() -> None:
            nonlocal released
            if not released:
                released = True
                app.state.active_runs = max(0, int(app.state.active_runs) - 1)

        return _release

    def _resolve_thread_id(req_body: QueryRequest, ctx: RequestAuthContext) -> str:
        user_hash = hashlib.sha256(ctx.user_id.encode("utf-8")).hexdigest()[:16]
        if req_body.thread_id:
            try:
                assert_thread_tenant(req_body.thread_id, ctx)
            except PermissionError as exc:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Cross-tenant thread access denied",
                ) from exc
            return req_body.thread_id
        return make_thread_id(ctx.tenant_id, user_hash, req_body.conversation_id)

    async def _run_agent(
        *,
        req_body: QueryRequest,
        ctx: RequestAuthContext,
        raw_token: str,
        thread_id: str,
        run_id: str,
        event_sink: Callable[[dict[str, Any]], Coroutine[Any, Any, None]] | None = None,
    ) -> AgentState:
        active_llm = app.state.llm_client
        if active_llm is None:
            active_llm = build_llm_client(cfg)
            app.state.llm_client = active_llm

        factory = app.state.mcp_client_factory
        own_client = False
        if factory is not None:
            mcp = factory(raw_token, ctx)
        else:
            mcp_tok, _ctx, _scopes = exchange_api_to_mcp_token(
                api_token=raw_token,
                settings=cfg,
                api_verifier=app.state.token_verifier,
            )
            base_url = str(cfg.mcp_server_url).removesuffix("/mcp").rstrip("/")
            mcp = MCPClient(
                bearer_token=mcp_tok,
                base_url=base_url,
                timeout_sec=cfg.mcp_tool_timeout_sec,
            )
            own_client = True

        deps = AgentDeps(
            auth_ctx=ctx,
            mcp_client=mcp,
            pools=app.state.db_pools,
            llm_client=active_llm,
            reranker=app.state.reranker,
            settings=cfg,
            event_sink=event_sink,
        )

        # Resolve prior turns from checkpointed history if present and carry over compact summary.
        injected_ckpt = app.state.checkpointer
        try:
            if injected_ckpt is not None:
                saver_cm: Any = contextlib.nullcontext(injected_ckpt)
            else:
                saver_cm = open_checkpointer(cfg)

            async with saver_cm as saver:
                graph = build_agent_graph(checkpointer=saver)
                existing_turns: list[dict[str, str]] = []
                existing_summary: dict[str, Any] = {}
                if saver is not None:
                    snap = await saver.aget_tuple({"configurable": {"thread_id": thread_id}})
                    if snap is not None:
                        prev_vals = snap.checkpoint.get("channel_values") or {}
                        existing_turns = list(prev_vals.get("recent_turns") or [])
                        existing_summary = dict(prev_vals.get("history_summary") or {})

                existing_turns.append({"role": "user", "content": req_body.question})
                initial_state: AgentState = {
                    "thread_id": thread_id,
                    "run_id": run_id,
                    "question": req_body.question,
                    "history_summary": existing_summary,
                    "recent_turns": existing_turns,
                }
                result = await graph.ainvoke(
                    initial_state,
                    config={"configurable": {"thread_id": thread_id, "deps": deps}},
                )
                return dict(result)  # type: ignore[return-value]
        finally:
            if own_client and hasattr(mcp, "aclose"):
                await mcp.aclose()

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> JSONResponse:
        pools: DatabasePools = request.app.state.db_pools
        redis_client: aioredis.Redis = request.app.state.redis
        pg_status, redis_status = await asyncio.gather(
            _check_postgres(pools),
            _check_redis(redis_client),
        )
        all_ok = pg_status == "ok" and redis_status == "ok"
        body = HealthResponse(
            status="ok" if all_ok else "degraded",
            dependencies={"postgres": pg_status, "redis": redis_status},
        )
        code = status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(status_code=code, content=body.model_dump())

    @app.get("/whoami", response_model=WhoAmIResponse)
    async def whoami(
        ctx: Annotated[RequestAuthContext, Depends(get_auth_context)],
    ) -> WhoAmIResponse:
        return WhoAmIResponse(
            tenant_id=ctx.tenant_id,
            role=ctx.role,
            user_id=ctx.user_id,
        )

    @app.post("/query", response_model=QueryResponse)
    async def query_endpoint(
        body: QueryRequest,
        ctx: Annotated[RequestAuthContext, Depends(get_auth_context)],
        authorization: Annotated[str | None, Header()] = None,
    ) -> QueryResponse:
        raw_token = _extract_raw_bearer(authorization)
        thread_id = _resolve_thread_id(body, ctx)
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        release = _try_acquire_slot()
        try:
            result = await _run_agent(
                req_body=body,
                ctx=ctx,
                raw_token=raw_token,
                thread_id=thread_id,
                run_id=run_id,
            )
            return QueryResponse(
                run_id=run_id,
                thread_id=thread_id,
                answer=dict(result.get("answer") or {}),
                abstained=bool(result.get("abstained", False)),
                abstain_reason=str(result.get("abstain_reason", "")),
                data_as_of=str(result.get("data_as_of", "")),
                budgets=dict(result.get("budgets") or {}),
                retrieved=list(result.get("retrieved") or []),
                artifact_handles=list(result.get("artifact_handles") or []),
                flags=dict(result.get("flags") or {}),
            )
        finally:
            release()

    @app.post("/stream")
    async def stream_endpoint(
        request: Request,
        body: QueryRequest,
        ctx: Annotated[RequestAuthContext, Depends(get_auth_context)],
        authorization: Annotated[str | None, Header()] = None,
    ) -> StreamingResponse:
        raw_token = _extract_raw_bearer(authorization)
        thread_id = _resolve_thread_id(body, ctx)
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        release = _try_acquire_slot()

        def _factory(
            sink: Callable[[dict[str, Any]], Coroutine[Any, Any, None]],
        ) -> Coroutine[Any, Any, AgentState]:
            return _run_agent(
                req_body=body,
                ctx=ctx,
                raw_token=raw_token,
                thread_id=thread_id,
                run_id=run_id,
                event_sink=sink,
            )

        return StreamingResponse(
            stream_agent_run(
                request=request,
                thread_id=thread_id,
                run_id=run_id,
                run_coro_factory=_factory,
                release_slot=release,
                keepalive_interval_sec=float(app.state.keepalive_interval_sec),
            ),
            media_type="text/event-stream",
            headers={
                "X-Accel-Buffering": "no",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )

    if cfg.app_env == "local":
        resolved_ui = ui_path or _DEFAULT_UI_PATH

        @app.get("/ui", response_class=HTMLResponse)
        async def demo_ui() -> HTMLResponse:
            if not resolved_ui.is_file():
                raise HTTPException(status_code=404, detail="Demo UI not found")
            return HTMLResponse(content=resolved_ui.read_text(encoding="utf-8"))

        @app.post("/dev/token")
        async def dev_token(body: DevTokenRequest) -> JSONResponse:
            spec = _DEMO_IDENTITIES.get(body.identity)
            if spec is None:
                raise HTTPException(status_code=400, detail="Unknown demo identity")
            tenant_id, role, user_id = spec
            tok = mint_token(
                tenant_id=tenant_id,
                role=role,
                user_id=user_id,
                audience=cfg.auth_audience_api,
                issuer=cfg.auth_issuer,
                private_key_path=cfg.auth_private_key_path,
                jwks_path=cfg.auth_jwks_path,
                ttl_sec=cfg.auth_token_ttl_sec,
            )
            return JSONResponse(
                content={
                    "access_token": tok,
                    "token_type": "Bearer",
                    "tenant_id": tenant_id,
                    "role": role,
                    "user_id": user_id,
                }
            )

    return app


app = create_app()
