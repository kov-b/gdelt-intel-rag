"""FastAPI gateway skeleton with dependency health checks and verified JWT identity."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import redis.asyncio as aioredis
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from gdelt_intel.auth.context import RequestAuthContext, Role
from gdelt_intel.auth.tokens import AuthError, TokenVerifier, ensure_keypair
from gdelt_intel.config import Settings
from gdelt_intel.db.pool import DatabasePools
from gdelt_intel.logging import configure_logging, get_logger


class HealthResponse(BaseModel):
    """Dependency health response with zero secret or DSN leakage."""

    status: str
    dependencies: dict[str, str]


class WhoAmIResponse(BaseModel):
    """Verified identity claims returned by /whoami."""

    tenant_id: str
    role: Role
    user_id: str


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


def get_auth_context(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> RequestAuthContext:
    """Extract and verify the Bearer JWT exclusively from the Authorization header (S1)."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = authorization.removeprefix("Bearer ").strip()
    verifier: TokenVerifier = request.app.state.token_verifier
    try:
        return verifier.verify(token)
    except AuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construct the FastAPI app with lifespan-managed Postgres, Redis, and JWT verifier."""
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
        logger.info("api_started", app_env=cfg.app_env)
        try:
            yield
        finally:
            await redis_client.aclose()
            await pools.close()
            logger.info("api_stopped")

    app = FastAPI(
        title="gdelt-intel-rag",
        version="0.0.1",
        lifespan=lifespan,
    )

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

    return app


app = create_app()
