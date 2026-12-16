"""
PromptShield AI — Phase 6 FastAPI Application Factory
Provides REST API endpoints for detection, semantic masking, restoration, and telemetry.
"""

import hmac
import logging
import os
import re
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse

from backend.api.routes import (
    health,
    analyze,
    sanitize,
    restore,
    process,
    policies,
    metrics,
)

logger = logging.getLogger("promptshield.api")

_EXTENSION_ORIGIN_RE = re.compile(r"^(?:chrome|moz)-extension://[a-zA-Z0-9_-]+$")
_DEFAULT_ALLOWED_HOSTS = ["127.0.0.1", "localhost", "testserver"]
_DEFAULT_ALLOWED_ORIGINS = [
    "http://127.0.0.1:8000",
    "http://localhost:8000",
]
_DEFAULT_MAX_BODY_BYTES = 1_048_576  # 1 MB


def _parse_csv_env(name: str, default: list[str]) -> list[str]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


def _is_allowed_origin(origin: str, allowed_origins: list[str], extension_id: str | None) -> bool:
    if not origin:
        return False
    if origin in allowed_origins:
        return True
    if extension_id:
        return origin in {
            f"chrome-extension://{extension_id}",
            f"moz-extension://{extension_id}",
        }
    return bool(_EXTENSION_ORIGIN_RE.fullmatch(origin))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager for PromptShield REST API."""
    logger.info("[PromptShield API] Starting up PromptShield REST service...")
    try:
        from backend.api.service import PromptShieldService
        _ = PromptShieldService().shield
        logger.info("[PromptShield API] Detection & masking models pre-warmed and ready.")
    except Exception as e:
        logger.warning("[PromptShield API] Pre-warm failed: %s", type(e).__name__)
    yield
    logger.info("[PromptShield API] Shutting down service.")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    is_prod = os.environ.get("PROMPTSHIELD_ENV", "development").strip().lower() == "production"
    allowed_hosts = _parse_csv_env("PROMPTSHIELD_ALLOWED_HOSTS", _DEFAULT_ALLOWED_HOSTS)
    allowed_origins = _parse_csv_env("PROMPTSHIELD_ALLOWED_ORIGINS", _DEFAULT_ALLOWED_ORIGINS)
    extension_id = os.environ.get("PROMPTSHIELD_EXTENSION_ID", "").strip() or None
    api_key = os.environ.get("PROMPTSHIELD_API_KEY", "").strip() or None
    try:
        max_body_bytes = int(os.environ.get("PROMPTSHIELD_MAX_BODY_BYTES", str(_DEFAULT_MAX_BODY_BYTES)))
    except ValueError:
        max_body_bytes = _DEFAULT_MAX_BODY_BYTES

    app = FastAPI(
        title="PromptShield AI REST Service",
        description=(
            "Context-aware security layer for LLM prompts: detection, context analysis, "
            "risk-based policy evaluation, semantic masking, and controlled restoration."
        ),
        version="1.0.0",
        lifespan=lifespan,
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
    )

    # ── Localhost & Browser Security Middleware ────────────────────────────────
    # Registered before CORSMiddleware so CORSMiddleware remains outermost (handles preflight headers).
    @app.middleware("http")
    async def localhost_security_middleware(request: Request, call_next):
        origin = request.headers.get("origin")
        sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()

        # 1. Block untrusted browser origins (including Origin: null and arbitrary websites)
        origin_trusted = False
        if origin is not None:
            origin_trusted = _is_allowed_origin(origin, allowed_origins, extension_id)
            if not origin_trusted:
                logger.warning("[PromptShield API] Rejected request from untrusted Origin on %s", request.url.path)
                return JSONResponse(status_code=403, content={"detail": "Origin not allowed."})

        # 2. Block cross-site simple / no-cors browser requests (CSRF protection on localhost)
        if sec_fetch_site == "cross-site" and not origin_trusted:
            logger.warning("[PromptShield API] Rejected cross-site request on %s", request.url.path)
            return JSONResponse(status_code=403, content={"detail": "Cross-site requests to localhost are forbidden."})

        # 3. Optional API Key enforcement (required when PROMPTSHIELD_API_KEY is configured)
        if api_key and request.url.path not in {"/", "/health"} and request.method != "OPTIONS":
            provided_key = request.headers.get("x-promptshield-key") or ""
            auth_header = request.headers.get("authorization") or ""
            if not provided_key and auth_header.lower().startswith("bearer "):
                provided_key = auth_header[7:].strip()
            if not provided_key or not hmac.compare_digest(provided_key, api_key):
                return JSONResponse(status_code=401, content={"detail": "Unauthorized."})

        # 4. Enforce maximum request body size via Content-Length
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > max_body_bytes:
                    return JSONResponse(status_code=413, content={"detail": "Request payload too large."})
            except ValueError:
                return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})

        response = await call_next(request)

        # 5. Security & privacy headers (prevent caching of sensitive PII/restoration responses)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
        return response

    # ── Trusted Host Middleware (DNS Rebinding & Host Header Defense) ──────────
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=allowed_hosts,
    )

    # ── CORS Middleware (Restricted to Extension & Localhost Origins) ──────────
    cors_regex = None
    if not extension_id:
        cors_regex = r"^(?:chrome|moz)-extension://[a-zA-Z0-9_-]+$"
    else:
        allowed_origins = list(dict.fromkeys(allowed_origins + [
            f"chrome-extension://{extension_id}",
            f"moz-extension://{extension_id}",
        ]))

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_origin_regex=cors_regex,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-PromptShield-Key"],
    )

    # ── Exception Handlers ─────────────────────────────────────────────────────
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(
            "[PromptShield API] Unhandled %s on %s",
            type(exc).__name__,
            request.url.path,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal server error occurred while processing the prompt."},
        )

    # ── Include Routers ────────────────────────────────────────────────────────
    app.include_router(health.router)
    app.include_router(analyze.router)
    app.include_router(sanitize.router)
    app.include_router(restore.router)
    app.include_router(process.router)
    app.include_router(policies.router)
    app.include_router(metrics.router)

    return app


app = create_app()
