"""Serve local, read-only demo data. Never accept an external model path via HTTP."""

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .schema import CITIES, COURSES, MODEL, REPORTS, SOURCES, Enquiry, Prediction
from .scoring import ranked_queue, score_rows

logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"


def create_app(path=MODEL):
    @asynccontextmanager
    async def lifespan(app):
        app.state.bundle = None
        try:
            bundle = joblib.load(path)
            queue = ranked_queue(bundle)
            if len(queue) != 300:
                raise ValueError("Expected 300 demonstration rows")
            app.state.queue = queue
            app.state.bundle = bundle
        except Exception:
            logger.exception(
                "Unable to load the local pipeline. Run python -m leadwise.build"
            )
        yield

    local = os.getenv("LEADWISE_MODE", "local") == "local"
    app = FastAPI(
        title="LeadWise",
        version="1.0",
        lifespan=lifespan,
        openapi_url="/openapi.json" if local else None,
        redoc_url=None,
    )
    hosts = ["localhost", "127.0.0.1", "testserver"] if local else []
    hosts.extend(
        h.strip() for h in os.getenv("LEADWISE_HOSTS", "").split(",") if h.strip()
    )
    if not hosts or "*" in hosts:
        raise ValueError("Specify explicit LEADWISE_HOSTS for deployment")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    @app.middleware("http")
    async def guard(request, call_next):
        # This API accepts only small, fixed-length JSON submissions.
        if request.method == "POST":
            length = request.headers.get("content-length", "")
            if "transfer-encoding" in request.headers or not length.isdecimal():
                return JSONResponse(
                    {"detail": "Content-Length required"}, status_code=411
                )
            if len(length) > 5 or int(length) > 4096:
                return JSONResponse({"detail": "Request too large"}, status_code=413)
            if (
                request.headers.get("content-type", "").split(";")[0].strip().lower()
                != "application/json"
            ):
                return JSONResponse({"detail": "Expected JSON"}, status_code=415)
        response = await call_next(request)
        response.headers.update(
            {
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
                "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
                "Cache-Control": "no-store",
            }
        )
        if not (local and request.url.path.startswith("/docs")):
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
            )
        return response

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def ready():
        if app.state.bundle is None:
            raise HTTPException(
                503, "Model unavailable. Run python -m leadwise.build and restart."
            )
        return app.state.bundle

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health():
        ready()
        return {"status": "ready"}

    @app.get("/queue")
    def queue():
        ready()
        return {
            "rows": app.state.queue,
            "courses": COURSES,
            "sources": SOURCES,
            "cities": CITIES,
        }

    @app.post("/predict", response_model=Prediction)
    def predict(enquiry: Enquiry):
        bundle = ready()
        try:
            return score_rows(bundle, [enquiry.model_dump()])[0]
        except Exception as exc:
            logger.exception("Scoring failed")
            raise HTTPException(500, "Could not score this enquiry.") from exc

    @app.get("/evaluation")
    def evaluation():
        ready()
        try:
            return json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise HTTPException(503, "Rebuild the evaluation report.") from exc

    return app


app = create_app()
