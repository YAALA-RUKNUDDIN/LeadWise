"""Serve local, read-only demo data. Never accept an external model path via HTTP."""

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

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
            logger.exception("Unable to load the local pipeline. Run python -m leadwise.build")
        yield

    app = FastAPI(title="LeadWise", version="1.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def ready():
        if app.state.bundle is None:
            raise HTTPException(503, "Model unavailable. Run python -m leadwise.build and restart.")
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
        return {"rows": app.state.queue, "courses": COURSES, "sources": SOURCES, "cities": CITIES}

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
