"""HTTP wrapper so the Go backend can call the AI part.

    uvicorn lab_ai.server:app --host 127.0.0.1 --port 8100

Go side: POST /answer with a snapshot JSON, publish the returned command over MQTT.
"""
from __future__ import annotations

from fastapi import FastAPI

from .models import Snapshot
from .pipeline import Pipeline, build_pipeline


def create_app(pipeline: Pipeline | None = None) -> FastAPI:
    app = FastAPI(title="Lab Assistant AI")
    state: dict[str, Pipeline] = {}
    if pipeline is not None:
        state["p"] = pipeline

    def get() -> Pipeline:
        if "p" not in state:  # built lazily so importing the module needs no API key
            state["p"] = build_pipeline()
        return state["p"]

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True}

    @app.post("/answer")
    def answer(snap: Snapshot) -> dict:
        return get().answer(snap)

    return app


app = create_app()
