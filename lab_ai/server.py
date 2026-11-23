"""HTTP wrapper so the Go backend can call the AI part.

    uvicorn lab_ai.server:app --host 127.0.0.1 --port 8100

Go side: POST /answer with a snapshot JSON, publish the returned command over MQTT.
"""
from __future__ import annotations

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
import json
import os
import secrets
from .config import Config
from .llm import OpenAILLM
from .live import LiveRequest, select_live, stream_live

from .models import Snapshot
from .pipeline import Pipeline, build_pipeline


def create_app(pipeline: Pipeline | None = None) -> FastAPI:
    app = FastAPI(title="Lab Assistant AI")
    @app.middleware('http')
    async def authorize(request: Request, call_next):
        if request.method != 'GET':
            token=os.getenv('LAB_AI_SERVICE_TOKEN','')
            if token and not secrets.compare_digest(request.headers.get('authorization',''), 'Bearer '+token):
                return JSONResponse(status_code=401,content={'error':'unauthorized'})
            if int(request.headers.get('content-length','0')) > 2_000_000:
                return JSONResponse(status_code=413,content={'error':'request_too_large'})
        return await call_next(request)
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

    @app.post('/guide')
    def guide(request: LiveRequest) -> dict:
        try:
            return select_live(request, OpenAILLM(Config.from_env()))
        except Exception:
            raise HTTPException(status_code=503,detail='AI selection unavailable')

    @app.post('/guide/stream')
    def guide_stream(request: LiveRequest):
        def events():
            try:
                for event in stream_live(request, OpenAILLM(Config.from_env())):
                    yield json.dumps(event,ensure_ascii=False)+'\n'
            except Exception:
                yield json.dumps({'type':'error','message':'AI terputus. Coba lagi.'})+'\n'
        return StreamingResponse(events(),media_type='application/x-ndjson',headers={'Cache-Control':'no-cache, no-transform','X-Accel-Buffering':'no'})

    return app


app = create_app()
