"""HTTP wrapper so the Go backend can call the AI part.

    uvicorn lab_ai.server:app --host 127.0.0.1 --port 8100

Go side: POST /answer with a snapshot JSON, publish the returned command over MQTT.
"""
from __future__ import annotations

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
import json
import logging
import os
import secrets
from .config import Config
from .llm import CachedEmbedder, OpenAILLM
from .live import LiveRequest, VisionClickRequest, label_click_crop, select_live, stream_live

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

    live_cache: dict[str, CachedEmbedder] = {}

    def get_live_llm():
        cfg = Config.from_env()
        inner = OpenAILLM(cfg)
        model_key = f"{cfg.base_url}:{cfg.embed_model}" if cfg.base_url else cfg.embed_model
        cached = live_cache.get(model_key)
        if cached is None:
            cached = CachedEmbedder(inner, cfg.embed_cache_path, model_key)
            live_cache[model_key] = cached
        else:
            cached.inner = inner
        return cached

    @app.post('/guide')
    def guide(request: LiveRequest) -> dict:
        try:
            return select_live(request, get_live_llm())
        except Exception:
            raise HTTPException(status_code=503,detail='AI selection unavailable')

    @app.post('/vision/label-click')
    def vision_label_click(request: VisionClickRequest) -> dict:
        try:
            return label_click_crop(request, get_live_llm())
        except Exception as exc:
            logging.getLogger('uvicorn.error').warning('vision_label_click failed type=%s', type(exc).__name__)
            return {'label': '', 'controlType': 'Button'}

    @app.post('/guide/stream')
    def guide_stream(request: LiveRequest):
        def events():
            try:
                for event in stream_live(request, get_live_llm()):
                    yield json.dumps(event,ensure_ascii=False)+'\n'
            except Exception:
                yield json.dumps({'type':'error','message':'AI terputus. Coba lagi.'})+'\n'
        return StreamingResponse(events(),media_type='application/x-ndjson',headers={'Cache-Control':'no-cache, no-transform','X-Accel-Buffering':'no'})

    return app


app = create_app()
