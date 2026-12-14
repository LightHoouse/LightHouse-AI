"""Bounded, best-effort comparisons. No provider calls or changes to live answers."""
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import BoundedSemaphore

LOG = logging.getLogger("uvicorn.error")
VERSION = "synthetic-v4"
POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shadow")
SLOTS = BoundedSemaphore(3)


@lru_cache(maxsize=1)
def model():
    from ml.inference import Predictor
    from ml.semantic import Encoder
    root = Path(__file__).resolve().parents[1]
    return Predictor(root / "artifacts" / VERSION,
                     Encoder(root / "models/e5", transient=True))


def compare(request, chosen):
    started = time.monotonic()
    predictor = model()
    ranked = predictor.rank(request)
    # LiveRequest has no desktop part offsets. Approximate using app/document transitions.
    steps = request.steps
    starts = [0] + [i for i, (a, b) in enumerate(zip(steps, steps[1:]), 1)
                    if (a.process, a.windowTitle) != (b.process, b.windowTitle)
                    or b.target.name.strip().casefold() in {"dashboard", "profile", "checkout", "register"}]
    tasks = predictor.tasks(steps, starts)
    return dict(version=VERSION, steps=len(steps), parts=len(starts), tasks=tasks[-1],
                candidates=len(ranked), selected=chosen is not None,
                live_rank=ranked.index(chosen)+1 if chosen in ranked else None,
                elapsed_ms=round(1000 * (time.monotonic()-started)))


def _run(request, chosen):
    try:
        LOG.info("ml_shadow %s", json.dumps(compare(request, chosen)))
    except Exception as exc:
        LOG.warning("ml_shadow failed version=%s type=%s", VERSION, type(exc).__name__)
    finally:
        SLOTS.release()


def observe(request, chosen):
    if os.getenv("LAB_AI_SHADOW", "0") != "1":
        return
    if not SLOTS.acquire(blocking=False):
        LOG.info("ml_shadow skipped=busy")
        return
    try:
        POOL.submit(_run, request, chosen)
    except Exception:
        SLOTS.release()
        LOG.warning("ml_shadow skipped=unavailable")
