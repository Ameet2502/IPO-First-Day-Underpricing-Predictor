"""HTTP service for the forecast. Run: uvicorn service.app:app

Settings (environment):
  IPO_API_KEYS     comma-separated SHA-256 hashes of accepted keys. Make one with
                   `python -m service.newkey`. The service refuses to start without
                   any, unless IPO_ALLOW_OPEN=1 is set for local use.
  IPO_RATE_PER_MIN requests a minute for each key (default 60).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import sys
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from . import core

MAX_BODY = 10_000
log = logging.getLogger("ipo")
if not log.handlers:
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(h)
    log.setLevel(logging.INFO)
    log.propagate = False
S: dict = {"artifact": None, "keys": (), "open": False, "rate": 60, "buckets": {}, "counts": {}}


def emit(event: str, **k):
    log.info(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": event, **k}, allow_nan=False))


@asynccontextmanager
async def lifespan(_: FastAPI):
    S["keys"] = tuple(k.strip().lower() for k in os.environ.get("IPO_API_KEYS", "").split(",") if k.strip())
    S["open"] = os.environ.get("IPO_ALLOW_OPEN") == "1"
    S["rate"] = int(os.environ.get("IPO_RATE_PER_MIN", "60"))
    S["buckets"], S["counts"] = {}, {}
    if any(not re.fullmatch(r"[0-9a-f]{64}", k) for k in S["keys"]):
        raise RuntimeError("IPO_API_KEYS must hold SHA-256 hashes, not the keys themselves. Run `python -m service.newkey`.")
    if not S["keys"] and not S["open"]:
        raise RuntimeError("Set IPO_API_KEYS (see `python -m service.newkey`), or IPO_ALLOW_OPEN=1 for local use only.")
    S["artifact"] = core.load()
    emit("started", model=S["artifact"]["version"], sha256=S["artifact"]["sha256"], open=S["open"])
    yield


app = FastAPI(title="IPO first-day return forecast", version="1", lifespan=lifespan,
              description="Research model, not approved for live use. US operating-company IPOs raising $100M or more. Decision support only.")


@app.exception_handler(RequestValidationError)
async def invalid(_: Request, e: RequestValidationError):
    """Say what is wrong without echoing the input back (it may be Infinity, or huge)."""
    return JSONResponse({"detail": [".".join(str(x) for x in i["loc"][1:]) + ": " + i["msg"] for i in e.errors()][:10]}, status_code=422)


@app.middleware("http")
async def wrap(request: Request, call_next):
    rid, t0 = uuid.uuid4().hex, time.perf_counter()
    request.state.rid = rid
    size = request.headers.get("content-length", "0")
    if not size.isdigit() or int(size) > MAX_BODY or "chunked" in request.headers.get("transfer-encoding", "").lower():
        r = JSONResponse({"detail": "Send a request body under 10 KB with a Content-Length."}, status_code=413)
    else:
        try:
            r = await call_next(request)
        except Exception as e:  # noqa: BLE001  the caller gets an id, the log gets the reason
            emit("error", request_id=rid, kind=type(e).__name__)
            r = JSONResponse({"detail": "Internal error. Quote the request id.", "request_id": rid}, status_code=500)
    for k, v in {"X-Request-ID": rid, "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store",
                 "Strict-Transport-Security": "max-age=31536000", "Referrer-Policy": "no-referrer"}.items():
        r.headers[k] = v
    S["counts"][str(r.status_code)] = S["counts"].get(str(r.status_code), 0) + 1
    if request.url.path not in ("/healthz", "/readyz"):
        emit("request", request_id=rid, method=request.method, path=request.url.path, status=r.status_code, ms=round((time.perf_counter() - t0) * 1000, 1))
    return r


def caller(request: Request) -> str:
    who = "open"
    if not S["open"]:
        got = hashlib.sha256(request.headers.get("x-api-key", "").encode()).hexdigest()
        ok = False
        for k in S["keys"]:
            ok |= hmac.compare_digest(got, k)
        if not ok:
            raise HTTPException(401, "Send a valid key in the X-API-Key header.")
        who = got[:12]
    now, rate = time.monotonic(), S["rate"]
    left, at = S["buckets"].get(who, (float(rate), now))
    left = min(rate, left + (now - at) * rate / 60)
    if left < 1:
        raise HTTPException(429, "Too many requests. Try again in a minute.", headers={"Retry-After": "60"})
    S["buckets"][who] = (left - 1, now)
    return who


class Deal(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=False)
    price: float = Field(description="Price the book supports, US$", examples=[22])
    range_low: float = Field(examples=[18])
    range_high: float = Field(examples=[20])
    shares_offered: float = Field(description="Number of shares, not millions", examples=[15_000_000])
    market_average_pop: float | None = Field(None, description="Recent average first-day return as a fraction. Left out: the model's own level.", examples=[0.2])
    candidate_prices: list[float] = Field(default_factory=list, max_length=50)
    deal_id: str | None = Field(None, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")


@app.get("/healthz", tags=["operations"])
def healthz():
    """The process is up."""
    return {"status": "ok"}


@app.get("/readyz", tags=["operations"])
def readyz():
    """The model file is loaded and passed its fingerprint check."""
    if not S["artifact"]:
        raise HTTPException(503, "Model not loaded.")
    return {"status": "ready", "model": S["artifact"]["version"]}


@app.get("/v1/model", tags=["model"])
def model(who: str = Depends(caller)):
    a = S["artifact"]
    return {k: a[k] for k in ("version", "status", "sha256", "data_sha256", "deals", "last_deal", "health", "score", "limits")}


@app.get("/v1/counts", tags=["operations"])
def counts(who: str = Depends(caller)):
    return {"responses_by_status": S["counts"]}


@app.post("/v1/forecast", tags=["model"])
def forecast(d: Deal, request: Request, who: str = Depends(caller)):
    a = S["artifact"]
    mk = a["market"]["level"] if d.market_average_pop is None else d.market_average_pop
    bad = core.check(d.price, d.range_low, d.range_high, d.shares_offered, mk)
    if any(not 1 <= p <= 5000 for p in d.candidate_prices):
        bad.append("candidate prices must be between $1 and $5,000")
    if bad:
        emit("refused", request_id=request.state.rid, caller=who, reasons=bad)
        raise HTTPException(422, bad)
    out = core.price_deal(a, d.price, d.range_low, d.range_high, d.shares_offered, mk, d.candidate_prices)
    emit("forecast", request_id=request.state.rid, caller=who, model=a["sha256"], inputs=d.model_dump(), market=mk, expected_return=out["expected_return"])
    return {"request_id": request.state.rid, "model": a["version"], "model_sha256": a["sha256"], "status": a["status"], **out}
