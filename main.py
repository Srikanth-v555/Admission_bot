from __future__ import annotations

import asyncio
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

from chatbot import AdmissionSQLAssistant
from logger import app_logger, audit_logger

load_dotenv()

SESSION_TTL = 7200  # seconds — 2-hour idle timeout
SECRET_KEY = os.environ.get("SECRET_KEY", "takshashila-admissions-2024")
CHAT_TIMEOUT = 90  # seconds — max time for one LLM response before returning an error

# uid -> {"bot": AdmissionSQLAssistant, "ts": float, "lock": asyncio.Lock}
_store: dict[str, dict] = {}
_store_lock = asyncio.Lock()


async def _get_or_create_session(uid: str) -> dict:
    now = time.time()
    async with _store_lock:
        expired = [k for k, v in _store.items() if now - v["ts"] > SESSION_TTL]
        for k in expired:
            app_logger.debug("Evicting expired session %s", k[:8])
            del _store[k]
        if uid not in _store:
            app_logger.info("New session created: %s", uid[:8])
            _store[uid] = {
                "bot": AdmissionSQLAssistant(),
                "ts": now,
                "lock": asyncio.Lock(),
            }
        else:
            _store[uid]["ts"] = now
        return _store[uid]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app_logger.info("Takshashila Admissions API starting up")
    yield
    app_logger.info("Takshashila Admissions API shut down")


app = FastAPI(title="Takshashila Admissions Chatbot API", version="1.0.0", lifespan=lifespan)
app.add_middleware(SessionMiddleware, secret_key=SECRET_KEY, max_age=SESSION_TTL)

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@app.exception_handler(Exception)
async def _global_exception_handler(request: Request, exc: Exception):
    app_logger.error("Unhandled exception: %s", exc, exc_info=True)
    return JSONResponse({"error": "Internal server error"}, status_code=500)


@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/chat")
async def chat(request: Request):
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    message = (data.get("message") or "").strip()
    if not message:
        app_logger.warning("Empty message received")
        return JSONResponse({"error": "Empty message"}, status_code=400)

    uid: str = request.session.get("uid") or str(uuid.uuid4())
    request.session["uid"] = uid

    sess = await _get_or_create_session(uid)
    start = time.time()

    async with sess["lock"]:
        try:
            resp = await asyncio.wait_for(sess["bot"].ask(message), timeout=CHAT_TIMEOUT)
        except asyncio.TimeoutError:
            duration_ms = round((time.time() - start) * 1000)
            app_logger.warning("Chat timeout for session %s after %dms", uid[:8], duration_ms)
            audit_logger.warning(
                "chat_timeout",
                extra={
                    "session_id": uid,
                    "user_message": message,
                    "sql": "",
                    "answer": "",
                    "answer_length": 0,
                    "duration_ms": duration_ms,
                    "error": "timeout",
                },
            )
            return JSONResponse(
                {"error": "The response took too long. Please try again."},
                status_code=504,
            )
        except Exception as exc:
            duration_ms = round((time.time() - start) * 1000)
            error_msg = str(exc)
            app_logger.error("Chat error for session %s: %s", uid[:8], error_msg, exc_info=True)
            audit_logger.error(
                "chat_error",
                extra={
                    "session_id": uid,
                    "user_message": message,
                    "sql": "",
                    "answer": "",
                    "answer_length": 0,
                    "duration_ms": duration_ms,
                    "error": error_msg,
                },
            )
            return JSONResponse({"error": "Something went wrong. Please try again."}, status_code=500)

    duration_ms = round((time.time() - start) * 1000)
    app_logger.info(
        "session=%s duration=%dms sql=%s", uid[:8], duration_ms, bool(resp.sql)
    )
    audit_logger.info(
        "Q: %s | A: %s",
        message,
        resp.answer,
        extra={
            "session_id": uid,
            "user_message": message,
            "sql": resp.sql or "",
            "answer": resp.answer,
            "answer_length": len(resp.answer),
            "duration_ms": duration_ms,
            "error": "",
        },
    )

    return JSONResponse({"answer": resp.answer})


@app.post("/reset")
async def reset(request: Request):
    uid = request.session.get("uid")
    if uid:
        async with _store_lock:
            _store.pop(uid, None)
        request.session.pop("uid", None)
        app_logger.info("Session reset: %s", uid[:8])
    return JSONResponse({"ok": True})


@app.get("/health")
async def health():
    return JSONResponse({"status": "ok", "active_sessions": len(_store)})


if __name__ == "__main__":
    import uvicorn

    workers = min(4, (os.cpu_count() or 1) * 2)
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False, workers=workers)
