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
SECRET_KEY = os.environ.get("SECRET_KEY")
if not SECRET_KEY:
    raise RuntimeError("SECRET_KEY must be set in .env for production sessions.")
SESSION_HTTPS_ONLY = os.environ.get("SESSION_HTTPS_ONLY", "true").lower() in {"1", "true", "yes", "on"}
CHAT_TIMEOUT = 90  # seconds — max time for one LLM response before returning an error

# uid -> {"bot": AdmissionSQLAssistant, "ts": float, "lock": asyncio.Lock}
_store: dict[str, dict] = {}
_store_lock = asyncio.Lock()


def _session_public_id(uid: str) -> str:
    return uid[:8].upper()


def _client_ip(request: Request) -> str:
    forwarded_for = request.headers.get("x-forwarded-for", "")
    if forwarded_for:
        return forwarded_for.split(",", 1)[0].strip()
    return request.client.host if request.client else ""


def _user_agent(request: Request) -> str:
    return request.headers.get("user-agent", "")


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
app.add_middleware(
    SessionMiddleware,
    secret_key=SECRET_KEY,
    max_age=SESSION_TTL,
    same_site="lax",
    https_only=SESSION_HTTPS_ONLY,
)

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@app.exception_handler(Exception)
async def _global_exception_handler(request: Request, exc: Exception):
    app_logger.error("Unhandled exception: %s", exc, exc_info=True)
    return JSONResponse({"error": "Internal server error"}, status_code=500)


@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/session")
async def session_info(request: Request):
    uid: str = request.session.get("uid") or str(uuid.uuid4())
    request.session["uid"] = uid
    sess = await _get_or_create_session(uid)
    async with sess["lock"]:
        history = sess["bot"].transcript()
    return JSONResponse({"session_id": _session_public_id(uid), "history": history})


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
    session_short = _session_public_id(uid)
    client_ip = _client_ip(request)
    user_agent = _user_agent(request)

    sess = await _get_or_create_session(uid)
    start = time.time()

    async with sess["lock"]:
        try:
            resp = await asyncio.wait_for(sess["bot"].ask(message), timeout=CHAT_TIMEOUT)
        except asyncio.TimeoutError:
            duration_ms = round((time.time() - start) * 1000)
            app_logger.warning("Chat timeout for session %s after %dms", session_short, duration_ms)
            audit_logger.warning(
                "chat_timeout",
                extra={
                    "session_id": uid,
                    "session_short": session_short,
                    "client_ip": client_ip,
                    "user_agent": user_agent,
                    "user_message": message,
                    "sql": "",
                    "rows_count": 0,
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
            app_logger.error("Chat error for session %s: %s", session_short, error_msg, exc_info=True)
            audit_logger.error(
                "chat_error",
                extra={
                    "session_id": uid,
                    "session_short": session_short,
                    "client_ip": client_ip,
                    "user_agent": user_agent,
                    "user_message": message,
                    "sql": "",
                    "rows_count": 0,
                    "answer": "",
                    "answer_length": 0,
                    "duration_ms": duration_ms,
                    "error": error_msg,
                },
            )
            return JSONResponse({"error": "Something went wrong. Please try again."}, status_code=500)

    duration_ms = round((time.time() - start) * 1000)
    app_logger.info(
        "\n=== LIVE CHAT ===\nSession: %s\nIP: %s\nBrowser: %s\nQuestion: %s\nSource: %s\nRows: %d\nSQL: %s\nAnswer: %s\nDuration: %dms\n=================",
        session_short,
        client_ip,
        user_agent[:180],
        message,
        resp.source,
        len(resp.rows),
        resp.sql or "No SQL",
        resp.answer[:1200],
        duration_ms,
    )
    audit_logger.info(
        "Q: %s | A: %s",
        message,
        resp.answer,
        extra={
            "session_id": uid,
            "session_short": session_short,
            "client_ip": client_ip,
            "user_agent": user_agent,
            "user_message": message,
            "sql": resp.sql or "",
            "source": resp.source,
            "rows_count": len(resp.rows),
            "answer": resp.answer,
            "answer_length": len(resp.answer),
            "duration_ms": duration_ms,
            "error": "",
        },
    )

    return JSONResponse({"answer": resp.answer, "session_id": session_short})


@app.post("/reset")
async def reset(request: Request):
    uid = request.session.get("uid")
    if uid:
        async with _store_lock:
            _store.pop(uid, None)
        app_logger.info("Session reset: %s", _session_public_id(uid))
    new_uid = str(uuid.uuid4())
    request.session["uid"] = new_uid
    await _get_or_create_session(new_uid)
    return JSONResponse({"ok": True, "session_id": _session_public_id(new_uid)})


@app.get("/health")
async def health():
    return JSONResponse({"status": "ok", "active_sessions": len(_store)})


if __name__ == "__main__":
    import uvicorn

    workers = min(4, (os.cpu_count() or 1) * 2)
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False, workers=workers)
