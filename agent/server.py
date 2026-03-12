"""
agent/server.py
Lightweight HTTP server that exposes the ADK agent as a REST endpoint.

Multi-session support:
  - Each request can include user_id and session_id
  - Sessions are created on-demand (no pre-creation needed)
  - Each session maintains independent conversation history
  - Default: user_id="analyst", session_id="session_001" (backward compat)

Endpoints:
    POST /chat
      Body:    { "message": "...", "user_id": "...", "session_id": "..." }
      Returns: { "response": "...", "metadata": {...}, "session_id": "..." }

    POST /session/new
      Body:    { "user_id": "..." }
      Returns: { "session_id": "...", "user_id": "..." }

    GET  /session/list?user_id=...
      Returns: { "sessions": [...] }

    GET  /health
      Returns: { "status": "ok" }

Called from main.py via start_agent_server().
"""

import asyncio
import json
import logging
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types as genai_types

from agent.agent import root_agent
from config import GCP_PROJECT_ID  # noqa: F401

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

APP_NAME = "pricing_intelligence_agent"
DEFAULT_USER_ID = "analyst"
DEFAULT_SESSION_ID = "session_001"

# ---------------------------------------------------------------------------
# Session + Runner setup (module-level, shared across requests)
# ---------------------------------------------------------------------------

session_service = InMemorySessionService()

runner = Runner(
    agent=root_agent,
    app_name=APP_NAME,
    session_service=session_service,
)

# Track which sessions have been created (InMemorySessionService doesn't
# have a reliable "exists" check, so we track it ourselves)
_active_sessions: dict[str, set[str]] = {}  # user_id → {session_id, ...}


async def _ensure_session(user_id: str, session_id: str) -> None:
    """Create a session if it doesn't already exist."""
    user_sessions = _active_sessions.setdefault(user_id, set())
    if session_id not in user_sessions:
        await session_service.create_session(
            app_name=APP_NAME,
            user_id=user_id,
            session_id=session_id,
        )
        user_sessions.add(session_id)
        logging.info(
            "[SERVER] Session created — user=%s session=%s (total: %d)",
            user_id, session_id, sum(len(s) for s in _active_sessions.values()),
        )


# Create the default session at startup
asyncio.get_event_loop().run_until_complete(
    _ensure_session(DEFAULT_USER_ID, DEFAULT_SESSION_ID)
)
logging.info(
    "[SERVER] Default session initialised — user=%s session=%s",
    DEFAULT_USER_ID, DEFAULT_SESSION_ID,
)


# ---------------------------------------------------------------------------
# Async agent call
# ---------------------------------------------------------------------------

async def call_agent_async(
    user_message: str,
    user_id: str = DEFAULT_USER_ID,
    session_id: str = DEFAULT_SESSION_ID,
) -> tuple[str, dict]:
    """
    Send *user_message* to the ADK runner for a specific user/session.

    Returns (response_text, metadata_dict).
    """
    # Ensure session exists (no-op if already created)
    await _ensure_session(user_id, session_id)

    content = genai_types.Content(
        role="user",
        parts=[genai_types.Part(text=user_message)],
    )
    metadata: dict = {"tool_called": None, "error": None}
    response_text = ""

    try:
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=content,
        ):
            logging.debug("[SERVER] ADK event: %s", event)

            if hasattr(event, "tool_call") and event.tool_call:
                metadata["tool_called"] = getattr(event.tool_call, "name", None)
                logging.info("[SERVER] Tool called: %s", metadata["tool_called"])

            if event.is_final_response():
                if event.content and event.content.parts:
                    response_text = "".join(
                        p.text
                        for p in event.content.parts
                        if hasattr(p, "text") and p.text
                    )
                break

        if not response_text:
            response_text = (
                "I processed your request but have no text response to show."
            )

    except Exception as exc:
        logging.error("[SERVER] Agent run failed: %s", exc, exc_info=True)
        response_text = f"Agent error: {exc}"
        metadata["error"] = str(exc)

    return response_text, metadata


# ---------------------------------------------------------------------------
# HTTP request handler
# ---------------------------------------------------------------------------

class AgentHandler(BaseHTTPRequestHandler):

    def do_GET(self) -> None:
        parsed = urlparse(self.path)

        if parsed.path in ("/", "/health"):
            total_sessions = sum(len(s) for s in _active_sessions.values())
            self._respond(200, {
                "status": "ok",
                "agent": APP_NAME,
                "active_sessions": total_sessions,
            })

        elif parsed.path == "/session/list":
            params = parse_qs(parsed.query)
            user_id = params.get("user_id", [DEFAULT_USER_ID])[0]
            sessions = sorted(_active_sessions.get(user_id, set()))
            self._respond(200, {
                "user_id": user_id,
                "sessions": sessions,
                "count": len(sessions),
            })

        elif parsed.path == "/chat":
            self._respond(405, {
                "error": "Method Not Allowed",
                "message": "/chat requires POST, not GET.",
                "usage": 'POST /chat  Body: {"message": "...", "user_id": "...", "session_id": "..."}',
            })
        else:
            self._respond(404, {"error": f"Unknown path: {self.path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)

        if parsed.path == "/chat":
            self._handle_chat()

        elif parsed.path == "/session/new":
            self._handle_new_session()

        elif parsed.path == "/health":
            self._respond(200, {"status": "ok"})
        else:
            self._respond(404, {"error": "Not found"})

    def _handle_chat(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            user_message = body.get("message", "").strip()
            user_id = body.get("user_id", DEFAULT_USER_ID).strip()
            session_id = body.get("session_id", DEFAULT_SESSION_ID).strip()

            if not user_message:
                self._respond(400, {"error": "Empty message"})
                return

            logging.info(
                "[SERVER] /chat [user=%s session=%s]: %.200s",
                user_id, session_id, user_message,
            )

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                response_text, metadata = loop.run_until_complete(
                    call_agent_async(user_message, user_id, session_id)
                )
            finally:
                loop.close()

            self._respond(200, {
                "response": response_text,
                "metadata": metadata,
                "user_id": user_id,
                "session_id": session_id,
            })

        except json.JSONDecodeError as exc:
            logging.error("[SERVER] JSON decode error: %s", exc)
            self._respond(400, {"error": f"Invalid JSON: {exc}"})
        except Exception as exc:
            logging.error("[SERVER] Handler error: %s", exc, exc_info=True)
            self._respond(500, {"error": str(exc)})

    def _handle_new_session(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length)) if length > 0 else {}
            user_id = body.get("user_id", DEFAULT_USER_ID).strip()
            session_id = f"session_{uuid.uuid4().hex[:8]}"

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(_ensure_session(user_id, session_id))
            finally:
                loop.close()

            logging.info(
                "[SERVER] New session created — user=%s session=%s",
                user_id, session_id,
            )
            self._respond(201, {
                "user_id": user_id,
                "session_id": session_id,
                "message": "Session created. Pass this session_id in /chat requests.",
            })

        except Exception as exc:
            logging.error("[SERVER] New session error: %s", exc, exc_info=True)
            self._respond(500, {"error": str(exc)})

    def _respond(self, code: int, body: dict) -> None:
        payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt: str, *args) -> None:
        logging.debug("[HTTP] " + fmt, *args)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def start_agent_server(port: int = 8502) -> None:
    """Start the HTTP server and serve forever (blocking)."""
    server = HTTPServer(("localhost", port), AgentHandler)
    logging.info(
        "[SERVER] Agent HTTP server listening on http://localhost:%d", port
    )
    logging.info("[SERVER] Health check: http://localhost:%d/health", port)
    logging.info("[SERVER] Endpoints: POST /chat, POST /session/new, GET /session/list")
    server.serve_forever()
