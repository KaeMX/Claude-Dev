"""
Claude Remote Control Server

HTTP + Server-Sent Events server that accepts Claude Agent SDK commands
and streams results back to remote clients.

Usage:
    export CLAUDE_REMOTE_TOKEN=$(openssl rand -hex 32)
    python remote_control.py [--host 127.0.0.1] [--port 8000]

Every endpoint except /health needs "Authorization: Bearer <token>".
See README.md before binding to anything other than localhost.

Endpoints:
    POST /run          — Run a Claude prompt (SSE stream)
    POST /run/sync     — Run a Claude prompt (wait for full result)
    GET  /health       — Health check
    GET  /sessions     — List past sessions
"""

import argparse
import json
import logging
import os
import secrets
from typing import AsyncIterator, Literal, Optional

import uvicorn
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, field_validator
from sse_starlette.sse import EventSourceResponse

from claude_agent_sdk import (
    ClaudeAgentOptions,
    CLIConnectionError,
    CLINotFoundError,
    ResultMessage,
    SystemMessage,
    AssistantMessage,
    TextBlock,
    list_sessions,
    query,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

app = FastAPI(title="Claude Remote Control", version="1.0.0")


# ---------------------------------------------------------------------------
# Access control
# ---------------------------------------------------------------------------

TOKEN_ENV = "CLAUDE_REMOTE_TOKEN"
TOOLS_ENV = "CLAUDE_REMOTE_ALLOWED_TOOLS"
DEFAULT_TOOLS = "Read,Write,Edit,Glob,Grep"

bearer = HTTPBearer(auto_error=False)


def configured_token() -> str:
    return os.environ.get(TOKEN_ENV, "").strip()


def permitted_tools() -> list[str]:
    """Tools this server offers. Set by the operator, not the caller."""
    raw = os.environ.get(TOOLS_ENV, DEFAULT_TOOLS)
    return [tool.strip() for tool in raw.split(",") if tool.strip()]


def require_token(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer),
) -> None:
    # No configured token means nobody gets in, so running the app directly
    # with `uvicorn remote_control:app` is not a way around the check in main().
    expected = configured_token()
    supplied = credentials.credentials if credentials else ""
    if not expected or not secrets.compare_digest(supplied.encode(), expected.encode()):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class RunRequest(BaseModel):
    prompt: str
    cwd: Optional[str] = None
    allowed_tools: Optional[list[str]] = None
    max_turns: Optional[int] = 20
    # No bypassPermissions or auto. Null is refused too: the CLI would then use
    # defaultMode from a settings file, which can be bypassPermissions.
    permission_mode: Literal["default", "acceptEdits", "plan", "dontAsk"] = "default"
    system_prompt: Optional[str] = None
    model: Optional[str] = None
    resume: Optional[str] = None

    @field_validator("allowed_tools")
    @classmethod
    def tools_must_be_permitted(cls, tools: Optional[list[str]]) -> Optional[list[str]]:
        # Exact match: the SDK joins this list with commas, so "Read,Bash" as
        # one entry would otherwise smuggle Bash in.
        refused = [tool for tool in tools or [] if tool not in permitted_tools()]
        if refused:
            raise ValueError(f"tools not permitted by this server: {refused}")
        return tools


class SyncResult(BaseModel):
    result: str
    session_id: Optional[str]
    stop_reason: Optional[str]


# ---------------------------------------------------------------------------
# Core streaming generator
# ---------------------------------------------------------------------------

async def _stream_query(req: RunRequest) -> AsyncIterator[dict]:
    """Yield SSE-compatible dicts from a Claude Agent SDK query."""
    options = ClaudeAgentOptions(
        cwd=req.cwd or os.getcwd(),
        # allowed_tools only skips the prompt; tools is what makes the operator's
        # list a hard limit, whatever permission mode the caller picks.
        tools=sorted({tool.split("(")[0] for tool in permitted_tools()}),
        allowed_tools=permitted_tools() if req.allowed_tools is None else req.allowed_tools,
        max_turns=req.max_turns,
        permission_mode=req.permission_mode,
        system_prompt=req.system_prompt,
        model=req.model,
        resume=req.resume,
    )

    session_id: Optional[str] = None

    try:
        async for message in query(prompt=req.prompt, options=options):

            if isinstance(message, SystemMessage):
                if message.subtype == "init":
                    session_id = message.data.get("session_id")
                    yield {"event": "init", "data": json.dumps({"session_id": session_id})}

            elif isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock) and block.text:
                        yield {"event": "text", "data": json.dumps({"text": block.text})}

            elif isinstance(message, ResultMessage):
                if message.is_error:
                    detail = message.result or "; ".join(message.errors or []) or message.subtype
                    yield {"event": "error", "data": json.dumps({"error": detail})}
                    break
                yield {
                    "event": "result",
                    "data": json.dumps({
                        "result": message.result or "",
                        "session_id": session_id,
                        "stop_reason": message.stop_reason,
                    }),
                }

    except CLINotFoundError:
        yield {
            "event": "error",
            "data": json.dumps({
                "error": "Claude Code CLI not found. Install with: pip install claude-agent-sdk"
            }),
        }
    except CLIConnectionError as exc:
        yield {"event": "error", "data": json.dumps({"error": f"Connection error: {exc}"})}
    except Exception as exc:
        log.exception("Unexpected error during query")
        yield {"event": "error", "data": json.dumps({"error": str(exc)})}

    # Not in a finally block: a generator must not yield while being closed,
    # which is what happens when the client disconnects.
    yield {"event": "done", "data": "{}"}


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/sessions", dependencies=[Depends(require_token)])
async def sessions():
    try:
        return {"sessions": [s.__dict__ for s in list_sessions()]}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/run", dependencies=[Depends(require_token)])
async def run_stream(req: RunRequest):
    """Stream Claude responses via Server-Sent Events."""

    async def generator():
        async for event in _stream_query(req):
            yield event

    return EventSourceResponse(generator())


@app.post("/run/sync", response_model=SyncResult, dependencies=[Depends(require_token)])
async def run_sync(req: RunRequest):
    """Run a query and return the final result synchronously."""
    result_text = ""
    session_id = None
    stop_reason = None

    async for event in _stream_query(req):
        if event["event"] == "result":
            payload = json.loads(event["data"])
            result_text = payload.get("result", "")
            session_id = payload.get("session_id")
            stop_reason = payload.get("stop_reason")
        elif event["event"] == "error":
            payload = json.loads(event["data"])
            raise HTTPException(status_code=500, detail=payload.get("error"))

    return SyncResult(result=result_text, session_id=session_id, stop_reason=stop_reason)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Claude Remote Control Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload (dev mode)")
    args = parser.parse_args()

    if not configured_token():
        parser.error(f"{TOKEN_ENV} is not set; refusing to start without a token")

    log.info("Starting Claude Remote Control on %s:%d", args.host, args.port)
    uvicorn.run(
        "remote_control:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
