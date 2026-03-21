"""
Claude Remote Control Server

HTTP + Server-Sent Events server that accepts Claude Agent SDK commands
and streams results back to remote clients.

Usage:
    python remote_control.py [--host 0.0.0.0] [--port 8000]

Endpoints:
    POST /run          — Run a Claude prompt (SSE stream)
    POST /run/sync     — Run a Claude prompt (wait for full result)
    GET  /health       — Health check
    GET  /sessions     — List past sessions
"""

import argparse
import asyncio
import json
import logging
import os
from typing import AsyncIterator, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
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
# Request / Response models
# ---------------------------------------------------------------------------

class RunRequest(BaseModel):
    prompt: str
    cwd: Optional[str] = None
    allowed_tools: Optional[list[str]] = None
    max_turns: Optional[int] = 20
    permission_mode: Optional[str] = "default"
    system_prompt: Optional[str] = None
    model: Optional[str] = None
    resume: Optional[str] = None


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
        allowed_tools=req.allowed_tools or ["Read", "Write", "Edit", "Bash", "Glob", "Grep"],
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
                yield {
                    "event": "result",
                    "data": json.dumps({
                        "result": message.result,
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
    finally:
        yield {"event": "done", "data": "{}"}


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/sessions")
async def sessions():
    try:
        return {"sessions": [s.__dict__ for s in list_sessions()]}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/run")
async def run_stream(req: RunRequest):
    """Stream Claude responses via Server-Sent Events."""

    async def generator():
        async for event in _stream_query(req):
            yield event

    return EventSourceResponse(generator())


@app.post("/run/sync", response_model=SyncResult)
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

    log.info("Starting Claude Remote Control on %s:%d", args.host, args.port)
    uvicorn.run(
        "remote_control:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
