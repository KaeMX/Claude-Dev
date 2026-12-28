"""
Claude Remote Control Client

Example client that talks to the remote_control.py server.

The token is read from CLAUDE_REMOTE_TOKEN, the same variable the server uses.

Usage:
    # Streaming (prints text as it arrives)
    python client.py "List all Python files in /tmp"

    # Sync (waits for complete result)
    python client.py --sync "What is 2+2?"

    # With options
    python client.py --cwd /my/project --tools Read,Glob "Explain this codebase"

    # Resume a previous session
    python client.py --resume <session_id> "Continue where we left off"
"""

import argparse
import json
import os
import sys

import requests


def auth_headers() -> dict:
    token = os.environ.get("CLAUDE_REMOTE_TOKEN", "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def run_sync(base_url: str, payload: dict) -> None:
    resp = requests.post(
        f"{base_url}/run/sync", json=payload, timeout=300, headers=auth_headers()
    )
    resp.raise_for_status()
    data = resp.json()
    print(data["result"])
    if data.get("session_id"):
        print(f"\n[session_id: {data['session_id']}]", file=sys.stderr)


def run_stream(base_url: str, payload: dict) -> None:
    with requests.post(
        f"{base_url}/run",
        json=payload,
        stream=True,
        timeout=300,
        headers={"Accept": "text/event-stream", **auth_headers()},
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            line = line.decode() if isinstance(line, bytes) else line
            if line.startswith("data:"):
                raw = line[5:].strip()
                if not raw or raw == "{}":
                    continue
                try:
                    payload_data = json.loads(raw)
                except json.JSONDecodeError:
                    continue
            elif line.startswith("event:"):
                event_name = line[6:].strip()
                if event_name == "done":
                    break
                if event_name == "error":
                    continue
                continue
            else:
                continue

            if "text" in payload_data:
                print(payload_data["text"], end="", flush=True)
            elif "result" in payload_data:
                sid = payload_data.get("session_id")
                if sid:
                    print(f"\n[session_id: {sid}]", file=sys.stderr)
            elif "error" in payload_data:
                print(f"\nError: {payload_data['error']}", file=sys.stderr)
                sys.exit(1)

        print()  # final newline


def main():
    parser = argparse.ArgumentParser(description="Claude Remote Control Client")
    parser.add_argument("prompt", help="Prompt to send to Claude")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Server URL")
    parser.add_argument("--sync", action="store_true", help="Wait for full result")
    parser.add_argument("--cwd", help="Working directory for Claude")
    parser.add_argument("--tools", help="Comma-separated list of allowed tools")
    parser.add_argument("--resume", help="Session ID to resume")
    parser.add_argument("--max-turns", type=int, default=20)
    args = parser.parse_args()

    payload: dict = {
        "prompt": args.prompt,
        "max_turns": args.max_turns,
    }
    if args.cwd:
        payload["cwd"] = args.cwd
    if args.tools:
        payload["allowed_tools"] = [t.strip() for t in args.tools.split(",")]
    if args.resume:
        payload["resume"] = args.resume

    try:
        if args.sync:
            run_sync(args.url, payload)
        else:
            run_stream(args.url, payload)
    except requests.ConnectionError:
        print(f"Cannot connect to server at {args.url}. Is it running?", file=sys.stderr)
        sys.exit(1)
    except requests.HTTPError as exc:
        print(f"HTTP error: {exc}", file=sys.stderr)
        if exc.response.status_code == 401:
            print("Set CLAUDE_REMOTE_TOKEN to the server's token.", file=sys.stderr)
        else:
            print(exc.response.text, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
