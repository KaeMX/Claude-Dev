# Claude Remote Control

A small HTTP server that runs Claude Agent SDK prompts on this machine and returns the result, plus a command-line client.

## Run

```bash
pip install -r requirements.txt
export CLAUDE_REMOTE_TOKEN=$(openssl rand -hex 32)
python remote_control.py
```

The server does not start without `CLAUDE_REMOTE_TOKEN`. Claude itself must also be signed in on the machine, for example with `ANTHROPIC_API_KEY`.

In another terminal, with the same `CLAUDE_REMOTE_TOKEN` value set:

```bash
python client.py "Explain this codebase"
python client.py --sync --cwd /my/project --tools Read,Glob "List the entry points"
python client.py --resume <session_id> "Continue"
```

## Endpoints

| Endpoint | Token | Purpose |
| --- | --- | --- |
| `POST /run` | yes | Run a prompt, stream events (SSE) |
| `POST /run/sync` | yes | Run a prompt, return the final result |
| `GET /sessions` | yes | List past Claude sessions on this machine |
| `GET /health` | no | Health check |

Send the token as `Authorization: Bearer <token>`. Without it the answer is 401.

## What a caller can do

- **Tools:** `Read,Write,Edit,Glob,Grep`. Change the list with `CLAUDE_REMOTE_ALLOWED_TOOLS` on the server. Bash is off; adding `Bash` to the list gives callers a shell.
- **Permission modes:** `default`, `acceptEdits`, `plan`, `dontAsk`. `bypassPermissions` and `auto` are refused.
- **Directory:** the caller picks `cwd`, and that project's Claude settings load with it, including hooks, which can run shell commands. The server does not confine Claude to a folder.

Treat the token like a login to this machine: whoever has it can read and change files that the server's user can.

## Access from another machine

The server speaks plain HTTP, so the token would cross the network unencrypted. Keep it on localhost and use an SSH tunnel:

```bash
ssh -L 8000:127.0.0.1:8000 user@server
```

If you do use `--host 0.0.0.0`, put a TLS proxy in front of it.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The Agent SDK is mocked, so tests need no API key and call no model.
