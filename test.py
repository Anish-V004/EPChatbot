"""Interactive chat CLI for the local `agentbricks dev` server."""

from __future__ import annotations

import argparse
import json
import sys
import uuid

import httpx


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="test.py",
        description="Interactive chat loop against the local Agent Bricks dev server.",
    )
    parser.add_argument(
        "query",
        nargs="*",
        help="Optional initial question before entering the interactive chat loop.",
    )
    parser.add_argument(
        "--url",
        default="http://localhost:8000/api/invocations",
        help="Invocations endpoint URL (default: http://localhost:8000/api/invocations).",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Optional session_id to resume an existing conversation.",
    )
    return parser.parse_args(argv)


def _send_turn(client: httpx.Client, url: str, session_id: str, question: str) -> None:
    payload = {
        "id": str(uuid.uuid4()),
        "session_id": session_id,
        "stream": True,
        "input": [{"role": "user", "content": question}],
    }

    with client.stream(
        "POST",
        url,
        json=payload,
        headers={"Content-Type": "application/json"},
    ) as resp:
        if resp.status_code >= 400:
            print(
                f"HTTP {resp.status_code}: {resp.read().decode('utf-8', errors='replace')}",
                file=sys.stderr,
            )
            return

        streaming_deltas = False
        for raw_line in resp.iter_lines():
            if not raw_line or not raw_line.startswith("data:"):
                continue
            raw = raw_line[len("data:") :].strip()
            if not raw or raw == "[DONE]":
                continue
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                continue

            etype = event.get("type", "")
            if etype == "genie.reasoning":
                print(f"\n[{event.get('agent')}] Reasoning: {event.get('text')}")
            elif etype == "genie.sql":
                print(f"\n[{event.get('agent')}] SQL ({event.get('name')}): {event.get('arguments')}")
            elif etype == "genie.sql_result":
                print(f"\n[{event.get('agent')}] SQL Result:\n{event.get('output')}")
            elif etype == "genie.answer":
                print(f"\n[{event.get('agent')}] Genie Answer:\n{event.get('text')}")
            elif etype == "delta":
                content = event.get("content")
                if isinstance(content, str) and content:
                    if not streaming_deltas:
                        print("\n[Supervisor]: ", end="", flush=True)
                        streaming_deltas = True
                    print(content, end="", flush=True)
            elif etype == "message" and not streaming_deltas:
                msg = event.get("message", {})
                if msg.get("role") == "assistant" and msg.get("content"):
                    print(f"\n[Supervisor]: {msg.get('content')}")
        if streaming_deltas:
            print()


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    session_id = args.session_id or str(uuid.uuid4())
    print(f"Connected to {args.url} (session_id={session_id})")
    print("Type your question, or 'exit' / 'quit' to stop.\n")

    initial_query = " ".join(args.query).strip()

    with httpx.Client(timeout=httpx.Timeout(480.0, connect=10.0)) as client:
        if initial_query:
            print(f"You: {initial_query}")
            try:
                _send_turn(client, args.url, session_id, initial_query)
            except httpx.ConnectError:
                print(
                    f"Could not connect to {args.url}. Is `agentbricks dev` running?",
                    file=sys.stderr,
                )
                return 1

        while True:
            try:
                question = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            if not question:
                continue
            if question.lower() in {"exit", "quit", "q"}:
                break

            try:
                _send_turn(client, args.url, session_id, question)
            except httpx.ConnectError:
                print(
                    f"Could not connect to {args.url}. Is `agentbricks dev` running?",
                    file=sys.stderr,
                )
                return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
