#!/usr/bin/env python3
"""Lightweight local MiniMax API helper for generating or updating repo files.

Uses only the Python 3 standard library (no pip install required).
Reads configuration from environment variables (or a local git-ignored `.env`):
  - MINIMAX_API_KEY   (required)
  - MINIMAX_BASE_URL  (default: https://api.minimax.io/v1)
  - MINIMAX_MODEL     (default: MiniMax-M4)
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_BASE_URL = "https://api.minimax.io/v1"
DEFAULT_MODEL = "MiniMax-M4"
PLACEHOLDER_KEY = "your_minimax_api_key_here"

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(dotenv_path: Path) -> None:
    """Load key=value pairs from a local .env file without overriding exported vars."""
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def resolve_repo_path(rel_or_abs: str, *, for_write: bool = False) -> Path:
    """Resolve a path relative to REPO_ROOT and ensure it stays inside the repo."""
    candidate = Path(rel_or_abs)
    resolved = (candidate if candidate.is_absolute() else (REPO_ROOT / candidate)).resolve()
    try:
        rel = resolved.relative_to(REPO_ROOT)
    except ValueError as exc:
        raise ValueError(f"Path '{rel_or_abs}' is outside repository root {REPO_ROOT}") from exc

    lowered_parts = [p.lower() for p in rel.parts]
    name_lower = rel.name.lower()
    is_git_path = ".git" in lowered_parts
    is_env_secret = any(
        p == ".env" or (p.startswith(".env.") and p != ".env.example")
        for p in lowered_parts
    )
    if for_write:
        if not rel.parts or is_git_path or is_env_secret or name_lower.startswith(".env"):
            raise ValueError(f"Refusing to write protected path '{rel}'")
        if resolved.is_dir():
            raise ValueError(f"Target path is a directory: '{rel}'")
    elif is_git_path or is_env_secret:
        raise ValueError(f"Refusing to read protected path '{rel}'")
    return resolved


def strip_thinking_and_fences(text: str, *, unwrap_fence: bool) -> str:
    """Remove <think>...</think> blocks and optionally unwrap a single outer code fence."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>\s*", "", text).strip()
    if unwrap_fence:
        match = re.match(r"^```[a-zA-Z0-9_-]*\r?\n([\s\S]*?)\r?\n```$", cleaned)
        if match:
            cleaned = match.group(1)
        return cleaned + "\n"
    return cleaned


def call_minimax(
    *,
    api_key: str,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: int,
) -> str:
    """Send a chat completion request to MiniMax's OpenAI-compatible endpoint."""
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "reasoning_split": True,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_text = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"MiniMax API HTTP {exc.code} from {endpoint}: {err_text}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error calling {endpoint}: {exc.reason}") from exc
    except (
        json.JSONDecodeError,
        UnicodeDecodeError,
        TimeoutError,
        http.client.HTTPException,
        OSError,
    ) as exc:
        raise RuntimeError(f"Failed to read/parse MiniMax response from {endpoint}: {exc}") from exc

    if not isinstance(body, dict):
        raise RuntimeError(
            f"Unexpected MiniMax response type ({type(body).__name__}): expected JSON object."
        )

    base_resp = body.get("base_resp")
    if isinstance(base_resp, dict) and base_resp.get("status_code") not in (None, 0):
        raise RuntimeError(
            f"MiniMax API error ({base_resp.get('status_code')}): {base_resp.get('status_msg')}"
        )

    choices = body.get("choices") or []
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError(f"Unexpected MiniMax response (no choices): {json.dumps(body)[:400]}")

    message = choices[0].get("message") or {}
    content = message.get("content")
    if not isinstance(content, str):
        raise RuntimeError("MiniMax response message had no string content.")
    return content


def build_messages(
    *,
    instruction: str,
    target_path: Path | None,
    context_paths: list[Path],
) -> list[dict[str, str]]:
    """Build system and user prompts for either file generation/editing or repo Q&A."""
    context_sections: list[str] = []
    for ctx in context_paths:
        rel = ctx.relative_to(REPO_ROOT)
        content = ctx.read_text(encoding="utf-8")
        context_sections.append(f"### Context file: `{rel}`\n```\n{content}\n```")

    context_blob = "\n\n".join(context_sections)

    if target_path is None:
        system_prompt = (
            "You are a web development assistant working on the CODA-Website static site repository. "
            "Provide concise, accurate answers."
        )
        user_parts = []
        if context_blob:
            user_parts.append(context_blob)
        user_parts.append(f"### Request\n{instruction}")
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]

    rel_target = target_path.relative_to(REPO_ROOT)
    exists = target_path.is_file()
    system_prompt = (
        "You are a precise code editor for the CODA-Website repository. "
        "Return ONLY the complete file contents for the requested target file, "
        "with no conversational preamble, explanations, or surrounding commentary."
    )
    user_parts = []
    if context_blob:
        user_parts.append(context_blob)
    if exists:
        existing_content = target_path.read_text(encoding="utf-8")
        user_parts.append(
            f"### Existing target file: `{rel_target}`\n```\n{existing_content}\n```"
        )
        user_parts.append(
            f"### Edit instruction for `{rel_target}`\n{instruction}\n\n"
            f"Output the complete updated contents of `{rel_target}`."
        )
    else:
        user_parts.append(
            f"### New target file: `{rel_target}`\n{instruction}\n\n"
            f"Output the complete contents for the new file `{rel_target}`."
        )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate, update, or query files in CODA-Website via the MiniMax API."
    )
    parser.add_argument(
        "instruction",
        nargs="?",
        help="Prompt or edit instruction for MiniMax.",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        dest="prompt_opt",
        help="Prompt or edit instruction (alternative to positional argument).",
    )
    parser.add_argument(
        "-f",
        "--file",
        dest="target_file",
        help="Repo-relative path to generate or update in place (omit for read-only output).",
    )
    parser.add_argument(
        "-c",
        "--context",
        nargs="+",
        action="extend",
        default=[],
        help="Additional repo-relative files to include as read-only context.",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help=f"Override model ID (defaults to MINIMAX_MODEL or {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview generated file content on stdout without writing to disk.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="HTTP request timeout in seconds (default: 120).",
    )
    args = parser.parse_args()
    if args.prompt_opt:
        args.instruction = args.prompt_opt
    elif args.instruction is None and args.context:
        # Handle `-c file1 file2 "instruction"` where nargs="+" consumed the trailing prompt
        last = args.context[-1]
        if not (REPO_ROOT / last).is_file():
            args.instruction = args.context.pop()
    if not args.instruction:
        parser.error("an instruction/prompt is required.")
    return args


def main() -> int:
    load_dotenv(REPO_ROOT / ".env")
    args = parse_args()

    api_key = os.environ.get("MINIMAX_API_KEY", "").strip()
    if not api_key or api_key == PLACEHOLDER_KEY:
        print(
            "Error: MINIMAX_API_KEY is not set.\n"
            "Export it in your terminal (`export MINIMAX_API_KEY='...'`) "
            "or add it to a local git-ignored `.env` file.",
            file=sys.stderr,
        )
        return 1

    base_url = os.environ.get("MINIMAX_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL
    model = (args.model or os.environ.get("MINIMAX_MODEL", DEFAULT_MODEL)).strip() or DEFAULT_MODEL

    try:
        target_path = (
            resolve_repo_path(args.target_file, for_write=True) if args.target_file else None
        )
        context_paths = [resolve_repo_path(p, for_write=False) for p in args.context]
        for ctx in context_paths:
            if not ctx.is_file():
                raise FileNotFoundError(f"Context file not found: {ctx.relative_to(REPO_ROOT)}")
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    messages = build_messages(
        instruction=args.instruction,
        target_path=target_path,
        context_paths=context_paths,
    )

    try:
        raw_reply = call_minimax(
            api_key=api_key,
            base_url=base_url,
            model=model,
            messages=messages,
            timeout=args.timeout,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    output = strip_thinking_and_fences(raw_reply, unwrap_fence=target_path is not None)

    if target_path is not None and not output.strip():
        print(
            f"Error: MiniMax returned empty output for target '{target_path.relative_to(REPO_ROOT)}'.",
            file=sys.stderr,
        )
        return 1

    if target_path is None or args.dry_run:
        sys.stdout.write(output)
        if not output.endswith("\n"):
            sys.stdout.write("\n")
        return 0

    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(output, encoding="utf-8")
    print(f"Updated {target_path.relative_to(REPO_ROOT)} ({len(output)} chars) using {model}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
