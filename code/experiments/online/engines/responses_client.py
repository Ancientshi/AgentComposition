"""Stateless Responses tool transport; preserve all replayable response items."""

import copy
import json
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
from settings import REASONING_EFFORT
from fixed_common import Client as ChatClient, digest, save


class Client(ChatClient):
    def __init__(self, config):
        super().__init__(config)
        self.responses_url = config["base_url"].rstrip("/") + "/responses"
        self._states = {}
        self._lock = threading.Lock()

    def __call__(self, model, messages, record, tools=None, max_tokens=5000, json_mode=False):
        if not tools:
            return super().__call__(model, messages, record, tools, max_tokens, json_mode)
        record = Path(record)
        key = str(record.parent.resolve())
        with self._lock:
            state = self._states.get(key)
        if state is None:
            # Reconstruct from the immediately preceding saved call after a restart.
            previous = sorted(
                p
                for p in record.parent.glob("*.json")
                if p.name < record.name and not any(s in p.name for s in ["request", "error"])
            )
            for p in reversed(previous):
                old = json.loads(p.read_text())
                if "raw_responses" in old:
                    state = {
                        "input": old["request"]["input"] + old["raw_responses"]["output"],
                        "cursor": old["message_count"] + 1,
                    }
                    break
        if state is None:
            context = copy.deepcopy(messages)
        else:
            context = copy.deepcopy(state["input"])
            for m in messages[state["cursor"] :]:
                if m["role"] != "tool":
                    raise RuntimeError(
                        "Unexpected continuation message; refusing to discard reasoning context"
                    )
                context.append(
                    {
                        "type": "function_call_output",
                        "call_id": m["tool_call_id"],
                        "output": m["content"],
                    }
                )
        payload = {
            "model": model,
            "input": context,
            "store": False,
            "reasoning": {"effort": REASONING_EFFORT},
            "include": ["reasoning.encrypted_content"],
            "max_output_tokens": max_tokens,
            "tools": [
                dict(type="function", **{**copy.deepcopy(t["function"]), "strict": False}) for t in tools
            ],
        }
        h = digest(payload)
        if record.exists():
            saved = json.loads(record.read_text())
            assert saved["request_sha256"] == h
            raw = saved["raw_responses"]
            response = saved["response"]
        else:
            save(record.with_suffix(".request.json"), payload)
            headers = {"Content-Type": "application/json"}
            if self.secret:
                headers["Authorization"] = "Bearer " + self.secret
            for attempt in range(3):
                try:
                    req = urllib.request.Request(
                        self.responses_url, data=json.dumps(payload).encode(), headers=headers
                    )
                    with self.opener.open(req, timeout=240) as f:
                        raw = json.load(f)
                    break
                except urllib.error.HTTPError as e:
                    body = e.read().decode(errors="replace")[:2000]
                    if self.secret:
                        body = body.replace(self.secret, "[REDACTED]")
                    save(
                        record.with_suffix(".http_error_" + str(attempt) + ".json"),
                        {"status": e.code, "body": body},
                    )
                    if e.code not in [408, 429, 500, 502, 503, 504] or attempt == 2:
                        raise RuntimeError("Responses API HTTP " + str(e.code)) from None
                    time.sleep(3 * (attempt + 1))
            if raw.get("model") != model:
                raise RuntimeError("Provider returned a different model identity")
            if raw.get("status") not in ["completed", "incomplete"]:
                raise RuntimeError("Unexpected Responses status: " + str(raw.get("status")))
            calls = [
                dict(
                    id=o["call_id"],
                    type="function",
                    function={"name": o["name"], "arguments": o["arguments"]},
                )
                for o in raw.get("output", [])
                if o["type"] == "function_call"
            ]
            text = "\n".join(
                c.get("text", "")
                for o in raw.get("output", [])
                if o["type"] == "message"
                for c in o.get("content", [])
                if c["type"] == "output_text"
            )
            message = {"role": "assistant", "content": text or None}
            if calls:
                message["tool_calls"] = calls
            response = {
                "model": model,
                "choices": [{"message": message}],
                "usage": raw.get("usage"),
                "responses_status": raw.get("status"),
                "incomplete_details": raw.get("incomplete_details"),
            }
            save(
                record,
                {
                    "request_sha256": h,
                    "request": payload,
                    "raw_responses": raw,
                    "response": response,
                    "message_count": len(messages),
                },
            )
        with self._lock:
            self._states[key] = {"input": context + raw["output"], "cursor": len(messages) + 1}
        return response
