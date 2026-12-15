"""OpenAI-compatible function calls with persisted requests and response caching."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
import urllib.error
import urllib.request


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class ChatClient:
    def __init__(
        self,
        api_base_url,
        model,
        api_key_env="OPENAI_API_KEY",
        timeout=180,
        retries=5,
        concurrency=8,
        temperature=1.0,
        max_completion_tokens=None,
    ):
        self.url = api_base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.retries = retries
        self._semaphore = threading.BoundedSemaphore(concurrency)
        self.temperature = temperature
        self.max_completion_tokens = max_completion_tokens

    def call(self, messages, functions, cache_dir):
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": [{"type": "function", "function": function} for function in functions],
            "tool_choice": "auto",
            "seed": 123,
            "temperature": self.temperature,
        }
        if self.max_completion_tokens is not None:
            payload["max_completion_tokens"] = self.max_completion_tokens
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        directory = Path(cache_dir)
        response_path = directory / f"{digest}.response.json"
        if response_path.exists():
            response = json.loads(response_path.read_text(encoding="utf-8"))
            cached = True
            attempts = 0
        else:
            headers = {"Content-Type": "application/json"}
            key = os.environ.get(self.api_key_env)
            if key:
                headers["Authorization"] = "Bearer " + key
            request = urllib.request.Request(self.url, data=encoded, headers=headers, method="POST")
            write_json(directory / f"{digest}.request.json", payload)
            for attempt in range(self.retries):
                try:
                    with self._semaphore:
                        with urllib.request.urlopen(request, timeout=self.timeout) as stream:
                            response = json.load(stream)
                    break
                except urllib.error.HTTPError as error:
                    if error.code not in {408, 429, 500, 502, 503, 504} or attempt + 1 == self.retries:
                        raise RuntimeError(f"Chat endpoint returned HTTP {error.code}") from error
                except (urllib.error.URLError, TimeoutError):
                    if attempt + 1 == self.retries:
                        raise
                time.sleep(min(30, 2**attempt))
            if not isinstance(response, dict) or not response.get("choices"):
                raise ValueError("Chat endpoint returned no completion")
            write_json(response_path, response)
            cached = False
            attempts = attempt + 1
        message = dict(response["choices"][0]["message"])
        returned_model = response.get("model")
        version_suffix = r"(?:-(?:\d{4}-\d{2}-\d{2}|\d{8}|v\d+(?:\.\d+)*))?"
        if (
            not isinstance(returned_model, str)
            or re.fullmatch(re.escape(self.model) + version_suffix, returned_model) is None
        ):
            raise ValueError(
                f"Requested model {self.model!r}, but the endpoint returned {returned_model!r}"
            )
        legacy = message.pop("function_call", None)
        if legacy and not message.get("tool_calls"):
            message["tool_calls"] = [
                {"id": "legacy_" + digest[:16], "type": "function", "function": legacy}
            ]
        allowed_fields = {"role", "content", "tool_calls"}
        message = {key: value for key, value in message.items() if key in allowed_fields}
        message["role"] = "assistant"
        return message, {
            "request_sha256": digest,
            "cached": cached,
            "transport_attempts": attempts,
            "requested_model": self.model,
            "returned_model": returned_model,
            "usage": response.get("usage"),
        }
