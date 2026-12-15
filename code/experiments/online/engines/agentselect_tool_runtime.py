"""Shared, bounded tool-call recovery for new paired AgentSelect runs."""

import hashlib
import json
import math
import re

VERSION = "agentselect-tool-recovery-v1"
LEGACY = "legacy"
MODEL_TURNS = 12
TOOL_ATTEMPTS = 24
REPAIR_TURNS = 2
TOOL_MARKUP = re.compile(r"^\s*(?:<tool_call\b|<function=|<\|tool_call)", re.MULTILINE)


def _type_matches(value, kind):
    if isinstance(kind, list):
        return any(_type_matches(value, alternative) for alternative in kind)
    if kind == "number":
        return type(value) is int or (type(value) is float and math.isfinite(value))
    if kind == "integer":
        return type(value) is int
    expected = {"string": str, "boolean": bool, "array": list, "object": dict, "null": type(None)}
    return kind not in expected or type(value) is expected[kind]


class ToolRuntime:
    """Keep validation and self-review inside the existing model and tool budgets."""

    def __init__(self, tools):
        self.schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
        self.names = sorted(self.schemas, key=len, reverse=True)
        self.ids = set()
        self.repair_turns = 0
        self.retry_tool = None
        self.draft = None
        self.audit = []

    def tools_for_turn(self, tools):
        retry_tool, self.retry_tool = self.retry_tool, None
        if retry_tool is None:
            return tools, None
        return [tool for tool in tools if tool["function"]["name"] == retry_tool], retry_tool

    def _split(self, name, arguments):
        """Recover only exact configured names separated by complete JSON objects."""
        if name in self.schemas:
            return [(name, arguments)]
        remaining = name.strip()
        parts = []
        decoder = json.JSONDecoder()
        while remaining:
            match = next((tool for tool in self.names if remaining.startswith(tool)), None)
            if not match:
                break
            remaining = remaining[len(match):].lstrip()
            if not remaining and parts:
                return parts + [(match, arguments)]
            try:
                value, end = decoder.raw_decode(remaining)
            except ValueError:
                break
            if not isinstance(value, dict):
                break
            parts.append((match, remaining[:end]))
            remaining = remaining[end:].lstrip()
        raise ValueError("Use one exact configured function name per call.")

    def _arguments(self, name, raw):
        try:
            arguments = json.loads(raw)
        except (ValueError, TypeError):
            raise ValueError("Arguments must be a valid JSON object. Check string quoting and escaping.") from None
        if not isinstance(arguments, dict):
            raise ValueError("Arguments must be a JSON object.")
        schema = self.schemas[name]
        missing = [key for key in schema.get("required", []) if key not in arguments]
        if missing:
            raise ValueError("Missing required argument(s): " + ", ".join(missing) + ".")
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False and arguments.keys() - properties.keys():
            raise ValueError("Use only the arguments declared by the tool schema.")
        for key, spec in properties.items():
            if key not in arguments:
                continue
            if not _type_matches(arguments[key], spec.get("type")):
                raise ValueError(f"Argument {key} must have type {spec['type']}.")
            if "enum" in spec and arguments[key] not in spec["enum"]:
                raise ValueError(f"Argument {key} must be one of the schema's allowed values.")
        try:
            return json.dumps(arguments, ensure_ascii=False, allow_nan=False)
        except ValueError:
            raise ValueError("Arguments cannot contain NaN or infinity.") from None

    def inspect(self, message, turn):
        """Return a clean provider message and validation events for rejected calls."""
        accepted, rejected = [], []

        def reject(name, error):
            rejected.append({"turn": turn, "tool_name": name, "arguments": None,
                             "output": {"mode": "validation", "error": str(error), "action_executed": False}})

        raw_calls = message.get("tool_calls")
        if raw_calls and not isinstance(raw_calls, list):
            reject("tool_protocol", "Tool calls must be a list.")
            raw_calls = []
        batch_ids = set()
        for call in raw_calls or []:
            name = "tool_protocol"
            try:
                call_id = call["id"]
                fn = call["function"]
                raw_name = fn["name"]
                if not isinstance(call_id, str) or not call_id or call_id in batch_ids:
                    raise ValueError("Each tool call needs a distinct nonempty ID.")
                batch_ids.add(call_id)
                if call.get("type", "function") != "function":
                    raise ValueError("Only structured function calls are supported.")
                if not isinstance(raw_name, str):
                    raise ValueError("Each tool call needs a configured function name.")
                name = raw_name if raw_name in self.schemas else name
                parts = self._split(raw_name, fn.get("arguments"))
            except (KeyError, TypeError, AttributeError, ValueError) as error:
                reject(name, error if isinstance(error, ValueError) else "Malformed tool-call envelope.")
                continue
            for index, (name, arguments) in enumerate(parts):
                try:
                    arguments = self._arguments(name, arguments)
                    normalized_id = call_id
                    if index or call_id in self.ids:
                        normalized_id = hashlib.sha256(f"{turn}:{call_id}:{index}".encode()).hexdigest()[:32]
                    if normalized_id in self.ids:
                        raise ValueError("Each tool call needs a distinct ID.")
                except ValueError as error:
                    reject(name, error)
                    continue
                self.ids.add(normalized_id)
                accepted.append({"id": normalized_id, "type": "function",
                                 "function": {"name": name, "arguments": arguments}})
            if len(parts) > 1:
                self.audit.append({"turn": turn, "kind": "split_call", "call_id": call_id,
                                   "tools": [name for name, _ in parts]})
        content = message.get("content") or ""
        if TOOL_MARKUP.search(content):
            reject("tool_protocol", "Submit tool actions using the structured tool-call interface.")
            content = ""
        clean = {"role": "assistant", "content": content}
        if accepted:
            clean["tool_calls"] = accepted
        return clean, rejected

    def request_repair(self, messages, rejected, turn, tool_count):
        if not rejected or self.repair_turns >= REPAIR_TURNS or not self.can_check(turn, tool_count):
            return False
        self.repair_turns += 1
        names = {event["tool_name"] for event in rejected}
        if len(names) == 1 and names <= self.schemas.keys():
            self.retry_tool = next(iter(names))
        details = list(dict.fromkeys(f"{e['tool_name']}: {e['output']['error']}" for e in rejected))
        messages.append({"role": "user", "content": (
            "Execution feedback. These calls were rejected before dispatch. "
            + " ".join(details)
            + " Retry only the failed operation if it is needed for the original request. "
              "Use a separate structured call for each configured function, with valid JSON arguments. "
              "Derive the arguments from the original request and observations. "
              "Keep any successful observations already returned."
        )})
        self.audit.append({"turn": turn, "kind": "same_model_repair", "target_tool": self.retry_tool,
                           "rejected_count": len(rejected)})
        return True

    def can_check(self, turn, tool_count):
        # Leave room for one new action and a subsequent answer.
        return bool(self.schemas) and turn < MODEL_TURNS - 2 and tool_count < TOOL_ATTEMPTS

    def request_review(self, messages, draft, turn, tool_count):
        if not draft or self.draft is not None or not self.can_check(turn, tool_count):
            return False
        self.draft = draft
        messages.append({"role": "user", "content": (
            "Before finalizing, compare the original request with the available tool observations. "
            "If a material part is still missing and a configured tool can supply it, make the relevant call. "
            "Keep successful observations, and avoid repeating calls that already answered the same part. "
            "Otherwise give the final answer, identifying requested details the observations do not support."
        )})
        self.audit.append({"turn": turn, "kind": "completion_review"})
        return True


def patch_executor(source):
    """Apply only the guarded AgentSelect loop changes to a verified executor snapshot."""
    changes = (
        ("from action_adapter import", "from agentselect_tool_runtime import ToolRuntime\nfrom action_adapter import"),
        ("def api(model,messages,record,tools=None,max_tokens=5000):",
         "def api(model,messages,record,tools=None,max_tokens=5000,required_tool=None):"),
        ("    if uses_action_adapter(model,tools):payload=adapt_request(payload)\n",
         "    if uses_action_adapter(model,tools):payload=adapt_request(payload)\n"
         "    elif required_tool:\n"
         "        payload['tool_choice']={'type':'function','function':{'name':required_tool}}\n"),
        ("            if e.code==429 and not gpt:\n",
         "            if e.code in (400,422) and 'tool_choice' in payload and attempt<5:\n"
         "                dump(record.with_suffix('.required_tool.request.json'),payload)\n"
         "                del payload['tool_choice']\n"
         "                request_sha=digest(payload)\n"
         "                dump(record.with_suffix('.request.json'),payload)\n"
         "                continue\n"
         "            if e.code==429 and not gpt:\n"),
        ("    skill_reads=[];protocol_errors=[]", "    skill_reads=[];protocol_errors=[]\n    runtime=ToolRuntime(tool_schemas) if not native else None"),
        ("            result=api(model,messages,trial/'api'/f'{turn:02d}.json',tool_schemas,max_tokens=6000 if native else 4000)",
         "            offered,required_tool=runtime.tools_for_turn(tool_schemas) if runtime else (tool_schemas,None)\n"
         "            result=api(model,messages,trial/'api'/f'{turn:02d}.json',offered,"
         "max_tokens=6000 if native else 4000,required_tool=required_tool)"),
        ("                    parsed=parse_response(result,tools=tool_schemas)",
         "                    parsed=parse_response(result,tools=offered)"),
        ("            msg=result['choices'][0]['message']\n",
         "            msg=result['choices'][0]['message']\n"
         "            rejected=[]\n"
         "            if runtime:\n"
         "                msg,rejected=runtime.inspect(msg,turn)\n"
         "                events.extend(rejected)\n"
         "                tool_count+=len(rejected)\n"),
        ("            m.setdefault('role','assistant');messages.append(m)\n"
         "            if not msg.get('tool_calls'):\n"
         "                final=msg.get('content') or '';termination='final_answer';break",
         "            m.setdefault('role','assistant')\n"
         "            if m.get('tool_calls') or m.get('content') or not runtime:\n"
         "                messages.append(m)\n"
         "            if not msg.get('tool_calls'):\n"
         "                if runtime and rejected:\n"
         "                    if runtime.request_repair(messages,rejected,turn,tool_count):\n"
         "                        dump(trial/'trajectory_partial.json',{'messages':messages,'events':events,'tool_runtime':runtime.audit})\n"
         "                        continue\n"
         "                    termination='tool_protocol_error';break\n"
         "                final=msg.get('content') or ''\n"
         "                if runtime and runtime.request_review(messages,final,turn,tool_count):\n"
         "                    final='';continue\n"
         "                termination='final_answer';break"),
        ("            dump(trial/'trajectory_partial.json',{'messages':messages,'events':events})\n        artifacts,verifier=",
         "            if runtime:\n"
         "                runtime.request_repair(messages,rejected,turn,tool_count)\n"
         "            dump(trial/'trajectory_partial.json',{'messages':messages,'events':events,"
         "'tool_runtime':runtime.audit if runtime else []})\n"
         "        if runtime and not final and runtime.draft is not None:\n"
         "            final=runtime.draft\n"
         "        artifacts,verifier="),
        ("        dump(result_file,record)\n",
         "        if runtime:\n"
         "            record['tool_runtime']=runtime.audit\n"
         "        dump(result_file,record)\n"),
    )
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f"Unexpected AgentSelect executor; missing or ambiguous hook: {old.splitlines()[0]}")
        source = source.replace(old, new, 1)
    compile(source, "run_experiment.py", "exec")
    return source
