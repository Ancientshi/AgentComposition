"""AnyTool's hierarchical function navigation, followed by a bounded API subset.

The public interface accepts a query string and a prepared catalog hierarchy.
It returns benchmark tool identifiers. It has no task executor or label input.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
from pathlib import Path
import random
import threading

from baselines.anytool.client import write_json


class SearchBudgetReached(Exception):
    pass


class AnyToolRetriever:
    def __init__(
        self,
        hierarchy,
        prompts,
        functions,
        client,
        *,
        leaf_tool_number=5,
        max_api_number=64,
        max_selected_apis=6,
        max_agent_steps=20,
        max_agents=128,
        max_calls=200,
        max_total_tokens=200000,
        agent_workers=16,
    ):
        self.hierarchy = hierarchy["categories"]
        self.category_descriptions = hierarchy.get("category_descriptions", {})
        self.prompts = prompts
        self.functions = functions
        self.client = client
        self.settings = {
            "leaf_tool_number": leaf_tool_number,
            "max_api_number": max_api_number,
            "max_selected_apis": max_selected_apis,
            "max_agent_steps": max_agent_steps,
            "max_agents": max_agents,
            "max_calls": max_calls,
            "max_total_tokens": max_total_tokens,
            "agent_workers": agent_workers,
            "final_subset_max_calls": 3,
        }
        if min(self.settings.values()) < 1 or max_calls < 4:
            raise ValueError("Search budgets must be positive and max_calls must be at least four")

    def retrieve(self, query, output_dir):
        session = SearchSession(self, query, output_dir)
        return session.run()


class SearchSession:
    def __init__(self, retriever, query, output_dir):
        self.retriever = retriever
        self.query = query
        self.directory = Path(output_dir)
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.executor = ThreadPoolExecutor(max_workers=retriever.settings["agent_workers"])
        self.futures = []
        self.assigned_categories = set()
        self.assigned_tool_groups = set()
        self.pool = {}
        self.calls = []
        self.agent_traces = {}
        self.termination = "all_agents_finished"

    def call(self, messages, functions, phase):
        with self.lock:
            reserve = 0 if phase == "subset" else self.retriever.settings["final_subset_max_calls"]
            tokens = sum(
                (call.get("usage") or {}).get("total_tokens", 0)
                for call in self.calls
                if call["phase"] != "subset"
            )
            token_limit_reached = (
                phase != "subset" and tokens >= self.retriever.settings["max_total_tokens"]
            )
            if len(self.calls) >= self.retriever.settings["max_calls"] - reserve or token_limit_reached:
                self.stop.set()
                self.termination = "search_budget_reached"
                raise SearchBudgetReached()
            # Reserve a slot before concurrent requests so the cap is exact.
            slot = len(self.calls)
            self.calls.append({"phase": phase, "status": "pending"})
        try:
            message, info = self.retriever.client.call(messages, functions, self.directory / "api_calls")
        except Exception:
            self.stop.set()
            with self.lock:
                self.calls[slot]["status"] = "failed"
            raise
        with self.lock:
            self.calls[slot] = {"phase": phase, "status": "completed", **info}
        return message

    def spawn_category(self, category):
        if not isinstance(category, str) or category not in self.retriever.hierarchy:
            return "category not in database"
        with self.lock:
            if category in self.assigned_categories:
                return "category already assigned"
            if len(self.futures) >= self.retriever.settings["max_agents"]:
                return "Agent budget reached"
            self.assigned_categories.add(category)
            future = self.executor.submit(self.category_search, category)
            self.futures.append(future)
        return f"category: {category} assigned"

    def spawn_tools(self, category, tools):
        if category not in self.retriever.hierarchy or not isinstance(tools, list) or not tools:
            return "Category and a nonempty tools list are required"
        if any(
            not isinstance(tool, str) or tool not in self.retriever.hierarchy[category] for tool in tools
        ):
            return "Illegal tool name"
        if len(set(tools)) != len(tools) or len(tools) > self.retriever.settings["leaf_tool_number"]:
            return "Tool count exceeds the leaf limit, or tools are repeated"
        group = (category, tuple(sorted(tools)))
        with self.lock:
            if group in self.assigned_tool_groups:
                return "Tool group already assigned"
            if len(self.futures) >= self.retriever.settings["max_agents"]:
                return "Agent budget reached"
            self.assigned_tool_groups.add(group)
            future = self.executor.submit(self.run_agent, "tool", category, list(tools))
            self.futures.append(future)
        return f"tools {tools} assigned"

    def category_search(self, category):
        tools = list(self.retriever.hierarchy[category])
        if len(tools) <= self.retriever.settings["leaf_tool_number"]:
            return self.spawn_tools(category, tools)
        return self.run_agent("category", category)

    def public_tool_info(self, category, tools):
        return {
            tool: {
                "description": self.retriever.hierarchy[category][tool]["description"],
                "api_list": [
                    {
                        key: api.get(key)
                        for key in (
                            "name",
                            "description",
                            "required_parameters",
                            "optional_parameters",
                            "parameter_metadata",
                        )
                    }
                    for api in self.retriever.hierarchy[category][tool]["api_list"]
                ],
            }
            for tool in tools
        }

    def lookup_api(self, api):
        if not isinstance(api, dict) or any(
            not isinstance(api.get(key), str) for key in ("category_name", "tool_name", "api_name")
        ):
            raise ValueError("Each API requires category_name, tool_name and api_name strings")
        tool = self.retriever.hierarchy.get(api["category_name"], {}).get(api["tool_name"])
        if tool is None:
            raise ValueError("Illegal category or tool name")
        for details in tool["api_list"]:
            if details["name"] == api["api_name"]:
                return details
        raise ValueError("API name not found")

    def detailed_pool(self):
        with self.lock:
            selected = list(self.pool.values())
        details = []
        for api in selected:
            entry = dict(api)
            entry["tool_description"] = self.retriever.hierarchy[api["category_name"]][api["tool_name"]][
                "description"
            ]
            entry["api_description"] = self.lookup_api(api)["description"]
            details.append(entry)
        return details

    def check_solvable(self, include_reason=False):
        functions = [self.retriever.functions["solvable_finish"]]
        messages = [
            {"role": "system", "content": self.retriever.prompts["CHECK_SOLVABLE_BY_FUNCTION_PROMPT"]},
            {
                "role": "user",
                "content": f"Query: {self.query}.  Available_tools: {self.detailed_pool()}. Begin!",
            },
        ]
        for _ in range(5):
            response = self.call(messages, functions, "catalog_sufficiency")
            messages.append(response)
            calls = response.get("tool_calls") or []
            for call in calls:
                feedback = "Call Finish with answer Solvable, Unsolvable, or Unsure"
                if call["function"]["name"].lower() != "finish":
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": feedback})
                    continue
                try:
                    arguments = json.loads(call["function"]["arguments"])
                    answer = arguments["answer"]
                except (ValueError, KeyError, TypeError):
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": feedback})
                    continue
                if not isinstance(answer, str) or answer not in {"Solvable", "Unsolvable", "Unsure"}:
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": feedback})
                    continue
                # This is the pinned code's stop rule, including Unsure.
                if answer != "Unsolvable":
                    self.stop.set()
                    self.termination = "catalog_sufficiency_" + answer.lower()
                status = f"Current API number: {len(self.pool)}. Max API number: {self.retriever.settings['max_api_number']}"
                if include_reason and answer == "Unsolvable":
                    status += (
                        ". The current API list cannot solve the query due to the following reason: "
                        + str(arguments.get("reason") or "")
                    )
                return status
            if not calls:
                messages.append(
                    {
                        "role": "user",
                        "content": "Call Finish with answer Solvable, Unsolvable, or Unsure.",
                    }
                )
        # Pinned verifier returns Unsure after five invalid responses, which
        # main.py treats as a stopping result just like any other Unsure.
        self.stop.set()
        self.termination = "catalog_sufficiency_unsure_after_invalid_replies"
        return f"Current API number: {len(self.pool)}. Max API number: {self.retriever.settings['max_api_number']}"

    def add_apis(self, api_list, category, tools):
        if not isinstance(api_list, list):
            return "api_list must be a list of category/tool/API objects"
        additions = {}
        try:
            for api in api_list:
                details = self.lookup_api(api)
                if api["category_name"] != category or api["tool_name"] not in tools:
                    return "Only APIs from this tool agent's assigned tools may be added"
                additions[details["resource_id"]] = {
                    key: api[key] for key in ("category_name", "tool_name", "api_name")
                }
        except ValueError as error:
            return str(error)
        with self.lock:
            if len(set(self.pool) | set(additions)) > self.retriever.settings["max_api_number"]:
                return f"API number exceeds the maximum {self.retriever.settings['max_api_number']}. Reduce the APIs to be added."
            self.pool.update(additions)
        status = self.check_solvable() if additions and not self.stop.is_set() else "APIs added"
        if len(self.pool) >= self.retriever.settings["max_api_number"]:
            self.stop.set()
            self.termination = "api_pool_budget_reached"
        return status

    def dispatch(self, name, arguments, level, category, tools):
        if name == "Finish":
            return "Finished"
        if name == "get_tools_in_category" and level == "meta":
            requested = arguments.get("category_name")
            return (
                list(self.retriever.hierarchy[requested])
                if requested in self.retriever.hierarchy
                else "Illegal category name"
            )
        if name == "get_tools_descriptions" and level in {"meta", "category"}:
            requested, names = arguments.get("category_name"), arguments.get("tool_list")
            if (
                requested not in self.retriever.hierarchy
                or not isinstance(names, list)
                or len(names) > 10
            ):
                return "Supply a valid category and at most ten tool names"
            if level == "category" and requested != category:
                return "Use this category agent's assigned category"
            if any(name not in self.retriever.hierarchy[requested] for name in names):
                return "Illegal tool name"
            return {name: self.retriever.hierarchy[requested][name]["description"] for name in names}
        if name == "create_agent_category_level" and level == "meta":
            return self.spawn_category(arguments.get("category"))
        if name == "create_agent_tool_level" and level == "category":
            if arguments.get("category") != category:
                return "Use this category agent's assigned category"
            return self.spawn_tools(category, arguments.get("tools"))
        if name == "add_apis_into_api_pool" and level == "tool":
            return self.add_apis(arguments.get("api_list"), category, tools)
        if name == "check_if_request_solvable" and level == "tool":
            return self.check_solvable(include_reason=True)
        return "Function name error"

    def run_agent(self, level, category=None, tools=None):
        prompts, functions = self.retriever.prompts, self.retriever.functions
        if level == "meta":
            categories = list(self.retriever.hierarchy)
            categories = random.Random(123).sample(categories, len(categories))
            inventory = [
                {
                    "category_name": name,
                    "description": self.retriever.category_descriptions.get(name, ""),
                }
                for name in categories
            ]
            system = prompts["META_AGENT_PROMPT"].replace("{categories}", str(inventory))
            user = f"Task description: {self.query}. Please determine relevant categories and assign them use the create_agent_category_level function. Begin!"
            names = [
                "get_tools_in_category",
                "get_tools_descriptions",
                "create_agent_category_level",
                "finish",
            ]
        elif level == "category":
            system = prompts["CATEGORY_AGENT_PROMPT"].replace("{category}", category)
            user = f"Task description: {self.query}. All the tools: {list(self.retriever.hierarchy[category])}. Begin!"
            names = ["get_tools_descriptions", "create_agent_tool_level", "finish"]
        else:
            system = (
                prompts["TOOL_AGENT_PROMPT"]
                .replace("{category}", category)
                .replace("{tools}", str(tools))
            )
            user = f"Task description: {self.query} All the tool description and the contained api_list as a dict: {self.public_tool_info(category, tools)}. Begin!"
            names = ["finish", "check_if_request_solvable", "add_apis_into_api_pool"]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        with self.lock:
            agent_id = len(self.agent_traces)
            trace = {
                "level": level,
                "category": category,
                "tools": tools,
                "messages": messages,
                "termination": "step_limit",
            }
            self.agent_traces[agent_id] = trace
        try:
            for _ in range(self.retriever.settings["max_agent_steps"]):
                if self.stop.is_set():
                    trace["termination"] = "global_stop"
                    break
                response = self.call(messages, [functions[name] for name in names], level)
                messages.append(response)
                calls = response.get("tool_calls") or []
                if not calls:
                    messages.append(
                        {
                            "role": "user",
                            "content": "At each step, you should call a function to actually execute your step.",
                        }
                    )
                    continue
                finished = False
                for call in calls:
                    name = call["function"]["name"]
                    try:
                        arguments = json.loads(call["function"]["arguments"])
                        if not isinstance(arguments, dict):
                            raise ValueError("Function arguments must be a JSON object")
                        result = self.dispatch(name, arguments, level, category, tools)
                    except (ValueError, TypeError, KeyError) as error:
                        result = "Input format error: " + str(error)
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": str(result)})
                    finished = finished or name == "Finish"
                if finished:
                    trace["termination"] = "Finish"
                    break
        except SearchBudgetReached:
            trace["termination"] = "search_budget_reached"
        finally:
            write_json(self.directory / "agents" / f"{agent_id:04d}.json", trace)

    def select_subset(self):
        pool = self.detailed_pool()
        if not pool:
            return []
        schema = json.loads(json.dumps(self.retriever.functions["add_apis_into_api_pool"]))
        schema["name"] = "Finish"
        schema["description"] = (
            "Select the final API subset for the task from the supplied candidate pool."
        )
        schema["parameters"]["properties"]["api_list"]["maxItems"] = self.retriever.settings[
            "max_selected_apis"
        ]
        messages = [
            {
                "role": "system",
                "content": (
                    f"Select at most {self.retriever.settings['max_selected_apis']} APIs that jointly support the user's task "
                    "from the supplied AnyTool candidate pool. Choose complementary APIs and avoid unnecessary or redundant APIs. "
                    "Copy category_name, tool_name, and api_name exactly. Call Finish with the selected api_list."
                ),
            },
            {"role": "user", "content": f"Task description: {self.query}\nAPI candidate pool: {pool}"},
        ]
        for _ in range(self.retriever.settings["final_subset_max_calls"]):
            response = self.call(messages, [schema], "subset")
            messages.append(response)
            calls = response.get("tool_calls") or []
            for call in calls:
                try:
                    if call["function"]["name"] != "Finish":
                        raise ValueError("Call Finish with the selected api_list")
                    selected = json.loads(call["function"]["arguments"])["api_list"]
                    if (
                        not isinstance(selected, list)
                        or len(selected) > self.retriever.settings["max_selected_apis"]
                    ):
                        raise ValueError("The API subset exceeds the component budget")
                    details = [self.lookup_api(api) for api in selected]
                    ids = [api["resource_id"] for api in details]
                    if len(set(ids)) != len(ids) or not set(ids) <= set(self.pool):
                        raise ValueError("Choose distinct APIs from the supplied candidate pool")
                    write_json(
                        self.directory / "subset.json",
                        {"messages": messages, "selected_resource_ids": ids},
                    )
                    return [api["output_token"] for api in details]
                except (ValueError, KeyError, TypeError) as error:
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": str(error)})
            if not calls:
                messages.append(
                    {"role": "user", "content": "Call Finish with an api_list from the supplied pool."}
                )
        raise ValueError("Final subset selection did not produce a valid API list")

    def run(self):
        error = None
        selected = []
        try:
            try:
                self.run_agent("meta")
                while True:
                    with self.lock:
                        pending = [future for future in self.futures if not future.done()]
                    if not pending:
                        break
                    wait(pending, return_when=FIRST_COMPLETED)
                for future in self.futures:
                    future.result()
            finally:
                self.stop.set()
                self.executor.shutdown(wait=True)
            selected = self.select_subset()
        except Exception as failure:
            error = failure
        finally:
            summary = {
                "ok": error is None,
                "selected_tool_tokens": selected,
                "candidate_pool": self.detailed_pool(),
                "termination": self.termination,
                "agents": len(self.agent_traces),
                "calls": self.calls,
                "settings": self.retriever.settings,
                "solvability_stop_rule": "Pinned code stops when the description-only judge returns Solvable or Unsure",
            }
            if error is not None:
                summary["error"] = f"{type(error).__name__}: {error}"
            write_json(self.directory / "retrieval.json", summary)
        if error is not None:
            raise error
        return summary
