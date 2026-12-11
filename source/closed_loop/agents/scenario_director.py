"""AI Director interface for high-level natural-language emergency design.

The director is deliberately a bounded planner.  It may propose an event
primitive and parameters, but it cannot create map IDs, actors, lanes, or
executable code.  ``compile_director_plan`` clamps the proposal to the local
executor contract and returns an audit record.  The caller must still run the
normal traffic simulation and collision checks.

The HTTP client accepts OpenAI-compatible ``/chat/completions`` and
``/responses`` endpoints. The web page URL of a provider is not an API
endpoint; pass the API base URL shown by that provider instead.
"""
from __future__ import annotations

import json
import os
import base64
import http.client
import socket
import ssl
import time
import urllib.error
import urllib.request
from urllib.parse import urljoin, urlsplit
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from closed_loop.simulation.scenario_profiles import DRIVER_STYLES, normalize_driver_style
from closed_loop.agents.director_executor_collaboration import EVENT_THREAT_GAP_BOUNDS_M, NEXT_EVENT_RECOVERY_REQUIREMENTS_M


DIRECTOR_SCHEMA = "director.event_plan.v1"
ALLOWED_PRIMITIVES = {
    "lead_vehicle_hard_brake",
    "left_cutin",
    "right_cutin",
}
TRAFFIC_PROFILES = {"urban_sparse", "urban_moderate", "urban_dense"}
REASONING_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
API_FORMATS = {"chat", "responses"}
DEFAULT_DIRECTOR_TIMEOUT_S = 240.0
DIRECTOR_TIMEOUT_RETRIES = 1
DIRECTOR_CONNECTION_RETRIES = 2
EXECUTOR_REPAIR_PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "executor_repair_agent_zh.md"
def _config_value(key: str, *aliases: str, default: str | None = None,
                  allow_empty: bool = False) -> str | None:
    for name in (key, *aliases):
        value = os.environ.get(name)
        if value is not None and (value or allow_empty):
            return value
    return default


def _executor_repair_system_prompt() -> str:
    """Load the stable Executor AI contract from the repository prompt file.

    Keeping the long collaboration and repair guidance in a versioned prompt
    makes it reviewable and lets the API request carry the same background as
    the local executor without burying policy in the transport function.
    """
    try:
        prompt = EXECUTOR_REPAIR_PROMPT_PATH.read_text(encoding="utf-8").strip()
    except OSError:
        # Keep API calls usable in a packaged deployment where optional prompt
        # assets may be omitted; the response schema and allowlist still bound
        # what can be applied locally.
        prompt = (
            "你是执行器轨迹修复 Agent。只对当前失败 event 做一次有边界的数值修复，"
            "不能改变道路拓扑、action、actor identity 或 event order；无法保证完整生命周期安全时返回 defer。"
        )
    return prompt


def configured_director_timeout() -> float:
    """Return a bounded timeout for slow reasoning/model gateways."""
    raw = os.environ.get("DIRECTOR_TIMEOUT_S", "")
    try:
        value = float(raw) if raw else DEFAULT_DIRECTOR_TIMEOUT_S
    except ValueError:
        value = DEFAULT_DIRECTOR_TIMEOUT_S
    return min(900.0, max(15.0, value))


def configured_director_timeout_retries() -> int:
    """Return bounded retries for high-level calls.

    A timeout retry duplicates a potentially very expensive reasoning request.
    Keep direct ``_post_json`` callers backward compatible, but make Director
    and visual-audit calls fail after one timed-out request by default.
    """
    raw = os.environ.get("DIRECTOR_TIMEOUT_RETRIES", "0")
    try:
        value = int(raw)
    except ValueError:
        value = 0
    return min(2, max(0, value))

# These rules are part of the director contract.  Map selection, route
# geometry, and ordinary traffic are upstream responsibilities; the model can
# only design a bounded emergency on top of that fixed baseline.
DIRECTOR_PRE_RULES: dict[str, Any] = {
    "scope": {
        "immutable_inputs": [
            "map and route selection",
            "road topology, lane count, direction, grade, and lane transitions (selected upstream and supplied in scene_context)",
            "clip duration and camera setup",
        ],
        "director_controls": [
            "emergency primitive and timing",
            "which bounded emergency actor role participates",
            "emergency actor parameters and smooth trajectory",
            "which existing background actors are affected and how they react",
        ],
        "actor_materialization": (
            "ordinary background actors are fixed; a lead_vehicle or cut-in "
            "event actor is materialized by the local executor for the whole "
            "clip when its emergency is selected, and is visible from frame zero"
        ),
        "threat_geometry": {
            "lead_vehicle_hard_brake": {
                "threat_gap_m": [3.0, 10.0],
                "description": "place the braking lead close enough that ego must react",
            },
            "left_cutin/right_cutin": {
                "initial_gap_m": [1.0, 12.0],
                "description": "start the merging actor close to ego while checking OBB and swept body clearance independently",
            },
            "special_event_ahead_constraint": {
                "description": "every junction merge, crossing pedestrian, pullout, cut-in, and hard-brake interaction must be placed on the route ahead of ego at activation and actor start; account for ego travel during any gap wait before committing the event",
                "minimum_ahead_m": {
                    "intersection_merge": 22.0,
                    "pedestrian_crossing": 14.0,
                    "parking_pullout": NEXT_EVENT_RECOVERY_REQUIREMENTS_M["parking_pullout"]["min_ego_front_gap_m"],
                },
            },
        },
        "junction_participants": {
            "roles": [],
            "status": "enabled",
            "rule": "ordinary junction merges are executed by the intersection_merge special module; preserve a clear side-road entry and continuous merge trajectory",
        },
    },
        "affected_background_actors": {
        "max_count_per_event": 3,
            "allowed_roles": [
                "same_lane_follower",
                "same_lane_lead",
                "adjacent_forward_vehicle",
                "oncoming_near",
                "blocking_existing_vehicle",
        ],
        "allowed_actions": ["brake", "yield", "accelerate"],
            "rule": "an emergency may cause nearby background vehicles to react; identify role, action, speed delta and duration; the local executor resolves role to a concrete stable actor ID",
            "lane_change_conflict_rule": "for any cut-in, inspect every existing vehicle in the swept source and target lanes. If a vehicle occupies the merge corridor, explicitly include it as an affected actor; if no safe reaction can open a slot, reject or delete the proposed event rather than allowing a new actor to pass through it",
            "acute_event_default": "for hard brake, sudden cut-in, or sudden insertion, include at least one affected actor whenever a matching background role exists",
        },
        "safety": {
        "event_count": "one or two per clip up to 40 seconds; space events so each has setup and recovery time",
        "pre_visibility_s": "controlled cut-in actors are visible from frame zero when the event is in the clip; otherwise at least 4 seconds",
        "cutin_duration_s": ">= 5 seconds",
        "stable_actor_population": "no frame-zero spawn or end-of-clip disappearance",
            "lane_topology": "never use an opposing lane as an adjacent same-direction lane",
            "insertion_slot": (
                "before a side actor inserts, keep a clear forward corridor in its source lane; "
                "do not route the actor through a vehicle immediately ahead. If the corridor is "
                "blocked, retime the maneuver, choose another existing actor, or yield until a slot opens"
            ),
            "opposing_flow": (
                "same-direction cut-in and side-road intersection insertion do not control, brake, "
                "or otherwise alter opposing traffic; oncoming vehicles remain independent observers"
            ),
            "motion": "bounded acceleration and continuous lateral motion; no teleporting",
            "body_heading": "controlled vehicle nose must follow the forward road tangent; no 180-degree reversal, counter-steer, or sideways-facing body; local executor clamps body yaw to <= 12 degrees from tangent",
            "gaps": "preserve collision-free longitudinal and lateral gaps",
            "threat_visibility": "acute events must be perceptible; avoid defaulting every event to a distant 50-60 m gap",
            "event_threat_gap_m": {
                "definition": "minimum positive route-forward distance from the event actor to ego during that event; report separately from body clearance",
                "lead_vehicle_hard_brake": [3.0, 10.0],
                "left_cutin/right_cutin": [1.0, 12.0],
                "intersection_merge": [5.0, 12.0],
                "intersection_crossing": [5.0, 12.0],
                "parking_pullout": [3.0, 12.0],
                "rule": "lower bound preserves a non-collision margin; upper bound keeps the threat perceptible",
            },
            "parking_pullout_ego_stop_max_s": 3.0,
            "source_lane_blocker_and_opposing_flow": (
                "these are planning rules and diagnostics, not event acceptance gates: keep a clear forward source-lane corridor before insertion and do not modify opposing flow"
            ),
            "threat_without_collision": "create a close, obvious threat that leaves ego a physically solvable escape or braking margin; do not cause a collision",
            "physical_solvability": "the ego must have time and distance to react; preserve a nonzero minimum gap after the response",
            "geometry_audit": "reject any vehicle-box overlap or any lane-change trajectory that reverses direction after starting",
            "swept_geometry_audit": "also reject interpolated between-frame vehicle-box overlap (tunnelling), especially event actor versus existing background actor",
            "authority": "local compiler, simulator, and collision audit are authoritative",
        },
    "allowed_primitives": sorted(ALLOWED_PRIMITIVES),
    "orchestration": {
        "schema_version": "director.orchestration.v1",
        "max_high_level_steps": 8,
        "relationship": "preserve before/after order and reuse one symbolic actor for consecutive actions by the same vehicle",
        "phase_isolation": "each emergency primitive has an independent module and parameter block; shared actor identity is only a stable binding",
        "execution_boundary": "at most two independent emergency primitives are compiled as ordered phases on a shared stable actor; each controller has an isolated parameter block and the local executor composes their outputs",
    },
    "forbidden": [
        "inventing map IDs, route geometry, lane IDs, or simulator code",
            "adding ordinary background vehicles or changing their density",
        "roadside vehicle appearing instantaneously in the traffic stream",
        "claiming that the synthetic event is a real accident",
    ],
    "review_visualization": {
        "primary_camera": "topdown",
        "director_or_affected_actor_color": "red",
        "ordinary_background_color": "normal palette",
    },
}


def _responses_reasoning_effort(reasoning_effort: str) -> str:
    """Normalize the cross-model ``minimal`` setting for Responses.

    Some gateways/models expose ``minimal`` in their UI but reject it on the
    wire (for example gpt-5.6-sol accepts ``low`` and above).  ``low`` is the
    closest supported OpenAI effort and keeps the request actionable.
    """
    return "low" if reasoning_effort == "minimal" else reasoning_effort


class DirectorAPIError(RuntimeError):
    """An API transport or authorization failure with actionable context."""

    def __init__(self, status: int, url: str, detail: str):
        self.status = int(status)
        self.url = url
        self.detail = detail
        hint = ""
        if self.status == 401:
            hint = "Check that the configured API key is valid for this endpoint."
        elif any(word in detail.lower() for word in ('insufficient_user_quota','balance is insufficient','insufficient_quota')):
            hint = 'API account quota or balance is insufficient; check billing or update the role API configuration.'
        elif self.status == 403:
            hint = (
                "The API key does not have permission for this endpoint or model; "
                "verify the provider base URL, path, and model access."
            )
        elif _is_json_format_input_error(self):
            hint = "JSON output mode requires the user input text to mention 'json'."
        elif _is_context_shape_error(self):
            hint = (
                "The Responses endpoint rejected the input payload shape; "
                "if the provider does not support the standard Responses API, set *_API_FORMAT=chat."
            )
        super().__init__(f"director HTTP {self.status} at {self.url}: {self.detail}. {hint}".strip())


def _is_context_shape_error(error: DirectorAPIError) -> bool:
    if error.status != 400:
        return False
    text = error.detail.lower()
    if any(token in text for token in ("context", "上下文", "请求的上下文")):
        return True
    # Avoid retrying arbitrary validation failures that merely mention the
    # word ``input`` (for example, an oversized prompt or invalid token).
    return any(token in text for token in (
        "input_text", "input shape", "input format", "input must",
        "input should", "missing input", "provide input", "input is required",
    ))


def _is_json_format_input_error(error: DirectorAPIError) -> bool:
    """Whether a Responses gateway requires a JSON marker in ``input``.

    OpenAI's Responses API validates that the input contains the word
    ``json`` when ``text.format.type=json_object`` is requested.  A few
    gateways return this as a 400 even though the input shape itself is
    valid.  Retrying without the optional structured-output declaration is
    safe because the prompt still requires a JSON object and the local parser
    validates the returned document.
    """
    if error.status != 400:
        return False
    text = error.detail.lower()
    return "must contain the word" in text and "json" in text and "text.format" in text


@dataclass
class DirectorResult:
    plan: dict[str, Any]
    endpoint: str
    model: str
    fallback: bool = False
    error: str | None = None
    # The wire shape is useful for diagnostics, but keep ``endpoint`` as a
    # URL so downstream manifests can treat it as an endpoint consistently.
    input_shape: str | None = None


def _json_content(content: Any) -> dict[str, Any]:
    if isinstance(content, dict):
        return content
    if not isinstance(content, str):
        raise ValueError("director response content is not JSON text")
    text = content.strip()
    if text.startswith("```"):
        parts = text.split("\n", 1)
        text = parts[1] if len(parts) == 2 else text
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("director response must be a JSON object")
    return value


def completion_url(base_url: str, api_path: str | None = None,
                   api_format: str = "chat") -> str:
    """Normalize a base URL, a full completions URL, or a custom API path."""
    base = base_url.strip().rstrip("/")
    if base.endswith("/chat/completions") or base.endswith("/responses"):
        return base
    path = api_path or os.environ.get(
        "DIRECTOR_API_PATH", "/responses" if api_format == "responses" else "/chat/completions")
    if not path.startswith("/"):
        path = "/" + path
    return base + path


from closed_loop.runtime.api_scheduling import scheduled_request


@scheduled_request
def _post_json(url: str, payload: dict[str, Any], api_key: str | None,
               timeout_s: float = DEFAULT_DIRECTOR_TIMEOUT_S,
               timeout_retries: int | None = None,
               idempotency_key: str | None = None,
               connection_retries: int = DIRECTOR_CONNECTION_RETRIES) -> dict[str, Any]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    # Reconnects repeat this exact request, including its idempotency key.
    headers["Idempotency-Key"] = idempotency_key or uuid.uuid4().hex
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
        # Some OpenAI-compatible gateways document ``x-api-key`` instead of
        # (or in addition to) the usual Bearer header. Sending both keeps the
        # client compatible without ever persisting the secret.
        headers["x-api-key"] = api_key
    request = urllib.request.Request(
        url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers, method="POST")

    def _decode_response(response: Any) -> dict[str, Any]:
        raw = response.read()
        text = raw.decode("utf-8", "replace").strip()
        content_type = str(response.headers.get("Content-Type", ""))
        if not text:
            raise DirectorAPIError(502, url, "upstream returned an empty body; check endpoint and streaming mode")
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            preview = " ".join(text.split())[:800]
            raise DirectorAPIError(
                502, url,
                f"upstream returned non-JSON (content-type: {content_type or 'unknown'}; body preview: {preview!r})",
            ) from None
        if not isinstance(value, dict):
            raise DirectorAPIError(502, url, "upstream JSON response is not an object")
        return value
    retries = DIRECTOR_TIMEOUT_RETRIES if timeout_retries is None else max(0, int(timeout_retries))
    reconnects = max(0, int(connection_retries))
    # Share retry budgets with the response_format compatibility request too.
    timeout_failures = connection_failures = 0

    def _send(req: urllib.request.Request) -> dict[str, Any]:
        nonlocal timeout_failures, connection_failures
        redirects = 0
        while True:
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as response:
                    return _decode_response(response)
            except urllib.error.HTTPError as exc:
                # urllib does not follow 307/308 for POST. Preserve the full
                # multimodal request and idempotency key on same-origin moves.
                if exc.code in (307, 308) and exc.headers.get('Location'):
                    target = urljoin(req.full_url, exc.headers['Location'])
                    old, new = urlsplit(req.full_url), urlsplit(target)
                    same_origin = (old.scheme, old.hostname, old.port) == (new.scheme, new.hostname, new.port)
                    if same_origin and redirects < 3:
                        exc.close()
                        redirects += 1
                        req = urllib.request.Request(target, data=req.data,
                            headers=dict(req.header_items()), method=req.get_method())
                        continue
                if exc.code not in (502, 503, 504) or connection_failures >= reconnects:
                    raise
                exc.close()
                connection_failures += 1
                time.sleep(1.5 * connection_failures)
            except (TimeoutError, socket.timeout, urllib.error.URLError,
                    ConnectionError, http.client.IncompleteRead) as exc:
                reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
                if isinstance(reason, (TimeoutError, socket.timeout)):
                    if timeout_failures >= retries:
                        raise TimeoutError(
                            f"Director request timed out after {retries + 1} attempts "
                            f"({timeout_s:g}s each); increase --director-timeout-s or DIRECTOR_TIMEOUT_S"
                        ) from exc
                    timeout_failures += 1
                    time.sleep(1.5 * timeout_failures)
                elif isinstance(reason, (http.client.RemoteDisconnected,
                        http.client.IncompleteRead, ConnectionResetError,
                        ConnectionAbortedError, BrokenPipeError, ssl.SSLEOFError)):
                    if connection_failures >= reconnects:
                        raise ConnectionError(
                            f"Director connection interrupted after {reconnects + 1} transport attempts"
                        ) from exc
                    connection_failures += 1
                    time.sleep(1.5 * connection_failures)
                else:
                    raise

    try:
        return _send(request)
    except urllib.error.HTTPError as exc:
        # A number of OpenAI-compatible gateways do not implement
        # response_format. Retry once without it for those gateways.
        if exc.code not in (400, 404, 422) or "response_format" not in payload:
            detail = exc.read(800).decode("utf-8", "replace")
            if exc.code in (307, 308) and exc.headers.get('Location'):
                destination = urlsplit(urljoin(url, exc.headers['Location']))
                detail = f"redirect target: {destination.scheme}://{destination.hostname}{destination.path}; {detail}"
            raise DirectorAPIError(exc.code, url, detail[:500]) from exc
        retry = dict(payload)
        retry.pop("response_format", None)
        headers = dict(headers)
        headers["Idempotency-Key"] += "-no-response-format"
        request = urllib.request.Request(
            url, data=json.dumps(retry, ensure_ascii=False).encode("utf-8"),
            headers=headers, method="POST")
        try:
            return _send(request)
        except urllib.error.HTTPError as retry_exc:
            detail = retry_exc.read(800).decode("utf-8", "replace")
            raise DirectorAPIError(retry_exc.code, url, detail[:500]) from retry_exc


def _extract_chat_content(response: Mapping[str, Any], api_format: str = "chat") -> Any:
    if api_format == "responses":
        if isinstance(response.get("output_text"), str):
            return response["output_text"]
        output = response.get("output")
        if isinstance(output, list):
            chunks: list[str] = []
            for item in output:
                for content in item.get("content", []) if isinstance(item, dict) else []:
                    if isinstance(content, dict) and isinstance(content.get("text"), str):
                        chunks.append(content["text"])
            if chunks:
                return "".join(chunks)
        raise ValueError("director Responses response has no output_text")
    try:
        choices = response["choices"]
        message = choices[0]["message"]
        return message.get("content")
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("director response has no choices[0].message.content") from exc


def _responses_payload(messages: list[dict[str, str]], model: str,
                       reasoning_effort: str,
                       input_shape: str = "string") -> dict[str, Any]:
    """Build the portable Responses shape accepted by OpenAI and gateways.

    Some gateways reject Chat Completions-style ``[{role, content: string}]``
    objects under Responses ``input`` and report that context is missing.
    Responses has a simpler, widely supported form: system text in
    ``instructions`` and the user turn as a plain ``input`` string.
    """
    def _text_content(message: Mapping[str, Any]) -> str:
        content = message.get("content", "")
        if isinstance(content, list):
            return "\n".join(str(x.get("text", "")) for x in content if isinstance(x, Mapping))
        return str(content)
    instructions = "\n\n".join(
        _text_content(message) for message in messages
        if message.get("role") == "system")
    user_text = "\n\n".join(
        _text_content(message) for message in messages
        if message.get("role") != "system")
    # The Responses API requires the input itself (not only instructions) to
    # contain the literal word ``json`` when text.format=json_object is used.
    # Keep this marker lowercase because some gateways perform a
    # case-sensitive check.
    user_text = "Return a json object only.\n\n" + user_text
    if input_shape == "message_array":
        raw_user = next((message.get("content") for message in messages
                         if message.get("role") != "system"), user_text)
        content_items: list[dict[str, Any]] = []
        if isinstance(raw_user, list):
            for item in raw_user:
                if not isinstance(item, Mapping):
                    continue
                if item.get("type") == "text":
                    content_items.append({"type": "input_text", "text": str(item.get("text", ""))})
                elif item.get("type") == "image_url":
                    image_url = item.get("image_url", {})
                    if isinstance(image_url, Mapping) and image_url.get("url"):
                        content_items.append({"type": "input_image", "image_url": str(image_url["url"])})
        if not content_items:
            content_items = [{"type": "input_text", "text": user_text}]
        # Gateways may validate JSON mode against the *user input* and ignore
        # the system instructions. Preserve multimodal content while ensuring
        # the literal marker is present in the input message itself.
        first_text = next((c for c in content_items if c['type'] == 'input_text'), None)
        if first_text is not None:
            first_text['text'] = "Return a json object only.\n\n" + first_text['text']
        else:
            content_items.insert(0, {"type": "input_text", "text": "Return a json object only."})
        input_value: Any = [{"role": "user", "content": content_items}]
    else:
        input_value = user_text
    # Explicitly disable streaming. Some compatible gateways otherwise return
    # SSE even for a normal JSON request, which cannot be decoded as a plan.
    payload: dict[str, Any] = {"model": model, "input": input_value, "stream": False}
    # Some compatible gateways reject structured output declarations even
    # though they accept Responses input. The first request keeps it; the
    # compatibility retry below can remove it if needed.
    payload["text"] = {"format": {"type": "json_object"}}
    if instructions:
        payload["instructions"] = instructions
    # Send ``none`` explicitly too. If omitted, some gateways choose their
    # own model default (often a slower high reasoning budget), making the
    # local ``--director-reasoning-effort none`` setting appear ineffective.
    payload["reasoning"] = {"effort": _responses_reasoning_effort(reasoning_effort)}
    return payload


def _post_responses_compat(url: str, messages: list[dict[str, str]], model: str,
                           reasoning_effort: str, api_key: str | None,
                           timeout_s: float,
                           timeout_retries: int | None = None, *,
                           max_output_tokens: int | None = None) -> tuple[dict[str, Any], str]:
    """Call Responses and retry the alternate input shape on gateway 400s."""
    has_images = any(isinstance(m.get('content'), list) and
                     any(isinstance(c, Mapping) and c.get('type') == 'image_url'
                         for c in m['content']) for m in messages)
    if has_images:
        # A string input would silently discard the first frame. On narrow
        # gateway validation failures, remove only the optional JSON-mode
        # declaration; retain the complete text+image input and instructions.
        payload = _responses_payload(messages, model, reasoning_effort, 'message_array')
        if max_output_tokens is not None:
            payload['max_output_tokens'] = max_output_tokens
        try:
            return _post_json(url, payload, api_key, timeout_s, timeout_retries), 'message_array'
        except DirectorAPIError as error:
            if not (_is_json_format_input_error(error) or _is_context_shape_error(error)):
                raise
            payload.pop('text', None)
            return _post_json(url, payload, api_key, timeout_s, timeout_retries), 'message_array_no_text_format'
    # The gateway advertises the standard Responses endpoint, but its error
    # explicitly asks for a string ``input`` plus ``instructions``. Prefer
    # that portable shape for text-only requests. Image requests above must
    # retain the message array so their visual evidence is never dropped.
    first_shape = "string"
    first = _responses_payload(messages, model, reasoning_effort, first_shape)
    if max_output_tokens is not None:
        first['max_output_tokens'] = max_output_tokens
    try:
        return _post_json(url, first, api_key, timeout_s, timeout_retries), first_shape
    except DirectorAPIError as first_error:
        if _is_json_format_input_error(first_error):
            first.pop("text", None)
            return _post_json(url, first, api_key, timeout_s, timeout_retries), "string_no_text_format"
        if not _is_context_shape_error(first_error):
            raise
        second = _responses_payload(messages, model, reasoning_effort, "message_array")
        if max_output_tokens is not None:
            second['max_output_tokens'] = max_output_tokens
        try:
            return _post_json(url, second, api_key, timeout_s, timeout_retries), "message_array"
        except DirectorAPIError as second_error:
            # A few gateways support input_text but reject the text.format
            # declaration. Make one final narrow retry without that optional
            # field, while preserving the reasoning setting.
            if not (_is_context_shape_error(second_error) or _is_json_format_input_error(second_error)):
                raise
            second.pop("text", None)
            try:
                return _post_json(url, second, api_key, timeout_s, timeout_retries), "message_array_no_text_format"
            except DirectorAPIError as third_error:
                # Preserve the provider's useful response while making it
                # explicit that all supported input variants were tried.
                if _is_context_shape_error(third_error):
                    raise DirectorAPIError(
                        third_error.status,
                        third_error.url,
                        f"{third_error.detail} (tried input string+instructions, "
                        "input_text message array, and message array without text.format; "
                        "use DIRECTOR_API_FORMAT=chat if this gateway is not a standard Responses API)",
                    ) from third_error
                raise


def _build_intent_only_prompt(instruction: str, context: Mapping[str, Any]) -> list[dict[str, str]]:
    from closed_loop.agents.intent_interface import intent_interface
    system = (
        "You are the semantic Director for traffic interactions. Return JSON only: "
        "{schema_version:director.event_plan.v1,intent:scenario.intent.v1 object,audit:{interpretation:text,constraint_selection:list}}. "
        "Choose only logically necessary symbolic participating roles, supported action primitives, order/overlap relations and observable success conditions "
        "from the shared catalog according to the natural language. Preserve requested origins and all actions. "
        "You must not choose physical actor IDs, positions, speeds, durations, timestamps, numeric thresholds, parameter domains, "
        "ego/background reactions or motion parameters. All numeric decisions belong to the Solver. "
        "Use roles/stages/relations with exactly the fields in the catalog, including intent.schema_version=scenario.intent.v1. Success conditions must be catalog strings. "
        "Ego is always implicitly present and controlled by Solver; do not create an ego role or a normal ego-driving stage. ego_lane roles mean another vehicle such as a lead vehicle. "
        "For turns choose semantic target opposite_lane when language requests the opposite direction; geometry is supplied by the environment. "
        "Do not invent paths, use family recipes or return composition/orchestration. "
        "Explain the short mapping from user intent to selected semantic conditions under audit, without hidden reasoning."
    )
    user = {"instruction":instruction,"generic_intent_catalog":intent_interface()}
    # Semantic scene availability only: the model does not need numeric state.
    snapshot=context.get('baseline_scene_snapshot',{})
    user['scene_availability']={
        'ego_lane':snapshot.get('ego_lane_id'),
        'actors':[{'source':('junction_entry' if r.get('junction_entry') else 'parking_edge' if r.get('parked') else
                           'ego_lane' if abs(float(r['lateral_offset_m'])-float(snapshot['ego_lane_offset_m']))<.1 else 'adjacent_lane'),
                   'side':'left' if float(r['lateral_offset_m'])>float(snapshot['ego_lane_offset_m']) else 'right',
                   'initial_state':'parked' if r.get('parked') else 'moving' if float(r.get('speed_mps_start',r.get('speed_mps',0)))>.1 else 'parked',
                   'direction':r.get('direction')} for r in snapshot.get('actor_table',[])],
        'junction_connections':[{'maneuver':c.get('maneuver'),'source':c.get('source_lane'),'target':c.get('target_lane'),
                                 'geometry_status':c.get('geometry_status')} for c in context.get('lane_graph',{}).get('connections',[])],
        'lane_transition':snapshot.get('road_profile',{}).get('lane_transition')}
    if context.get('previous_failure'):
        # Numeric failures are Solver's responsibility; model only repairs semantics.
        failure=context['previous_failure']
        user['previous_semantic_failure']=str(failure.get('semantic_error',failure.get('error','Intent validation failed')))
    if context.get('visual_audit_revision_feedback'):
        user['visual_audit_revision_feedback']=context['visual_audit_revision_feedback']
        system += (
            ' Address visual reviewer feedback by repairing the symbolic roles, actions, '
            'relations or success conditions where needed. Numeric trajectory repairs '
            'remain Solver responsibilities; do not add numeric parameters to intent.'
        )
    return [{"role":"system","content":system},{"role":"user","content":json.dumps(user,ensure_ascii=False)}]


def _build_composition_only_prompt(instruction: str, context: Mapping[str, Any]) -> list[dict[str, str]]:
    """Ask Director to select typed constraints directly from the shared catalog."""
    from closed_loop.agents.composition_interface import composition_interface
    system = (
        "You are a traffic scenario composer. Return JSON only with schema_version="
        "director.event_plan.v1 and composition using scenic.composition.v1. "
        "Read the natural-language request and choose only necessary executable "
        "constraints from the provided generic catalog. Construct their arguments "
        "from intent and measured baseline geometry. There is no scenario recipe "
        "or calibrated reference plan. Decide actor IDs, schedules, speeds, "
        "durations, finite parameter domains and any bounded background/ego "
        "responses yourself. Preserve every requested action, physical origin, "
        "completion/pressure intention and order. Use the provided connection "
        "geometry for turns and measured stationary state for parked actors. "
        "Shared physical/collision guards always apply. The generic solver "
        "searches your numeric domains; final Executor audit is authoritative. "
        "Explain the short intent-to-constraint mapping under audit.constraint_selection; "
        "do not include hidden reasoning. Do not return family contracts, "
        "orchestration, simulator code or precomputed trajectories."
    )
    user = {
        "instruction": instruction,
        "baseline_scene_snapshot": context.get("baseline_scene_snapshot", {}),
        "clip_duration_s": context.get("clip_duration_s"),
        "generic_interface": composition_interface(),
        "response_shape": {"schema_version": "director.event_plan.v1",
                           "composition": "typed scenic.composition.v1 object",
                           "audit": {"interpretation": "short factual text",
                                     "constraint_selection": "list of {constraint_id,source_intent,why_needed}"}}
    }
    for key in ("lane_graph", "scene_geometry", "interaction_requirements", "previous_failure"):
        if key in context:
            user[key] = context[key]
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]


def build_director_prompt(instruction: str, context: Mapping[str, Any],
                          event_count: int) -> list[dict[str, str]]:
    # Composition-only experiments deliberately bypass the legacy scenario
    # recipe prompt.  The caller supplies only measured baseline data and
    # generic composition/constraint interface documentation.  Keeping this
    # branch here makes the exact wire prompt auditable while preserving the
    # established prompt for legacy orchestration requests.
    if context.get("planning_interface") == "intent_only":
        return _build_intent_only_prompt(instruction, context)
    if context.get("planning_interface") == "composition_only":
        return _build_composition_only_prompt(instruction, context)
    lane_drop_context = context.get('road_profile', {}).get('transition_lane_traffic') == 'solver_managed'
    contract = {
        "schema_version": DIRECTOR_SCHEMA,
        "composition_optional": {
            "schema_version":"scenic.composition.v1",
            "horizon_s":"number <= clip duration",
            "variables":{"duration_choice":[4.0,5.0]},
            "stages":[{"stage_id":"E1","actor_id":"an actual baseline actor ID",
                "trigger":{"type":"time","not_before_s":2.0},
                "motion":{"primitive":"change_to_path|partial_change_to_path|decelerate|yield|follow_path|turn_to_path",
                          "parameters":{"duration_s":{"variable":"duration_choice"}}},
                "completion_condition":{"type":"phase_complete"}}],
            "require":"supported typed generic constraints; English is never executable",
        },
        "scenario_contract": {
            "schema_version": "scenario.contract.v1",
            "conflict_family": "single core conflict family, e.g. dual_side_cutin",
            "horizon_s": "number, normally <= 20",
            "actors": {"symbolic_actor": {"role": "semantic role", "source_side": "left|right|other"}},
            "must_happen": ["semantic conditions that must be true"],
            "must_not_happen": ["collision, overlap, backward motion, or other forbidden outcomes"],
            "flexible": ["exact time, station, speed, duration, and actor choice left to Solver"],
            "threat_gap_m": [1.0, 15.0] if lane_drop_context else [1.0, 12.0],
            "objectives": [{"name": "maximize_core_conflict", "direction": "maximize"}],
        },
        "road_topology": {
            "lane_count": "integer total lanes, 2 through 6, selected during topology preflight",
            "direction_mode": "bidirectional or oneway",
            "lane_transition": context.get('road_profile', {}).get('lane_transition', 'none'),
            "reason": "short factual reason",
        },
        "orchestration": {
            "schema_version": "director.orchestration.v1",
            "events": [{
                "id": "E1", "agent": "stable symbolic actor such as vehicle_A or ego",
                "action": "normal_drive | continue_drive | cut_in | hard_brake | recover_speed | merge | intersection_merge | yield | accelerate | lane_change | parking_pullout | pedestrian_crossing",
                "source": "left_adjacent_lane | right_adjacent_lane | right_side_road | optional",
                "phase": "setup | maneuver | settle",
                "motivation": "observable high-level actor intent",
                "parameters": "module-specific values; insertion actions must include recovery_before_event={min_ego_front_gap_m,min_recovery_duration_s,requires_ego_recovery}; vehicle actions may set driver_style=cautious|normal|reckless; pedestrian_type may be decisive, slow, or hesitant",
                "entry_preconditions": "for insertion actions, ego stable motion plus nearest same-lane front gap above the typed threshold",
                "execution_status": "planned or compiled_for_local_executor",
            }],
            "relations": [["E1", "before", "E2"]],
            "actors": [{"actor_id": "vehicle_A", "motivation": "high-level goal", "control_scope": "high_level_intent"}],
        },
        "events": [{
            "event_id": "E1",
            "primitive": "lead_vehicle_hard_brake | left_cutin | right_cutin",
            "relative_time_s": "number within the clip; preferred over distance_m",
            "distance_m": "optional global route distance",
            "subtype": "optional string or null",
            "parameters": "primitive-specific numeric parameters; for cut-ins may include completion_mode=complete|pressure_only and pressure_level=mild|moderate|strong (mild means a small partial lateral pressure, strong means a larger partial lateral pressure without entering the ego lane)",
            "reason": "short design reason",
            "affected_actors": [{
                "role": "same_lane_follower | same_lane_lead | adjacent_forward_vehicle | oncoming_near | blocking_existing_vehicle",
                "action": "brake | yield | accelerate",
                "speed_delta_mps": "number between -4 and 4",
                "trigger_offset_s": "number between 0 and 2",
                "duration_s": "number between 1 and 8",
                "reason": "short observable rationale",
            }],
        }],
        "audit": {
            "summary": "short external design rationale; do not provide hidden chain-of-thought",
            "assumptions": ["list of assumptions"],
            "actor_plan": [{"role": "ego or locally materialized controlled event actor", "purpose": "short string"}],
            "timeline": [{"event_id": "E1", "phase": "setup|maneuver|settle", "relative_time_s": "number", "duration_s": "number"}],
            "constraints_checked": ["short rule names that were considered"],
            "safety_concerns": ["remaining caveats, or an empty list"],
            "collaboration_decision": "accept | revise | abort",
            "collaboration_reason": "short factual reason based on executor_event_report",
        },
        "executor_event_report_fields": {
            "event_id": "stable event identifier",
            "task_completed": "boolean",
            "overlap_free": "boolean",
            "collision_free": "boolean",
            "parking_or_stop": "ego stop duration; parking_pullout must be <= 3 seconds",
            "deceleration_and_recovery": "whether required actor/ego speed response occurred and recovered",
            "nearest_distance": "minimum positive route-forward event-actor-to-ego gap, with event-specific bounds",
            "advisories": "source-lane blocker and opposing-flow observations; informative only, not acceptance gates",
            "recovery_readiness": "typed precondition before the next insertion: nearest ego-front gap, recovery duration, and ready boolean",
        },
    }
    system = (
        "You are an autonomous-driving scenario director. Design synthetic "
        "events for a local deterministic executor. Return JSON only. First "
        "decompose the instruction into an ordered orchestration graph with "
        "every action, relation, and involved actor's high-level motivation. "
        "Keep the same symbolic actor ID across ordered phases, such as one "
        "vehicle cutting in and later hard braking, but give each phase its own "
        "module and independent parameter block. Keep the controllers isolated, "
        "then let the local executor compose their outputs in timeline order on "
        "the same actor track. Return at most two independent emergency "
        "primitives under events; this limit does not cap orchestration actions. "
        "Keep ordinary junction traffic merges as explicit intersection_merge actions, and preserve them in the executable special-event timeline. parking_pullout "
        "and pedestrian_crossing are supported local modules and must remain executable orchestration actions. "
        "For a curbside parked vehicle entering the ego lane, choose parking_pullout, not merge or cut_in. "
        "For a pedestrian crossing, choose pedestrian_crossing and set pedestrian_type to hesitant when the prompt describes hesitation. "
        "The road topology was selected in a separate preflight call and is immutable for this plan. "
        "A cut_in, lane-change insertion, or parking_pullout is executable only on a bidirectional road "
        "with at least four total lanes and two forward lanes; preserve that constraint in the orchestration. "
        "Every special event must remain physically ahead of ego: compute ego route position at activation, actor start, and event completion, reserve the event station ahead of those positions, and move the event farther forward if a gap wait would let ego pass it. Never place a junction vehicle or pedestrian behind ego or let it appear after ego has already passed the conflict point. "
        "Preserve every requested supported action and its before/after order in the orchestration graph, "
        "even when no emergency primitive is requested. "
        "Use only the listed primitives. Never invent a map, concrete actor ID, "
        "lane, or simulator API. Do not claim a controlled lead or cut-in actor already belongs to "
        "ordinary background traffic: it is materialized by the local executor "
        "from the chosen emergency primitive and visible from clip start. "
        "Never claim a real accident or invent simulator API. An emergency "
        "may control up to three nearby background actors using only the "
        "allowed roles and actions; these reactions must be visible, bounded, "
        "and collision-free. Keep every event "
        "collision-free, "
        "including swept between-frame geometry. For a cut-in, treat every "
        "existing vehicle in the source/target lane corridor as a potential "
        "conflict: explicitly promote it to an affected actor with a bounded "
        "reaction, or remove/reject the cut-in when no physical slot exists. "
        "Before a side actor inserts, keep a clear short forward corridor in "
        "its source lane. A vehicle immediately ahead must not be ignored or "
        "passed through; retime the maneuver, choose another actor or yield. "
        "Same-direction cut-ins and side-road intersection insertions do not "
        "alter opposing traffic; never assign oncoming actors a reaction for them. "
        "These two conditions are planning rules and diagnostics rather than "
        "event acceptance gates; do not delete an otherwise valid event solely "
        "because the diagnostic reports them. The executor still reports them "
        "to you for script improvement. A parking pullout must not hold ego "
        "fully stopped for more than 3 seconds. For vehicle events, keep the "
        "minimum positive route-forward gap from the event vehicle to ego within "
        "the event-specific bounds in generation_rules.event_threat_gap_m. "
        "Never let a newly materialized actor pass through an existing car. "
        "Before every cut_in, lane_change, parking_pullout, intersection_merge, "
        "or intersection_crossing, create an explicit recovery/continuation "
        "phase after the previous hazard. The next event may activate only "
        "when ego has resumed stable forward motion and the nearest vehicle "
        "ahead in ego's same forward lane leaves a usable insertion slot. "
        "If a previous event actor is still ahead in that lane, use that "
        "actor as the front vehicle before considering ordinary background "
        "traffic: "
        "at least 18 m for cut-ins, 20 m for parking_pullout, 22 m for "
        "intersection_merge, and 18 m for intersection_crossing. These are "
        "pre-event clearance requirements; the later event threat gap still "
        "uses its module-specific bound. Put the requirement in "
        "parameters.recovery_before_event and include recover_speed or "
        "continue_drive in the orchestration when a prior hard brake or yield "
        "has not recovered. If the executor reports an insufficient front gap, "
        "move the event farther ahead or lengthen recovery; do not make the "
        "inserted actor start in the same occupied slot. "
        "visible before its trigger, and physically smooth. A cut-in must "
        "last at least 5 seconds. Every acute event must create an obvious "
        "threat to ego while preserving a nonzero physically solvable "
        "braking/escape margin: do not make the threat so large that a "
        "collision is unavoidable. The local validator is authoritative. "
        "If scene_context contains executor_event_report, inspect each failed "
        "event's completion, overlap/collision, stopping, deceleration and minimum distance. Return a complete revised "
        "plan when collaboration is needed and set audit.collaboration_decision "
        "to revise, accept only a clean event report, or abort when no feasible "
        "script exists. Never accept a hard geometry failure."
        " The executor's nearest_distance.along_route_forward_min_m is the "
        "minimum positive distance along the route from the event actor to ego, "
        "not Euclidean body clearance. Keep it within the event-specific lower "
        "and upper bounds supplied in generation_rules.event_threat_gap_m. "
        "Treat source-lane blocker and opposing-flow fields as advisories only; "
        "they guide your next script but do not by themselves make an event fail. "
        "When pedestrian_conflict_feedback reports an overlap, repair the pedestrian station itself: move the crossing "
        "route_s_m farther forward by at least recommended_station_shift_m (subject to route bounds), recompute the "
        "ego position at pedestrian entry and preserve the requested event order. Do not merely slow or stop ego, "
        "do not change unrelated passing events, and do not attribute a pedestrian overlap only to speed. The revised "
        "plan must contain the concrete station change and maintain a positive expected_forward_gap_after_revision_m."
        " For a short single-core conflict, also return scenario_contract with schema_version=scenario.contract.v1. "
        "The contract states actors, semantic must/must-not conditions and flexible values; it must not contain serial "
        "NEXT_EVENT_RECOVERY_REQUIREMENTS_M. Do not guess every continuous trajectory value in the contract. "
        "Recipes lower supported structured contract fields to actor/motion declarations and typed requirements. "
        "One shared constraint solver chooses time/station/speed before the Executor performs authoritative OBB and swept checks. "
        "Free-text must_happen descriptions are source intent, not executable predicates. To add a precise temporal relation, "
        "return scenario_contract.require as a list of {id,op,args,hard:true}. Supported examples are "
        "{id:shared_window,op:overlap,args:{first:E_left,second:E_right,min_s:1.5},hard:true}, "
        "{id:simultaneous,op:start_delta,args:{first:E_left,second:E_right,max_s:0.3},hard:true}, "
        "{id:sequential,op:before,args:{first:E_lane_drop_1,second:E_lane_drop_2,first_endpoint:end,min_delay_s:0},hard:true}, "
        "and {id:duration,op:duration,args:{event:E_side_pressure,bounds_s:[6,7]},hard:true}. "
        "Canonical references are E_left/E_right for dual cut-in, E_front_brake/E_side_pressure for brake+insertion, "
        "and E_lane_drop_1/E_lane_drop_2/... for ordered lane-drop participants. Only emit extra requirements requested "
        "by the user. Preserve completion/pressure/yield preferences in structured actor fields. "
        "Do not emit unsupported conflict-region, visibility, PET, always/until operators; these capabilities are not implemented. "
        "For dual_side_cutin, describe overlapping intent windows and pressure from both sides; translate slight/mild/gentle pressure and strong/aggressive spatial pressure into actor pressure_level=mild or strong with completion_mode=pressure_only; do not turn strong pressure into complete unless the instruction explicitly says merge fully. Either actor may abort "
        "after creating pressure if the final geometry requires it. "
        "For a lead brake plus lateral insertion/pressure, use conflict_family=front_side_pressure. "
        "Return front_pressure={brake_start_s,brake_duration_s,recovery_duration_s,speed_drop_mps,recovery_boost_mps,ego_reaction_s} "
        "and side_pressure={source_side:left|right,completion_mode:complete|pressure_only,pressure_level:mild|moderate|strong,entry_phase:recovery|after_recovery|low_pressure} inside scenario_contract. "
        "A requested merge into ego lane means complete, not pressure_only. Partial spatial pressure is pressure_only. "
        "Start actual insertion only after the front brake has ended and while a safe insertion slot opens, or after full speed recovery. "
        "Use entry_phase=after_recovery when the instruction says fully resumed normal speed first; use recovery when it says during recovery. "
        "low_pressure permits concurrent side pressure only if front speed_drop_mps <= 0.8; never label hard braking as low pressure. "
        "For a hard brake normally request a 2.5-3.5 m/s speed drop over about 1.6-2.0 seconds; mild front pressure can use 0.7 m/s. "
        "A zero-acceleration metadata value does not enact braking: Solver must emit actual speed windows and bounded ego response. "
        "For front_side_pressure the core recovery/slot constraints replace the serial-event 18/20/22 m recovery policy stated earlier. "
        "Do not put serial NEXT_EVENT_RECOVERY_REQUIREMENTS_M, min_ego_front_gap_m=18, or serial recovery_before_event "
        "in any part of this single-core contract or orchestration. Front-side pressure is one coupled interaction; "
        "its explicit front-side footprint slot constraint and compiled threat_gap_m govern acceptance. "
        "Keep scenario_contract.threat_gap_m=[1,12] unless explicitly asked otherwise. Recovery acceleration may open a slot ahead "
        "of ego and the inserted vehicle; Solver must check lead/side/ego body clearance throughout the maneuver. "
        "The solver may promote story-relevant same-direction background vehicles to solver_controlled_actor: "
        "choose existing stable actor IDs, explicitly declare initial-state changes and smooth speed windows, "
        "and preserve unrelated traffic and all opposing-flow motion. "
        "Trajectory Realizer must execute those numeric commands without randomizing, pausing steering, "
        "adding ego-relative floors, or repairing positions. Geometry Audit only reports facts; failures "
        "return as actor/time/station exclusions to a bounded Solver retry before Director replanning. "
        "Do not request serial recovery between the two simultaneous participants. "
        "A full cut-in must start in a real adjacent forward lane, and partial pressure must have observable "
        "lateral motion; a zero-width lane change does not satisfy the story. "
        "For a lane-drop/right-of-way competition, use conflict_family=lane_drop_competition. "
        "The scenario_contract must contain lane_drop={source_side:left|right,forward_lanes_start,forward_lanes_end,"
        "source_lane_id,transition_start_s_m,transition_end_s_m}; forward_lanes_end must be smaller. "
        "Optional merge_window_start_s/merge_window_end_s are clip-relative SECONDS; "
        "merge_window_start_s_m/merge_window_end_s_m are absolute route STATIONS in metres. Never mix units or put stations in seconds fields. "
        "All competing actors must come from the same persistent adjacent source lane that disappears; never mix left and right source lanes. "
        "Return participants as an ordered list, each with actor_id/order/behavior/source_lane_id where behavior is complete, pressure_only, or yield. "
        "Use the actual baseline lane ID and stable physical actor IDs; order is temporal maneuver order, not lexicographic actor order. "
        "complete means the vehicle successfully enters ego's persistent lane, pressure_only means visible lateral pressure without completing, "
        "and yield means it visibly concedes with a speed reduction and lets ego pass while staying in usable source-lane pavement. "
        "Pressure-only actors approach the boundary then return and concede; do not leave them driving beyond the closed lane. "
        "If the prompt says neighboring cars yield, make ALL requested participants yield; never add an unsolicited successful cut-in. "
        "Natural language such as two cars both quickly merge, one merges and one pressures, or the neighboring car yields must be preserved exactly in participant behaviors. "
        "For this dedicated lane-drop module, rapid full merges may take 3.8-4.4 seconds; the legacy five-second minimum "
        "and serial recovery protocol do not apply. Temporal start order is sufficient unless the user explicitly requires "
        "one maneuver to finish before the next starts; do not invent such a wait. Let Solver jointly choose approach acceleration "
        "and insertion slots. Use the lane-drop threat bounds supplied by scene_context, normally [1,15], instead of the legacy [1,12]. "
        "Ego remains in its persistent lane and continues normally; do not use opposing traffic or two source lanes. "
        "The generic compiler and lane-drop solver choose stations and exact timing, then the Executor performs OBB/swept checks."
    )
    system += (
        " For a new combination of supported events, you may return composition (the shape shown as composition_optional) "
        "instead of a conflict-family scenario_contract. This is a typed JSON Scenic frontend, never Python or Scenic source. "
        "Use stable physical actor_id values from baseline_scene_snapshot. A stage has stage_id, actor_id, motion, trigger and completion_condition. "
        "Triggers are time/clip_start with not_before_s, or after_completion with after_stage and optional delay_s. "
        "Keep simultaneous stages independent; do not serialize a prompt that asks for overlap. "
        "Use phase_complete to finish a full maneuver; occupies_lane requires reaching target_lateral_m with min_duration_s; "
        "pressure_reached requires min_lateral_intrusion_m. partial_change_to_path needs amplitude_m and hold_s and returns to its source lane. "
        "decelerate uses speed_drop_mps, brake_duration_s and recovery_duration_s within duration_s. "
        "All motion primitives may include smooth speed_windows for approach, braking and recovery. "
        "speed_time_reference=clip keeps those ramps at clip-relative times when a stage waits; "
        "speed_time_reference=stage shifts the ramps with that stage. "
        "background_controls may smoothly adjust existing same-direction corridor actors, with their stable actor_id, "
        "optional initial_speed_mps and explicit speed_windows. ego_control speed ramps use the measured ego initial state. "
        "Do not invent or flash-spawn vehicles. v1 permits one motion per physical actor. "
        "turn_to_path requires a supplied lane_graph LEFT_TURN connection, path_sequence and explicit geometry. "
        "If composition_capabilities says junction_geometry_available=false, report the missing topology rather than disguising a left turn as cut_in. "
        "Existing dual-side, front-side and lane-drop recipes remain preferred for their already-supported topology. "
        " The road profile in scene_context is already selected by the local "
        "pipeline and is immutable: obey its lane count, one-way/two-way flow, "
        "grade, and lane-add/drop taper. For each vehicle-controlled phase, "
        "treat transition_lane_traffic=empty_taper_lane as a reserved empty "
        "ramp/taper; only use executable_persistent_forward_lanes for cut-in "
        "availability. "
        "choose driver_style=cautious, normal, or reckless in that phase's own "
        "parameter block. Cautious means earlier, smoother, larger-gap motion; "
        "normal means ordinary bounded motion; reckless means later, tighter, "
        "more assertive motion, but never overlap, teleport, reverse, or violate "
        "the executor's safe gap. Keep a reckless cut-in close enough to be a "
        "clear threat, not a collision. A pedestrian has no vehicle driver style; "
        "vary the ego and traffic response according to the supplied ego style."
    )
    if isinstance(context, Mapping) and context.get("visual_audit_revision_feedback"):
        system += (
            " A prior visual audit rejected the last rendered candidate. Treat "
            "scene_context.visual_audit_revision_feedback as mandatory, concrete "
            "corrections for this revision. Preserve the original user request, "
            "fix each listed major issue, and schedule every phase so its full "
        "setup, maneuver, interaction, and recovery fit inside clip_duration_s. "
        "For multi-event instructions, schedule real elapsed-time spacing: preserve any requested normal-driving lead-in, leave a stable continuation/recovery interval between events, and reserve enough time for the full final event. Do not place a compound sequence into a 15-second timeline unless the user explicitly requests that short duration. Include relative_time_s for each event and timeline entry; timestamps are seconds from clip start and must be monotonically increasing. "
            "Do not repeat an action that the local executor marked unsupported."
        )
    user = {
        "high_level_instruction": instruction,
        "event_count": int(event_count),
        "event_count_scope": "maximum emergency primitives only; keep every requested special-module action in orchestration",
        "supported_special_modules": {
            "intersection_merge": "vehicle enters the ego road from a side road and then joins the ego-direction lane",
            "intersection_crossing": "vehicle traverses across the main road from a side junction and exits; it does not join the ego lane",
            "parking_pullout": "curbside parked vehicle pulls out into the ego lane",
            "pedestrian_crossing": "pedestrian crosses the ego roadway; use pedestrian_type=hesitant for hesitation",
        },
        "available_primitives": sorted(ALLOWED_PRIMITIVES),
        "available_driver_styles": list(DRIVER_STYLES),
        "generation_rules": DIRECTOR_PRE_RULES,
        "parameter_guidance": {
            "lead_vehicle_hard_brake": {
                "threat_gap_m": list(EVENT_THREAT_GAP_BOUNDS_M["lead_vehicle_hard_brake"]),
                "lead_decel_mps2": [-7.0, -3.0],
                "lead_brake_duration_s": [0.5, 3.0],
                "ego_reaction_s": [0.3, 0.8],
                "ego_brake_duration_s": [0.8, 2.5],
                "driver_style": list(DRIVER_STYLES),
            },
            "left_cutin/right_cutin": {
                "initial_gap_m": list(EVENT_THREAT_GAP_BOUNDS_M["left_cutin"]),
                "actor_speed_mps": [4.5, 11.0],
                "cutin_duration_s": [5.0, 8.0],
                "ego_reaction_s": [0.3, 0.8],
                "ego_brake_duration_s": [0.8, 2.5],
                "driver_style": list(DRIVER_STYLES),
            },
            "parking_pullout": {
                "maneuver_duration_s": [7.0, 9.0],
                "driver_style": list(DRIVER_STYLES),
                "description": "a curbside parked vehicle pulls out smoothly into the ego lane",
            },
            "pedestrian_crossing": {
                "pedestrian_type": ["decisive", "slow", "hesitant"],
                "description": "a roadside pedestrian crosses the ego roadway; hesitant includes a mid-crossing pause",
            },
            "solvability": {
                "minimum_post_response_gap_m": 8.0,
                "preferred_threat_gap_m": list(EVENT_THREAT_GAP_BOUNDS_M["left_cutin"]),
                "preferred_reaction_time_s": [0.4, 0.8],
            },
        },
        "scene_context": dict(context),
        "orchestration_example": {
            "instruction": "先正常行驶，左车 cut-in，之后 hard brake；恢复行驶后，右侧路口又有车辆汇入",
            "events": [
                {"id": "E1", "agent": "ego", "action": "normal_drive"},
                {"id": "E2", "agent": "vehicle_A", "action": "cut_in", "source": "left_adjacent_lane"},
                {"id": "E3", "agent": "vehicle_A", "action": "hard_brake"},
                {"id": "E4", "agent": "ego", "action": "recover_speed"},
                {"id": "E5", "agent": "vehicle_B", "action": "intersection_merge", "source": "right_side_road", "execution_status": "compiled_for_local_executor"},
            ],
            "relations": [["E1", "before", "E2"], ["E2", "before", "E3"], ["E3", "before", "E4"], ["E4", "before", "E5"]],
        },
        "lane_semantics": {
            "ego_lane_preference": "If the instruction says middle/center lane, return ego_lane_preference=middle; preserve it through compilation. In a bidirectional road, count only forward lanes from the ego direction.",
            "cut_in_side": "left_adjacent_lane and right_adjacent_lane are relative to ego heading and must resolve to the corresponding adjacent forward lane; never use opposing traffic.",
            "junction_semantics": "汇入/merge_into_main_road => intersection_merge; 穿过/cross_the_main_road => intersection_crossing. Keep both as distinct actions.",
        },
        "blocked_corridor_policy": "For cut-in, lane-change insertion, parking pullout, or intersection merge, inspect the selected actor's short forward source/target corridor. If a vehicle blocks that corridor, exclude that blocking background vehicle from the actor candidate set and choose a clear actor/slot; never route through it. If the next event has a minimum front-gap requirement, add a post-event accelerate/clearance phase to the preceding actor before activating the next event.",
        "review_observation": {
            "baseline_topdown_is_authoritative": True,
            "check_actor_table_and_snapshot": True,
            "reject_flash_spawn_or_disappearance": True,
            "review_geometry": ["vehicle box overlap", "ego overlap", "lane-change reversal", "stable actor count"],
        },
        "executor_copilot_protocol": {
            "executor_role": "compute trajectories and check every full event; return completion, overlap/collision, stopping, deceleration, recovery, nearest body distance and actual-versus-scheduled timestamps",
            "executor_ai_repair_role": "Executor AI is the primary numeric repair layer after a gate failure; apply one bounded repair to time, station, speed, gap or trajectory parameters, recheck it locally, and only then escalate an unresolved physical or semantic issue to Director",
            "executor_ai_allowed_patch": "positions/stations, scheduled activation/start times, speeds, deceleration, maneuver duration and recovery timing; explicit Executor timestamps are lower bounds and must not be silently replaced by old defaults; never action order, actor identity or road topology",
            "director_role": "choose/revise actor roles, timing, gaps and module parameters from the executor packet",
            "bounded_rounds": "only a failed event triggers Director feedback; all passing events go straight to rendering; one repair pass by default followed by rechecking",
            "packet_fields": ["failed_event_ids", "failed_event_checks", "global_failures", "executor_receipt"],
            "recovery_contract": {
                "cut_in_min_ego_front_gap_m": NEXT_EVENT_RECOVERY_REQUIREMENTS_M["left_cutin"]["min_ego_front_gap_m"],
                "parking_pullout_min_ego_front_gap_m": NEXT_EVENT_RECOVERY_REQUIREMENTS_M["parking_pullout"]["min_ego_front_gap_m"],
                "intersection_merge_min_ego_front_gap_m": NEXT_EVENT_RECOVERY_REQUIREMENTS_M["intersection_merge"]["min_ego_front_gap_m"],
                "intersection_crossing_min_ego_front_gap_m": NEXT_EVENT_RECOVERY_REQUIREMENTS_M["intersection_crossing"]["min_ego_front_gap_m"],
                "rule": "recover stable motion before inserting the next actor; measure nearest same-lane forward vehicle ahead of ego",
            },
            "decision_contract": "collaboration_decision=accept|revise|abort; if revise return a complete replacement plan",
            "source_lane_rule": "a side actor must have a short clear forward corridor before insertion; never pass through a vehicle immediately ahead",
            "opposing_flow_rule": "junction insertion and same-direction cut-in do not modify opposing traffic",
        },
        "director_observation_protocol": {
            "baseline_topdown_is_authoritative": True,
            "use_actor_table_before_planning": True,
            "do_not_flash_spawn": "Every controlled actor must be selected from the baseline actor table or be materialized continuously from frame zero by the local executor.",
            "topdown_colors": "ego green; ordinary forward traffic orange; oncoming traffic purple; existing junction actors are listed in the table; red is reserved for the proposed/affected actor after compilation.",
            "planning_steps": ["inspect the baseline snapshot", "choose existing actor roles", "set up visible approach", "perform one smooth maneuver", "settle without disappearance or reversal"],
        },
        "response_contract": contract,
    }
    user_text = json.dumps(user, ensure_ascii=False)
    user_content: Any = user_text
    # Chat multimodal gateways can inspect the actual baseline top-down image.
    # Responses gateways continue to receive the complete actor table and the
    # snapshot path in text, because their input compatibility varies widely.
    snapshot = context.get("baseline_scene_snapshot", {}) if isinstance(context, Mapping) else {}
    image_paths = snapshot.get("image_paths", {}) if isinstance(snapshot, Mapping) else {}
    if not image_paths and isinstance(snapshot, Mapping) and snapshot.get("topdown_snapshot_path"):
        image_paths = {"topdown_mid": snapshot["topdown_snapshot_path"]}
    if image_paths and os.environ.get("DIRECTOR_INCLUDE_BASELINE_IMAGE", "1").lower() not in {"0", "false", "no"}:
        try:
            image_items = []
            for label, image_path in image_paths.items():
                with open(str(image_path), "rb") as fh:
                    encoded = base64.b64encode(fh.read()).decode("ascii")
                image_items.append({"type": "text", "text": f"BASELINE_IMAGE {label}"})
                image_items.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}})
            user_content = [{"type": "text", "text": user_text}, *image_items]
        except (OSError, ValueError):
            pass
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]


def request_director_plan(instruction: str, context: Mapping[str, Any],
                          event_count: int, *, base_url: str, model: str,
                          api_key: str | None = None,
                          api_path: str | None = None,
                          api_format: str = "chat",
                          reasoning_effort: str = "none",
                          temperature: float = 0.2,
                          timeout_s: float | None = None) -> DirectorResult:
    timeout_s = configured_director_timeout() if timeout_s is None else float(timeout_s)
    api_format = api_format.strip().lower()
    if api_format not in API_FORMATS:
        raise ValueError(f"unsupported director API format: {api_format}")
    reasoning_effort = reasoning_effort.strip().lower()
    if reasoning_effort not in REASONING_EFFORTS:
        raise ValueError(f"unsupported reasoning effort: {reasoning_effort}")
    url = completion_url(base_url, api_path, api_format)
    messages = build_director_prompt(instruction, context, event_count)
    timeout_retries = configured_director_timeout_retries()
    if api_format == "responses":
        response, input_shape = _post_responses_compat(
            url, messages, model, reasoning_effort, api_key, timeout_s,
            timeout_retries)
        plan = _json_content(_extract_chat_content(response, api_format))
        plan.setdefault("schema_version", DIRECTOR_SCHEMA)
        if ("events" not in plan and
                isinstance(plan.get("intent") or plan.get("composition") or plan.get("scenario_composition"), Mapping)):
            plan["events"] = []
        if not isinstance(plan.get("events"), list):
            raise ValueError("director plan.events must be a list")
        return DirectorResult(plan=plan, endpoint=url, model=model, input_shape=input_shape)
    else:
        payload = {
            "model": model,
            "response_format": {"type": "json_object"},
            "messages": messages,
            "stream": False,
        }
        if reasoning_effort == "none":
            payload["temperature"] = float(temperature)
        else:
            payload["reasoning_effort"] = reasoning_effort
    response = _post_json(url, payload, api_key, timeout_s, timeout_retries)
    plan = _json_content(_extract_chat_content(response, api_format))
    plan.setdefault("schema_version", DIRECTOR_SCHEMA)
    if ("events" not in plan and
            isinstance(plan.get("intent") or plan.get("composition") or plan.get("scenario_composition"), Mapping)):
        plan["events"] = []
    if not isinstance(plan.get("events"), list):
        raise ValueError("director plan.events must be a list")
    return DirectorResult(plan=plan, endpoint=url, model=model)


def request_executor_repair(plan: Mapping[str, Any], report: Mapping[str, Any], context: Mapping[str, Any], *,
                            base_url: str, model: str, api_key: str | None = None,
                            api_path: str | None = None, api_format: str = "chat",
                            reasoning_effort: str = "none", timeout_s: float | None = None) -> dict[str, Any]:
    """Ask a bounded Executor AI to repair trajectory parameters before Director replanning."""
    timeout_s = configured_director_timeout() if timeout_s is None else float(timeout_s)
    api_format = api_format.strip().lower()
    executor_path = api_path or ("/responses" if api_format == "responses" else "/chat/completions")
    url = completion_url(base_url, executor_path, api_format)
    system = _executor_repair_system_prompt()
    user = {
        "schema_version": "executor.repair.request.v1",
        "director_plan": dict(plan),
        "executor_receipt": report.get("executor_receipt", {}),
        "failed_event_checks": [e for e in report.get("event_checks", []) if not e.get("passed")],
        "hard_failures": report.get("hard_failures", []),
        "scene_context": dict(context),
        "response_schema": {
            "schema_version": "executor.repair.v1",
            "decision": "repair | defer",
            "reason": "short factual reason",
            "diagnosis": [{
                "event_id": "E5",
                "failure": "failure reason from executor receipt",
                "cause": "short factual cause",
                "strategy": "bounded numeric repair strategy"
            }],
            "patches": [{"event_id": "E5", "parameters": {"route_s_m": 900.0, "maneuver_duration_s": 8.0}}],
            "verification_targets": [
                "vehicle_box_overlap_count == 0",
                "swept_vehicle_overlap_count == 0",
                "task_completed == true",
                "ego stop duration <= 3s"
            ],
        },
    }
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]
    retries = configured_director_timeout_retries()
    if api_format == "responses":
        response, _shape = _post_responses_compat(
            url, messages, model, reasoning_effort, api_key, timeout_s, retries)
        result = _json_content(_extract_chat_content(response, "responses"))
    elif api_format == "chat":
        payload = {"model": model, "response_format": {"type": "json_object"},
                   "messages": messages, "stream": False}
        if reasoning_effort == "none":
            payload["temperature"] = 0.0
        else:
            payload["reasoning_effort"] = reasoning_effort
        response = _post_json(url, payload, api_key, timeout_s, retries)
        result = _json_content(_extract_chat_content(response, "chat"))
    else:
        raise ValueError(f"unsupported executor repair API format: {api_format}")
    if not isinstance(result.get("patches"), list):
        result["patches"] = []
    if not isinstance(result.get("diagnosis"), list):
        result["diagnosis"] = []
    if not isinstance(result.get("verification_targets"), list):
        result["verification_targets"] = []
    result.setdefault("schema_version", "executor.repair.v1")
    result.setdefault("decision", "defer")
    result["endpoint"] = url
    result["model"] = model
    return result


def request_director_road_selection(instruction: str, context: Mapping[str, Any], *,
                                   base_url: str, model: str,
                                   api_key: str | None = None,
                                   api_path: str | None = None,
                                   api_format: str = "chat",
                                   reasoning_effort: str = "none",
                                   timeout_s: float | None = None) -> dict[str, Any]:
    """Ask the Director to select the synthetic road topology before scene setup."""
    timeout_s = configured_director_timeout() if timeout_s is None else float(timeout_s)
    api_format = api_format.strip().lower()
    if api_format not in API_FORMATS:
        raise ValueError(f"unsupported director API format: {api_format}")
    reasoning_effort = reasoning_effort.strip().lower()
    if reasoning_effort not in REASONING_EFFORTS:
        raise ValueError(f"unsupported reasoning effort: {reasoning_effort}")
    system = (
        "You are selecting a synthetic road profile for an autonomous-driving benchmark. "
        "Read the natural-language scenario and select topology before any actors or events are planned. "
        "Return only a JSON object. Lane count means total lanes across both directions. "
        "For any requested cut_in, lane-change insertion, or parking_pullout, this benchmark requires "
        "a bidirectional road with at least four total lanes and at least two forward lanes. "
        "This is a benchmark convention. Otherwise choose a plausible stable urban road, generally "
        "2-4 lanes, preferring bidirectional when appropriate. For lane narrowing / lane-drop / right-of-way competition, "
        "select conflict_family=lane_drop_competition, lane_transition=drop, lane_transition_side=left|right, "
        "and participant_count from the instruction. Use at least two forward lanes; for an ego middle lane and "
        "an adjacent disappearing lane, use three forward lanes (six total if bidirectional). "
        "All competitors come from one disappearing edge lane, and ego uses the adjacent persistent lane. "
        "Otherwise keep lane_transition=none. Respect explicit locked values when compatible with the event requirements."
    )
    user = {
        "instruction": instruction,
        "route_context": dict(context),
        "response_contract": {
            "road_selection": {
                "lane_count": "integer total lanes, 2 through 6",
                "direction_mode": "bidirectional or oneway",
                "lane_transition": "none or drop for lane_drop_competition",
                "conflict_family": "lane_drop_competition for narrowing, otherwise empty string",
                "lane_transition_side": "left or right when dropping a lane",
                "participant_count": "number of requested competing vehicles, 1 through 4",
                "anticipated_actions": ["ordered event module names detected in instruction"],
                "reason": "short factual reason, no hidden chain of thought",
            }
        },
    }
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]
    url = completion_url(base_url, api_path, api_format)
    if api_format == "responses":
        response, _ = _post_responses_compat(
            url, messages, model, reasoning_effort, api_key, timeout_s,
            configured_director_timeout_retries())
    else:
        payload = {
            "model": model,
            "response_format": {"type": "json_object"},
            "messages": messages,
            "stream": False,
        }
        if reasoning_effort == "none":
            payload["temperature"] = 0.1
        else:
            payload["reasoning_effort"] = reasoning_effort
        response = _post_json(
            url, payload, api_key, timeout_s, configured_director_timeout_retries())
    result = _json_content(_extract_chat_content(response, api_format))
    selection = result.get("road_selection", result)
    if not isinstance(selection, Mapping):
        raise ValueError("director road_selection must be an object")
    try:
        lane_count = int(selection["lane_count"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("director road_selection.lane_count must be an integer") from None
    direction = str(selection.get("direction_mode", "")).strip().lower()
    if lane_count < 2 or lane_count > 6:
        raise ValueError("director road_selection.lane_count must be between 2 and 6")
    if direction not in {"bidirectional", "oneway"}:
        raise ValueError("director road_selection.direction_mode must be bidirectional or oneway")
    family = str(selection.get("conflict_family", ""))
    transition = str(selection.get("lane_transition", "none"))
    drop = family == "lane_drop_competition" or transition == "drop"
    source_side = str(selection.get("lane_transition_side", "left"))
    if drop and source_side not in {"left", "right"}:
        raise ValueError("lane_drop road selection requires lane_transition_side left|right")
    if drop and (lane_count if direction == "oneway" else (lane_count+1)//2) < 2:
        raise ValueError("lane_drop competition requires at least two forward lanes")
    return {
        "lane_count": lane_count,
        "direction_mode": direction,
        "lane_transition": "drop" if drop else "none",
        "conflict_family": "lane_drop_competition" if drop else family,
        "lane_transition_side": source_side if drop else None,
        "participant_count": max(1, min(4, int(selection.get("participant_count", 2)))),
        "anticipated_actions": list(selection.get("anticipated_actions", [])),
        "reason": str(selection.get("reason", "")),
        "source": "ai_director_topology_preflight",
        "endpoint": url,
        "model": model,
    }


def build_review_prompt(instruction: str, context: Mapping[str, Any],
                        compiled_events: list[dict[str, Any]],
                        local_audit: Mapping[str, Any]) -> list[dict[str, str]]:
    system = (
        "You are the safety reviewer for a synthetic driving scenario. "
        "Return JSON only. Review the already locally compiled event plan. "
        "Do not invent facts or rewrite the map. Reject only for a concrete "
        "timing, lane, visibility, or physical plausibility issue. The local "
        "collision checker remains authoritative."
    )
    user = {
        "high_level_instruction": instruction,
        "scene_context": dict(context),
        "generation_rules": DIRECTOR_PRE_RULES,
        "compiled_events": compiled_events,
        "local_audit": dict(local_audit),
        "response_contract": {
            "accepted": "boolean",
            "severity": "ok | warning | reject",
            "issues": ["short strings"],
            "recommended_changes": ["optional strings; do not mutate the scenario"],
        },
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def request_director_review(instruction: str, context: Mapping[str, Any],
                           compiled_events: list[dict[str, Any]],
                           local_audit: Mapping[str, Any], *, base_url: str,
                           model: str, api_key: str | None = None,
                           api_path: str | None = None,
                           api_format: str = "chat",
                           reasoning_effort: str = "none",
                           timeout_s: float | None = None) -> dict[str, Any]:
    timeout_s = configured_director_timeout() if timeout_s is None else float(timeout_s)
    api_format = api_format.strip().lower()
    if api_format not in API_FORMATS:
        raise ValueError(f"unsupported director API format: {api_format}")
    reasoning_effort = reasoning_effort.strip().lower()
    if reasoning_effort not in REASONING_EFFORTS:
        raise ValueError(f"unsupported reasoning effort: {reasoning_effort}")
    url = completion_url(base_url, api_path, api_format)
    messages = build_review_prompt(instruction, context, compiled_events, local_audit)
    timeout_retries = configured_director_timeout_retries()
    if api_format == "responses":
        response, input_shape = _post_responses_compat(
            url, messages, model, reasoning_effort, api_key, timeout_s,
            timeout_retries)
        review = _json_content(_extract_chat_content(response, api_format))
        accepted = review.get("accepted")
        if not isinstance(accepted, bool):
            raise ValueError("director review must contain boolean accepted")
        review.setdefault("severity", "ok" if accepted else "reject")
        review.setdefault("issues", [])
        review.setdefault("recommended_changes", [])
        review["endpoint"] = url
        review["input_shape"] = input_shape
        review["model"] = model
        return review
    else:
        payload = {
            "model": model,
            "response_format": {"type": "json_object"},
            "messages": messages,
            "stream": False,
        }
        if reasoning_effort == "none":
            payload["temperature"] = 0.0
        else:
            payload["reasoning_effort"] = reasoning_effort
    response = _post_json(url, payload, api_key, timeout_s, timeout_retries)
    review = _json_content(_extract_chat_content(response, api_format))
    accepted = review.get("accepted")
    if not isinstance(accepted, bool):
        raise ValueError("director review must contain boolean accepted")
    review.setdefault("severity", "ok" if accepted else "reject")
    review.setdefault("issues", [])
    review.setdefault("recommended_changes", [])
    review["endpoint"] = url
    review["model"] = model
    return review


def _number(value: Any, default: float, lo: float, hi: float) -> tuple[float, bool]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default, True
    clipped = min(hi, max(lo, number))
    return clipped, clipped != number


def _event_distance(event: Mapping[str, Any], *, clip_start_m: float,
                    clip_span_m: float, nominal_speed_mps: float,
                    fallback_ratio: float) -> tuple[float, str]:
    trigger = event.get("trigger") if isinstance(event.get("trigger"), dict) else {}
    relative_time = event.get("relative_time_s", trigger.get("relative_time_s"))
    if relative_time is not None:
        t, _ = _number(relative_time, fallback_ratio * clip_span_m / nominal_speed_mps, 1.0, max(1.0, clip_span_m / nominal_speed_mps - 1.0))
        return clip_start_m + t * nominal_speed_mps, "relative_time_s"
    ratio = event.get("clip_ratio", trigger.get("clip_ratio"))
    if ratio is not None:
        r, _ = _number(ratio, fallback_ratio, 0.15, 0.85)
        return clip_start_m + r * clip_span_m, "clip_ratio"
    distance = event.get("distance_m", trigger.get("distance_m"))
    if distance is not None:
        d, _ = _number(distance, clip_start_m + fallback_ratio * clip_span_m, clip_start_m + 1.0, clip_start_m + clip_span_m - 1.0)
        return d, "distance_m"
    return clip_start_m + fallback_ratio * clip_span_m, "fallback_ratio"


def _parameters(primitive: str, raw: Mapping[str, Any],
                default_driver_style: str = "normal") -> tuple[dict[str, Any], list[str]]:
    raw = raw if isinstance(raw, Mapping) else {}
    params: dict[str, Any] = {}
    issues: list[str] = []
    if primitive == "lead_vehicle_hard_brake":
        specs = {
            "threat_gap_m": (6.0, *EVENT_THREAT_GAP_BOUNDS_M["lead_vehicle_hard_brake"]),
            "lead_decel_mps2": (-5.2, -7.0, -3.0),
            "lead_brake_duration_s": (1.4, 0.5, 3.0),
            "ego_reaction_s": (0.5, 0.3, 0.8),
            "ego_brake_duration_s": (1.4, 0.8, 2.5),
        }
    else:
        specs = {
            "initial_gap_m": (8.0, *EVENT_THREAT_GAP_BOUNDS_M["left_cutin"]),
            "actor_speed_mps": (7.5, 4.5, 11.0),
            "cutin_duration_s": (5.8, 5.0, 8.0),
            "ego_reaction_s": (0.5, 0.3, 0.8),
            "ego_brake_duration_s": (1.4, 0.8, 2.5),
        }
    for name, (default, lo, hi) in specs.items():
        value, clipped = _number(raw.get(name), default, lo, hi)
        params[name] = round(value, 4)
        if clipped:
            issues.append(f"{name} clipped to [{lo}, {hi}]")
    extras = {
        "hold_speed_mps": (0.0, 0.0, 14.0),
        "hold_duration_s": (0.0, 0.0, 14.0),
        "yield_speed_mps": (0.0, 0.0, 14.0),
        "yield_duration_s": (0.0, 0.0, 14.0),
        "lead_recovery_duration_s": (4.5, 2.0, 8.0),
        "recovery_speed_mps": (7.0, 4.0, 12.0),
        "ego_recovery_duration_s": (4.5, 2.0, 8.0),
        "ego_decel_mps2": (-3.8, -6.0, -1.5),
    }
    for key, (default, lo, hi) in extras.items():
        if key in raw:
            value, clipped = _number(raw[key], default, lo, hi)
            params[key] = round(value, 4)
            if clipped:
                issues.append(f"{key} clipped to [{lo}, {hi}]")
    # Solver-owned actor binding is a typed identity, not a continuous
    # parameter. Preserve it through the legacy event compiler so the
    # Executor can promote that ambient actor instead of spawning a duplicate.
    if raw.get("source_actor_id"):
        params["source_actor_id"] = str(raw["source_actor_id"])
    if raw.get("completion_mode") in {"complete", "pressure_only"}:
        params["completion_mode"] = str(raw["completion_mode"])
    if raw.get("pressure_level") is not None:
        level = str(raw["pressure_level"]).lower()
        if level in {"mild", "moderate", "strong", "high"}:
            params["pressure_level"] = level
    if raw.get("pressure") is not None and "pressure_level" not in params:
        level = str(raw["pressure"]).lower()
        aliases = {"slight": "mild", "gentle": "mild", "weak": "mild", "aggressive": "strong", "heavy": "strong"}
        params["pressure_level"] = aliases.get(level, level) if aliases.get(level, level) in {"mild", "moderate", "strong", "high"} else "moderate"
    if raw.get("single_core_conflict"):
        params["single_core_conflict"] = True
    requested_style = str(raw.get("driver_style", default_driver_style) or default_driver_style).lower()
    params["driver_style"] = normalize_driver_style(requested_style, default_driver_style)
    if requested_style not in DRIVER_STYLES:
        issues.append("driver_style defaulted to the scenario driver profile")
    # No explicit short visibility window: the executor keeps a controlled
    # cut-in actor in the source-lane flow from frame zero.  This avoids a
    # late materialization at event start and leaves the actor's normal
    # approach visible to the reviewer.
    params["source"] = "ai_director_compiled_and_locally_clamped"
    return params, issues


def compile_director_plan(base_spec: Mapping[str, Any], plan: Mapping[str, Any], *,
                          clip_start_m: float, duration_s: float,
                          event_count: int, nominal_speed_mps: float = 7.0,
                          seed: int = 0,
                          default_driver_style: str = "normal") -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert a director plan into executable ScenarioSpec event objects."""
    raw_events = plan.get("events") if isinstance(plan, Mapping) else None
    audit: dict[str, Any] = {
        "schema_version": DIRECTOR_SCHEMA,
        "accepted": True,
        "issues": [],
        "warnings": [],
        "event_count_requested": int(event_count),
        "event_count_received": len(raw_events) if isinstance(raw_events, list) else 0,
        "source": "ai_director",
    }
    # Preserve the model's concise, user-visible rationale as audit data.  It
    # is deliberately structured rather than a hidden chain-of-thought dump.
    model_audit = plan.get("audit") if isinstance(plan, Mapping) else None
    if isinstance(model_audit, Mapping):
        audit["model_audit"] = dict(model_audit)
    audit["pre_rules"] = DIRECTOR_PRE_RULES
    if not isinstance(raw_events, list) or not raw_events:
        audit["accepted"] = False
        audit["issues"].append("director plan has no events")
        return [], audit
    clip_span_m = max(1.0, duration_s * nominal_speed_mps)
    # Use the base templates only as a source of participants and constraints.
    templates = {str(e.get("intent", {}).get("primitive")): e for e in base_spec.get("events", [])}
    templates.setdefault("lead_vehicle_hard_brake", {
        "participants": ["ego", "lead_car_01"],
        "constraints": {"collision_free": True},
    })
    templates.setdefault("left_cutin", {"participants": ["ego", "event_actor_E2"], "constraints": {"collision_free": True}})
    templates.setdefault("right_cutin", {"participants": ["ego", "event_actor_E3"], "constraints": {"collision_free": True}})
    selected: list[tuple[float, dict[str, Any]]] = []
    actor_by_orchestration_agent: dict[str, str] = {}
    # ``event_count`` is an actor/emergency budget, while a single actor may
    # carry multiple ordered phases (cut-in -> hard-brake). Keep all phases
    # for an already admitted orchestration agent instead of truncating the
    # second phase when --events=1.
    admitted_agents: set[str] = set()
    max_agents = max(1, min(2, int(event_count)))
    for index, raw in enumerate(raw_events):
        if not isinstance(raw, Mapping):
            audit["issues"].append(f"event {index + 1} is not an object")
            continue
        orchestration_agent = str(raw.get("orchestration_agent", "")).strip()
        agent_key = orchestration_agent or f"primitive_{index}"
        if agent_key not in admitted_agents and len(admitted_agents) >= max_agents:
            continue
        admitted_agents.add(agent_key)
        primitive = str(raw.get("primitive", "")).strip()
        if primitive not in ALLOWED_PRIMITIVES:
            audit["issues"].append(f"unsupported primitive: {primitive or '<empty>'}")
            continue
        ratio = 0.3 + 0.4 * (index / max(1, event_count - 1)) if event_count > 1 else 0.45
        distance, trigger_source = _event_distance(
            raw, clip_start_m=clip_start_m, clip_span_m=clip_span_m,
            nominal_speed_mps=nominal_speed_mps, fallback_ratio=ratio)
        if raw.get("absolute_route_s_m") is not None:
            try:
                distance = float(raw["absolute_route_s_m"])
                trigger_source = "absolute_route_s_m"
            except (TypeError, ValueError):
                audit["issues"].append(f"event {index + 1} absolute_route_s_m invalid")
        params, issues = _parameters(primitive, raw.get("parameters", {}), default_driver_style)
        affected_raw = raw.get("affected_actors", [])
        affected: list[dict[str, Any]] = []
        if isinstance(affected_raw, list):
            for aidx, item in enumerate(affected_raw[:3]):
                if not isinstance(item, Mapping):
                    continue
                role = str(item.get("role", "")).strip()
                action = str(item.get("action", "")).strip()
                if role not in DIRECTOR_PRE_RULES["affected_background_actors"]["allowed_roles"]:
                    audit["issues"].append(f"event {index + 1} affected actor role rejected: {role or '<empty>'}")
                    continue
                if action not in DIRECTOR_PRE_RULES["affected_background_actors"]["allowed_actions"]:
                    audit["issues"].append(f"event {index + 1} affected actor action rejected: {action or '<empty>'}")
                    continue
                delta, clipped_delta = _number(item.get("speed_delta_mps"), -1.2 if action in {"brake", "yield"} else 1.0, -4.0, 4.0)
                offset, clipped_offset = _number(item.get("trigger_offset_s"), 0.5, 0.0, 2.0)
                duration, clipped_duration = _number(item.get("duration_s"), 3.0, 1.0, 8.0)
                affected.append({
                    "role": role, "action": action,
                    "speed_delta_mps": round(delta, 4),
                    "trigger_offset_s": round(offset, 4),
                    "duration_s": round(duration, 4),
                    "reason": str(item.get("reason") or "nearby actor reacts to the emergency"),
                })
                if clipped_delta or clipped_offset or clipped_duration:
                    audit["issues"].append(f"event {index + 1} affected actor {aidx + 1} parameters clipped")
        params["affected_actors"] = affected
        params["director_trigger_source"] = trigger_source
        event_id = f"E{index + 1}"
        template = templates.get(primitive, {})
        participants = list(template.get("participants", []))
        # Avoid assigning the same event actor twice when the director asks
        # for two cut-ins of the same side.
        if orchestration_agent and orchestration_agent in actor_by_orchestration_agent:
            participants = ["ego", actor_by_orchestration_agent[orchestration_agent]]
        elif primitive == "lead_vehicle_hard_brake" and any(
                event.get("intent", {}).get("primitive") == primitive for _, event in selected):
            participants = ["ego", f"lead_car_{index + 1:02d}"]
        elif primitive != "lead_vehicle_hard_brake":
            participants = ["ego", f"event_actor_{event_id}"]
        if orchestration_agent and primitive in {"left_cutin", "right_cutin", "lead_vehicle_hard_brake"}:
            actor_by_orchestration_agent.setdefault(orchestration_agent, str(participants[-1]))
        event = {
            "event_id": event_id,
            "category": None,
            "trigger": {"distance_m": round(float(distance), 2), "time_s": None, "condition": "ego_reaches_distance"},
            "participants": participants,
            "intent": {
                "primitive": primitive,
                "subtype": raw.get("subtype"),
                "parameters": params,
            },
            "constraints": {
                "collision_free": True,
                "reason": str(raw.get("reason") or raw.get("rationale") or "AI Director synthetic emergency"),
                "source": "ai_director_locally_validated",
            },
        }
        if raw.get("actor_id") and primitive in {"left_cutin", "right_cutin", "lead_vehicle_hard_brake"}:
            actor_id = str(raw["actor_id"])
            event["participants"] = ["ego", actor_id]
        if orchestration_agent:
            event["orchestration_agent"] = orchestration_agent
            event["orchestration_event_id"] = str(raw.get("orchestration_event_id", ""))
        selected.append((float(distance), event))
        audit["issues"].extend(issues)
    selected.sort(key=lambda item: item[0])
    for index, (_, event) in enumerate(selected):
        event["event_id"] = f"E{index + 1}"
        if event["intent"]["primitive"] != "lead_vehicle_hard_brake":
            preserved_actor = next((str(x) for x in event.get("participants", []) if str(x) != "ego"), "")
            event["participants"] = ["ego", preserved_actor or f"event_actor_E{index + 1}"]
    if len(selected) != max(1, min(2, event_count)):
        audit["accepted"] = False
        audit["issues"].append("director event count or primitive set was invalid")
    audit["event_count_compiled"] = len(selected)
    audit["warnings"].append("local executor and collision audit remain authoritative")
    # Parameter clipping is a repair, not a hard failure. Unsupported events
    # and missing events are hard failures and should trigger deterministic
    # fallback in the caller.
    return [event for _, event in selected], audit


def env_director_config() -> dict[str, str | None]:
    """Read configuration without exposing secrets in manifests or logs."""
    return {
        "base_url": _config_value("DIRECTOR_BASE_URL"),
        "model": _config_value("DIRECTOR_MODEL", default="gpt-6-astra"),
        "api_key": _config_value("DIRECTOR_API_KEY"),
        "api_path": _config_value("DIRECTOR_API_PATH"),
        "api_format": _config_value("DIRECTOR_API_FORMAT", default="chat"),
        "reasoning_effort": _config_value("DIRECTOR_REASONING_EFFORT", default="none"),
    }


def env_executor_config() -> dict[str, str | None]:
    """Read isolated Executor AI repair-agent connection settings.

    Executor credentials and endpoint intentionally never inherit Director
    values. A missing Qwen endpoint/key must be configured explicitly.
    """
    return {
        "base_url": _config_value("EXECUTOR_BASE_URL"),
        "model": _config_value("EXECUTOR_MODEL", default="qwen3.8max"),
        "api_key": _config_value("EXECUTOR_API_KEY"),
        "api_path": _config_value("EXECUTOR_API_PATH"),
        "api_format": _config_value("EXECUTOR_API_FORMAT", default="chat"),
        "reasoning_effort": _config_value("EXECUTOR_REASONING_EFFORT", default="none"),
    }
