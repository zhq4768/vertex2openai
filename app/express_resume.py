"""Compatibility for Tavern's reply tool and Express streaming checkpoints."""
import asyncio
from contextlib import aclosing
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
import time
from uuid import uuid4

import httpx
import twintail
from google.genai import types
from google.genai.errors import APIError
from call_tracker import candidate_token_count
from error_utils import MAX_AUTOMATIC_RETRY_WAIT, exponential_retry_delay

try:
    from aiohttp import ClientConnectionError
except ImportError:
    ClientConnectionError = httpx.TransportError


TAVERN_REPLY_TOOL = "response_body"
# The full-guard helper embeds the conversation after a fixed prefix.
# Accept only known content contracts, never a function by name alone.
_TAVERN_CONTENT_DESCRIPTIONS = (
    "保证回复内容是正常的，带需要标签格式的可读文本哦",
    "把完整回复全部放进这个 content 字段里（含所有标签格式的可读文本）。不要新增 content 以外的任何字段。",
)
NATIVE_STREAM_BUDGET = 65_536
TAVERN_MAX_EXTRA_SEGMENTS = 4


class TextContinuation:
    """Keep the visible prefix of one reply across new upstream requests."""

    def __init__(self, budget, tool_name, segment_budget, *, transport_instruction=""):
        self.remaining = budget
        field = "response" if tool_name == twintail.TOOL else "content"
        self.transport_instruction = transport_instruction or f"通过 {tool_name} 工具的 {field} 参数输出接下来的正文。"
        self.segment_budget = segment_budget
        self.segments = 0
        self.body = []
        self.segment_start = 0
        self.overlap_tail = ""
        self.overlap_buffer = ""
        self.replay_prefix = ""
        self.replay_offset = 0

    def visible_metadata(self):
        # The combined text is the history of this turn across all requests.
        return {"ordinary_parts": [{"kind": "text", "text": "".join(self.body)}]}

    def accept_text(self, text, *, flush=False):
        if self.replay_offset:
            expected = self.replay_prefix[self.replay_offset:self.replay_offset + len(text)]
            if not flush and text == expected and self.replay_offset + len(text) < len(self.replay_prefix):
                self.replay_offset += len(text)
                return ""
            common = next((i for i, (a, b) in enumerate(zip(text, expected)) if a != b), len(expected))
            text = text[common:]
            self.replay_prefix = ""
            self.replay_offset = 0
        if self.overlap_tail:
            self.overlap_buffer += text
            probe = self.replay_prefix[:64]
            if len(probe) == 64 and self.overlap_buffer.startswith(probe):
                text = self.overlap_buffer
                self.replay_offset = 64
                self.overlap_tail = self.overlap_buffer = ""
                return self.accept_text(text[64:], flush=flush)
            if not flush and (probe.startswith(self.overlap_buffer) or self.overlap_buffer in self.overlap_tail):
                return ""
            text = self.overlap_buffer
            for length in range(min(len(text), len(self.overlap_tail)), 31, -1):
                if self.overlap_tail.endswith(text[:length]):
                    text = text[length:]
                    break
            self.overlap_tail = self.overlap_buffer = ""
            self.replay_prefix = ""
        if text:
            self.body.append(text)
        return text

    def process_frame(self, line, *, defer_finish=False):
        payload = json.loads(line[6:])
        choice = payload["choices"][0]
        delta = choice["delta"]
        content = delta.get("content")
        if content or choice.get("finish_reason"):
            text = self.accept_text(content or "", flush=bool(choice.get("finish_reason")))
            if text != (content or ""):
                delta["content"] = text
        if defer_finish:
            choice["finish_reason"] = None
        if (defer_finish or self.segments) and not delta.get("tool_calls"):
            extra = delta.get("extra_content") or {}
            extra.pop("google", None)
            if not extra:
                delta.pop("extra_content", None)
            if choice.get("finish_reason"):
                delta.setdefault("extra_content", {})["google"] = self.visible_metadata()
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    def next_request(self, original_contents, original_config, used_budget):
        self.remaining -= used_budget
        if self.segments >= TAVERN_MAX_EXTRA_SEGMENTS or self.remaining <= 0:
            return None
        if not any(text.strip() for text in self.body[self.segment_start:]):
            return None
        prefix = "".join(self.body)
        self.segments += 1
        self.segment_start = len(self.body)
        self.overlap_tail = prefix[-2048:]
        self.replay_prefix = prefix
        cfg = {
            **original_config,
            "max_output_tokens": min(self.remaining, self.segment_budget),
            "automatic_continuation": False,
        }
        cfg.pop("continuation_token", None)
        contents = list(original_contents)
        if contents and contents[-1].role == "model":
            # An assistant prefill may already be at the start of the delivered text.
            last_model = contents[-1]
            parts = list(last_model.parts or [])
            prefill = "".join(part.text or "" for part in parts if not part.thought)
            new_text = prefix.removeprefix(prefill)
            if new_text:
                contents[-1] = last_model.model_copy(update={"parts": [*parts, types.Part(text=new_text)]})
        else:
            contents.append(types.Content(role="model", parts=[types.Part(text=prefix)]))
        contents.append(types.Content(role="user", parts=[types.Part(text=(
            "从上一条正文的最后一个字接着写，延续原有视角、语气和格式。\n"
            + self.transport_instruction
        ))]))
        return contents, cfg


def is_tavern_request(request):
    tools = [tool for tool in (request.tools or []) if tool.get("type") == "function"]
    if len(tools) == 1 and twintail.is_reply(tools[0].get("function")):
        choice = request.tool_choice
        return (len(request.tools) == 1 and not request.response_format
                and (choice in ("auto", "required") or choice == {"type": "function", "function": {"name": twintail.TOOL}}))
    return (
        len(tools) == 1
        and tools[0].get("type") == "function"
        and request.tool_choice in ("required", "auto")
        and _is_tavern_tool(tools[0].get("function") or {})
    )


def is_tavern_reply(config):
    """Recognize the two existing Tavern Helper tool declarations."""
    declarations = [declaration for tool in (config.get("tools") or [])
                    for declaration in (tool.get("function_declarations") or [])]
    if len(declarations) != 1:
        return False
    mode = (config.get("tool_config") or {}).get("function_calling_config", {}).get("mode")
    return mode in {"ANY", "AUTO", "VALIDATED"} and (
        _is_tavern_tool(declarations[0]) or twintail.is_reply(declarations[0]))


def _is_tavern_tool(tool):
    schema = tool.get("parameters") or tool.get("parameters_json_schema") or {}
    properties = schema.get("properties") or {}
    content = properties.get("content") or {}
    description = tool.get("description") or ""
    return (
        tool.get("name") == TAVERN_REPLY_TOOL
        and set(properties) == {"content"}
        and schema.get("required") == ["content"]
        and str(content.get("type", "")).lower() == "string"
        and (
            description == "图灵，给我把所有输出都吐到这里"
            or (
                description.startswith("以下是创作的详细内容说明：")
                and content.get("description") in _TAVERN_CONTENT_DESCRIPTIONS
            )
        )
    )


@dataclass
class StreamTrace:
    started: float
    trace_id: str = field(default_factory=lambda: uuid4().hex[:8])
    wire_calls: int = 0
    last_payload_wire_call: int = -1
    first_body_fields: dict[str, bytes] | None = None
    first_target: bytes | None = None
    first_body_at: float | None = None
    max_body_gap: float = 0.0
    initial_prompt: int = 0
    initial_cached: int = 0
    last_body_at: float | None = None
    last_gap_log_at: float | None = None
    last_request_resumed: bool = False
    last_http_status: int | None = None
    rejected_resume: APIError | None = None
    interrupted: Exception | None = None
    text_recovery_delay: float | None = None
    started_hops: int = 0
    generated_hops: int = 0
    expected_reply_tool: str = ""
    reply_tool: str = ""
    reply_tool_args: str = ""

    # Argument deltas may omit the tool name. Only follow a still-open call
    # on the same candidate, and never log or persist upstream call IDs.
    _open_reply_calls: dict[int, str] = field(default_factory=dict, repr=False)

    def observe_reply_tool(self, parts, candidate_index=0):
        """Only upstream function-call parts count. Never log arguments or arbitrary names."""
        name = self.expected_reply_tool
        if name not in (TAVERN_REPLY_TOOL, twintail.TOOL, "compose_reply"):
            return
        if self.reply_tool_args in ("参数分片", "完整参数"):
            return
        for part in parts:
            call = getattr(part, "function_call", None)
            if call is None:
                continue
            call_name = getattr(call, "name", None)
            call_id = getattr(call, "id", None) or ""
            pending_id = self._open_reply_calls.pop(candidate_index, None)
            if call_name:
                if call_name != name:
                    continue
            elif pending_id is None or (pending_id and call_id and pending_id != call_id):
                continue
            if getattr(call, "will_continue", False):
                self._open_reply_calls[candidate_index] = call_id or ("" if call_name else pending_id)
            if getattr(call, "partial_args", None):
                kind = "参数分片"
            elif getattr(call, "args", None) and not getattr(call, "will_continue", False):
                kind = "完整参数"
            else:
                kind = "调用起始帧"
            if not self.reply_tool:
                self.log(f"收到工具调用 {name}（{kind}）")
            elif kind != self.reply_tool_args:
                self.log(f"{name} 已收到{kind}")
            self.reply_tool = name
            self.reply_tool_args = kind
            if kind != "调用起始帧":
                return

    def log_tavern_result(self, config, receipt):
        if self.expected_reply_tool != TAVERN_REPLY_TOOL:
            return
        calling = (config.get("tool_config") or {}).get("function_calling_config") or {}
        enabled = "已启用" if calling.get("stream_function_call_arguments") else "未启用"
        state = {
            "参数分片": "已收到参数分片",
            "完整参数": "已收到完整参数",
            "调用起始帧": "已收到工具名，参数形式未确认",
        }.get(receipt, "未检测到正文工具调用")
        print(f"🛡️ [抗截断结果] {TAVERN_REPLY_TOOL} | 分片请求{enabled} | {state}", flush=True)

    def log(self, message):
        print(f"🔁 [Express 续接 {self.trace_id}] +{time.monotonic() - self.started:.1f}s {message}", flush=True)

    def observe_body(self, *, quiet=False):
        now = time.monotonic()
        if self.last_body_at is None:
            self.first_body_at = now
            if not quiet:
                self.log(f"出站请求 {self.wire_calls or '未记录'} · 收到首个上游正文或工具数据")
        else:
            gap = now - self.last_body_at
            self.max_body_gap = max(self.max_body_gap, gap)
            if not quiet and gap >= 10 and (self.last_gap_log_at is None or now - self.last_gap_log_at >= 60):
                self.last_gap_log_at = now
                self.log(f"出站请求 {self.wire_calls or '未记录'} · 上游正文或工具数据间隔 {gap:.1f}s")
        self.last_body_at = now


_ACTIVE_TRACE = ContextVar("express_resume_trace", default=None)


async def log_stream_request(request):
    trace = _ACTIVE_TRACE.get()
    if trace is None or not request.url.path.endswith(":streamGenerateContent"):
        return
    try:
        body = json.loads(request.content)
    except (ValueError, AttributeError):
        return
    if not isinstance(body, dict):
        return
    token = body.pop("continuationToken", None)
    token_alias = body.pop("continuation_token", None)
    generation = body.get("generationConfig")
    nested_token = None
    if isinstance(generation, dict):
        nested_token = generation.pop("continuationToken", None)
        nested_alias = generation.pop("continuation_token", None)
        nested_token = nested_token or nested_alias
    top_level_token = token or token_alias
    resumed = bool(top_level_token or nested_token)
    fingerprints = {
        key: sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).digest()
        for key, value in body.items()
    }
    target = sha256(str(request.url).encode()).digest()
    trace.wire_calls += 1
    trace.last_request_resumed = resumed
    trace.last_http_status = None
    request.extensions["vertex2openai_stream_hop"] = trace.wire_calls
    if trace.first_body_fields is None and not resumed:
        trace.first_body_fields = fingerprints
        trace.first_target = target
    phase = "首段"
    if resumed:
        token_location = "请求顶层" if top_level_token else "generationConfig 内"
        comparison = "无首段可校验"
        if trace.first_body_fields is not None:
            changed = sorted(
                key for key in fingerprints.keys() | trace.first_body_fields.keys()
                if fingerprints.get(key) != trace.first_body_fields.get(key)
            )
            if trace.first_target != target:
                changed.append("请求地址")
            comparison = f"与首段差异={','.join(changed)}" if changed else "除令牌外与首段一致"
        phase = f"续接段 · 令牌位置={token_location} · {comparison}"
    api_version = request.url.path.lstrip("/").split("/", 1)[0]
    trace.log(
        f"出站请求 {trace.wire_calls} · {phase} · API={api_version}"
        f" · X-Server-Timeout={request.headers.get('X-Server-Timeout', '未设置')}"
    )


async def log_stream_response(response):
    trace = _ACTIVE_TRACE.get()
    hop = response.request.extensions.get("vertex2openai_stream_hop")
    if trace is not None and hop is not None:
        if hop == trace.wire_calls:
            trace.last_http_status = response.status_code
        trace.log(f"出站请求 {hop} · HTTP {response.status_code}")


def _retry_delay(error, interval, attempt=0):
    delay = exponential_retry_delay(interval, attempt)
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) or getattr(error, "headers", None)
    raw = headers.get("Retry-After") if headers else None
    if raw:
        try:
            seconds = float(raw)
        except ValueError:
            try:
                seconds = (parsedate_to_datetime(raw) - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                return None
        if not float("-inf") < seconds <= MAX_AUTOMATIC_RETRY_WAIT:
            return None
        delay = max(delay, seconds)
    # When Google supplies a structured delay, do not substitute our default.
    details = getattr(error, "details", None)
    if isinstance(details, dict):
        nested = details.get("error")
        details = nested if isinstance(nested, dict) else details
        for detail in details.get("details") or []:
            if not isinstance(detail, dict) or not detail.get("@type", "").endswith("/google.rpc.RetryInfo"):
                continue
            value = str(detail.get("retryDelay", ""))
            try:
                seconds = float(value.removesuffix("s"))
            except ValueError:
                return None
            if not value.endswith("s") or not 0 <= seconds <= MAX_AUTOMATIC_RETRY_WAIT:
                return None
            delay = max(delay, seconds)
    return delay


_USAGE_FIELDS = (
    "prompt_token_count", "candidates_token_count", "thoughts_token_count",
    "tool_use_prompt_token_count", "cached_content_token_count", "total_token_count",
)


def _combine_usage(previous, current):
    if previous is None or current is None:
        return current
    merged = {}
    for name in _USAGE_FIELDS:
        a, b = getattr(previous, name, None), getattr(current, name, None)
        if a is not None:
            merged[name] = a + (b or 0)
    return current.model_copy(update=merged)


def _merge_usage_snapshot(previous, current):
    if getattr(current, "candidates_token_count", None) is None:
        output_count = candidate_token_count(current)
        if output_count is not None:
            current = current.model_copy(update={"candidates_token_count": output_count})
    if previous is None:
        return current
    merged = {}
    for name in _USAGE_FIELDS:
        before = getattr(previous, name, None)
        now = getattr(current, name, None)
        if before is not None and (now is None or now < before):
            merged[name] = before
    return current.model_copy(update=merged) if merged else current


def express_wire_args(contents, config):
    """Place the Canary-compatible tool fields in the SDK's REST body override."""
    tool_config = config.get("tool_config") or {}
    include_invocations = tool_config.get("include_server_side_tool_invocations") is True
    server_parts = isinstance(contents, list) and any(
        getattr(part, "tool_call", None) is not None or getattr(part, "tool_response", None) is not None
        for content in contents for part in (getattr(content, "parts", None) or [])
    )
    if not (include_invocations or server_parts):
        return {"contents": contents, "config": config}

    call_config = {**config}
    if include_invocations:
        call_config["tool_config"] = {key: value for key, value in tool_config.items()
                                      if key != "include_server_side_tool_invocations"}
        options = types.HttpOptions.model_validate(config.get("http_options") or {})
        extra_body = {**(options.extra_body or {})}
        extra_body["toolConfig"] = {**extra_body.get("toolConfig", {}), "includeServerSideToolInvocations": True}
        if server_parts:
            extra_body["contents"] = [content.model_dump(by_alias=True, mode="json", exclude_none=True)
                                      for content in contents]
            # The SDK requires a nonempty value before applying the wire override.
            contents = " "
        call_config["http_options"] = options.model_copy(update={"extra_body": extra_body})
    elif server_parts:
        sanitized = []
        for content in contents:
            parts = [part for part in (content.parts or []) if part.tool_call is None and part.tool_response is None]
            if parts:
                sanitized.append(content.model_copy(update={"parts": parts}))
        contents = sanitized
    return {"contents": contents, "config": call_config}


class ExpressStreamIdleTimeout(TimeoutError):
    def __init__(self, seconds):
        super().__init__(f"Express 上游输出停滞，等待 {seconds:g} 秒未收到正文、思考或新的检查点。")


async def _read_stream_frame(stream, idle_left, idle_seconds):
    if idle_left is None:
        return await anext(stream)
    if idle_left <= 0:
        raise ExpressStreamIdleTimeout(idle_seconds)
    timeout = asyncio.timeout(idle_left)
    try:
        async with timeout:
            return await anext(stream)
    except TimeoutError as error:
        if timeout.expired():
            raise ExpressStreamIdleTimeout(idle_seconds) from error
        raise


def _has_body(parts):
    return any(
        (p.function_call and (p.function_call.args or getattr(p.function_call, "partial_args", None)))
        or (p.text and not p.thought) or p.inline_data or p.file_data
        for p in parts
    )


async def stream_express_content(models, *, model, contents, config, trace=None, diagnostics=None, text_followup=False,
                                 retry_max=1, retry_interval=2, wait_retry=asyncio.sleep, idle_seconds=0):
    """Follow a checkpoint only while the client is still at that checkpoint."""
    native_enabled = ((config.get("max_output_tokens") or 0) > NATIVE_STREAM_BUDGET
                      and config.get("automatic_continuation") is not False
                      and (config.get("candidate_count") or 1) == 1)
    if not native_enabled and trace is None and not text_followup:
        async with aclosing(await models.generate_content_stream(model=model, **express_wire_args(contents, config))) as stream:
            async for frame in stream:
                if diagnostics is not None:
                    has_body = False
                    for candidate in frame.candidates or []:
                        parts = getattr(candidate.content, "parts", None) or []
                        diagnostics.observe_reply_tool(parts, getattr(candidate, "index", None) or 0)
                        has_body |= _has_body(parts)
                    if has_body:
                        diagnostics.observe_body(quiet=True)
                yield frame
        return

    can_fall_back = trace is not None
    trace = trace or diagnostics or StreamTrace(time.monotonic())
    trace.log("开始长输出流")
    token = config.get("continuation_token")
    used_tokens = set()
    retry_counts = {}
    prior_usage = None
    loop = asyncio.get_running_loop()
    while True:
        call_config = {**config, "automatic_continuation": False}
        if token:
            used_tokens.add(token)
            call_config["continuation_token"] = token
        checkpoint = None
        progress_after_checkpoint = False
        received_frame = False
        received_payload = False
        received_body = False
        idle_left = None
        terminal = False
        continuation = False
        hop_usage = None
        hop_snapshot = None
        error = None
        trace.started_hops += 1
        try:
            context_token = _ACTIVE_TRACE.set(trace)
            try:
                stream = await models.generate_content_stream(model=model, **express_wire_args(contents, call_config))
            finally:
                _ACTIVE_TRACE.reset(context_token)
            async with aclosing(stream):
                while True:
                    context_token = _ACTIVE_TRACE.set(trace)
                    read_started = loop.time()
                    try:
                        frame = await _read_stream_frame(stream, idle_left, idle_seconds)
                    except StopAsyncIteration:
                        break
                    finally:
                        _ACTIVE_TRACE.reset(context_token)
                    # Count only upstream read time so a slow client cannot trip the watchdog.
                    if idle_left is not None:
                        idle_left -= loop.time() - read_started
                    received_frame = True
                    if frame.prompt_feedback and frame.prompt_feedback.block_reason:
                        terminal = True
                    frame_has_body = False
                    frame_has_thought = False
                    prior_checkpoint = checkpoint
                    for candidate in frame.candidates or []:
                        parts = getattr(candidate.content, "parts", None) or []
                        trace.observe_reply_tool(parts, getattr(candidate, "index", None) or 0)
                        if not received_payload and (parts or candidate.continuation_token):
                            received_payload = True
                            trace.generated_hops += 1
                        has_body = _has_body(parts)
                        frame_has_body |= has_body
                        has_thought = any(p.text and p.thought for p in parts)
                        frame_has_thought |= has_thought
                        if (has_body or has_thought) and trace.last_payload_wire_call != trace.started_hops:
                            trace.last_payload_wire_call = trace.started_hops
                            trace.log(f"上游请求 {trace.wire_calls or '未记录'} · 收到数据（正文或工具={has_body}, 思考={has_thought}）")
                        if (native_enabled and candidate.continuation_token and candidate.continuation_token != checkpoint
                                and candidate.continuation_token not in used_tokens):
                            checkpoint = candidate.continuation_token
                            progress_after_checkpoint = False
                            trace.log("收到新检查点")
                        elif parts:
                            progress_after_checkpoint = True
                        if candidate.finish_reason == "CONTINUATION":
                            continuation = True
                        elif candidate.finish_reason not in (None, "FINISH_REASON_UNSPECIFIED"):
                            terminal = True
                    if frame_has_body:
                        received_body = True
                        trace.observe_body()
                    if idle_seconds and received_body and (frame_has_body or frame_has_thought or checkpoint != prior_checkpoint):
                        idle_left = idle_seconds
                    if frame.usage_metadata is not None:
                        hop_snapshot = _merge_usage_snapshot(hop_snapshot, frame.usage_metadata)
                        if token is None and trace.generated_hops <= 1:
                            trace.initial_prompt = getattr(hop_snapshot, "initial_prompt_token_count", None) or hop_snapshot.prompt_token_count or 0
                            trace.initial_cached = hop_snapshot.cached_content_token_count or 0
                        hop_usage = _combine_usage(prior_usage, hop_snapshot)
                        if hop_usage is not frame.usage_metadata:
                            frame = frame.model_copy(update={"usage_metadata": hop_usage})
                    # Preserve the function-argument decoder across checkpoints.
                    if continuation and checkpoint and not progress_after_checkpoint and frame.candidates:
                        frame = frame.model_copy(update={"candidates": [
                            candidate.model_copy(update={"finish_reason": None})
                            if candidate.finish_reason == "CONTINUATION" else candidate
                            for candidate in frame.candidates
                        ]})
                    yield frame
        except (APIError, httpx.TransportError, ClientConnectionError, TimeoutError) as exc:
            error = exc
            kind = f"HTTP/API {exc.code}" if isinstance(exc, APIError) else (
                str(exc) if isinstance(exc, ExpressStreamIdleTimeout) else type(exc).__name__
            )
            trace.log(f"上游异常 · {kind} · 检查点={bool(checkpoint or token)} · 检查点之后有负载={progress_after_checkpoint}")

        if terminal:
            if isinstance(error, ExpressStreamIdleTimeout):
                trace.log("已收到结束状态，关闭停滞的上游流")
            elif error is not None:
                raise error
            return

        next_token = checkpoint if not progress_after_checkpoint else None
        if isinstance(error, ExpressStreamIdleTimeout):
            if retry_max <= 0:
                next_token = None
            elif not next_token and can_fall_back and received_body:
                trace.text_recovery_delay = 0.0
                trace.log("输出停滞 · 没有可安全重放的检查点 · 尝试正文续写")
        if isinstance(error, APIError):
            if (error.code == 400 and error.status == "INVALID_ARGUMENT" and token
                    and not received_frame and can_fall_back):
                trace.rejected_resume = error
                return
            if error.code in (429, 503):
                retry_token = next_token or (token if not progress_after_checkpoint else None)
                safe_to_retry = retry_token is not None or (text_followup and not received_payload)
                attempts = retry_counts.get(retry_token, 0)
                delay = _retry_delay(error, retry_interval, attempts) if safe_to_retry and attempts < retry_max else None
                if delay is None:
                    if safe_to_retry:
                        reason = "已用完重试次数" if attempts >= retry_max else "上游等待提示超出自动重试范围"
                        trace.log(f"HTTP {error.code} · 停止续传（{reason}）")
                    if can_fall_back and (received_frame or token or text_followup):
                        trace.interrupted = error
                        if error.code == 503 and not safe_to_retry and received_payload and retry_max > 0:
                            trace.text_recovery_delay = _retry_delay(error, retry_interval)
                            reason = "没有可安全重放的检查点"
                            outcome = "尝试正文续写" if trace.text_recovery_delay is not None else "上游等待提示超出自动重试范围"
                            trace.log(f"HTTP 503 · {reason} · {outcome}")
                        return
                    raise error
                retry_counts[retry_token] = attempts + 1
                token = retry_token
                if received_payload and hop_usage is not None:
                    prior_usage = hop_usage
                target = "同一检查点" if retry_token else "当前正文续写段"
                trace.log(f"HTTP {error.code} · 同一凭证、{target}等待 {delay:.1f}s 重试（{attempts + 1}/{retry_max}）")
                await wait_retry(delay)
                continue
            if error.code not in (408, 504) and error.status != "DEADLINE_EXCEEDED":
                raise error

        if next_token:
            token = next_token
            prior_usage = hop_usage if hop_usage is not None else prior_usage
            trace.log("输出停滞 · 使用最新检查点接续原请求" if isinstance(error, ExpressStreamIdleTimeout)
                      else "使用最新检查点接续原请求")
            continue

        if error is None and (continuation or checkpoint or token):
            error = httpx.RemoteProtocolError("Long Decode 续传中断：缺少可安全续接的检查点或最终结束标志。")
        if error is None:
            return
        if can_fall_back and (received_frame or token):
            trace.interrupted = error
            return
        raise error
