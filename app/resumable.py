"""弱网可靠传输：服务端响应缓冲 + 序列号事件 + 断线重放 / 分片轮询拉取。"""

import asyncio
import hashlib
import secrets
import json
import sqlite3
import time
from typing import Any, AsyncIterator, Dict, Iterable, List, Optional, Tuple

import config as app_config
import reply_archive
from runtime_state import app_state

DONE_FRAME = "data: [DONE]\n\n"
KEEP_ALIVE_FRAME = ": keep-alive\n\n"


def _setting(key: str) -> Any:
    try:
        return app_state.get_setting(key, app_config.DEFAULT_SETTINGS.get(key))
    except Exception:
        return app_config.DEFAULT_SETTINGS.get(key)


def is_enabled() -> bool:
    return bool(_setting("resumable_enabled"))


def ttl_seconds() -> float:
    try:
        return max(30.0, float(_setting("resumable_ttl_seconds")))
    except (TypeError, ValueError):
        return float(app_config.DEFAULT_SETTINGS["resumable_ttl_seconds"])


def max_streams() -> int:
    try:
        return max(1, int(_setting("resumable_max_streams")))
    except (TypeError, ValueError):
        return int(app_config.DEFAULT_SETTINGS["resumable_max_streams"])


def compute_stream_id(headers: Any, api_key: str, fingerprint: str) -> Tuple[str, str]:
    """决定这次请求的缓冲区 ID。返回 (id, 来源说明)。"""
    for h in ("x-resume-id", "x-request-id", "x-idempotency-key", "idempotency-key"):
        try:
            v = (headers.get(h) or "").strip()
        except Exception:
            v = ""
        if v:
            digest = hashlib.sha256(f"{api_key}\x00{v}\x00{fingerprint}".encode("utf-8")).hexdigest()[:32]
            return f"cid-{digest}", f"客户端请求头 {h}"
    digest = hashlib.sha256(f"{api_key}\x00{fingerprint}".encode("utf-8")).hexdigest()[:32]
    return f"req-{digest}", "请求体指纹"


def _sse_data(frame: str) -> str:
    # splitlines() 还会切开 JSON 字符串中的 U+2028 等合法正文字符。
    lines = frame.replace("\r", "\n").split("\n")
    return "\n".join(line[5:].lstrip(" ") for line in lines if line.startswith("data:"))


def _sse_payload(data: str) -> dict:
    try:
        value = json.loads(data)
    except (ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def _visible_text(payload: dict, field: str) -> str:
    for choice in payload.get("choices") or []:
        if choice.get("index", 0) == 0:
            content = (choice.get(field) or {}).get("content")
            return content if isinstance(content, str) else ""
    return ""


def _response_body_text(payloads: Iterable[dict], field: str) -> str:
    """只从首个候选的单次 response_body 调用提取正文，忽略思考和签名。"""
    parts = []
    call_id = None
    named = False
    for payload in payloads:
        for choice in payload.get("choices") or []:
            if choice.get("index", 0) != 0:
                continue
            calls = (choice.get(field) or {}).get("tool_calls")
            if not calls:
                continue
            if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
                return ""
            call = calls[0]
            if call.get("index", 0) != 0 or call.get("type", "function") != "function":
                return ""
            if call.get("id"):
                if call_id and call_id != call["id"]:
                    return ""
                call_id = call["id"]
            fn = call.get("function")
            if not isinstance(fn, dict):
                return ""
            if fn.get("name"):
                if fn["name"] != "response_body":
                    return ""
                named = True
            # 假流首帧只有函数名，后续帧按相同 index 补齐参数。
            fragment = fn.get("arguments", "")
            if not named or not isinstance(fragment, str):
                return ""
            parts.append(fragment)
    if not parts:
        return ""
    try:
        args = json.loads("".join(parts))
        if not isinstance(args, dict) or set(args) != {"content"} or not isinstance(args["content"], str):
            return ""
        text = args["content"]
        text.encode("utf-8")  # 拒绝不完整的 Unicode 转义，避免影响接口和存档。
        return text
    except (ValueError, RecursionError):
        return ""


def _stream_error(payload: dict) -> Optional[str]:
    error = payload.get("error")
    if error:
        return str(error.get("message") or error) if isinstance(error, dict) else str(error)
    for choice in payload.get("choices") or []:
        if choice.get("finish_reason") == "error":
            return "上游返回了错误结束状态。"
        content = (choice.get("delta") or {}).get("content")
        if isinstance(content, str) and content.lstrip().startswith(
            ("[Studio 错误]", "[Studio API 错误]", "[Studio 权限错误]", "[Studio 提示] 错误")
        ):
            return content.strip()
    return None


def is_real_output_frame(text: str) -> bool:
    """识别已发送给客户端的正文、思考或工具分片。"""
    payload = _sse_payload(_sse_data(text))
    if payload.get("id") == "chatcmpl-keepalive" or _stream_error(payload):
        return False
    return any(
        (choice.get("delta") or {}).get(key)
        for choice in payload.get("choices") or []
        for key in ("content", "reasoning_content", "tool_calls")
    )


def make_keepalive_sse(model: str) -> str:
    """生成不带序号的假流式保活帧（直接发给在线客户端，不写入 ResumableBuffer）。"""
    keep_alive_data = {
        "id": "chatcmpl-keepalive",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model or "unknown",
        "choices": [{"delta": {"content": ""}, "index": 0, "finish_reason": None}],
    }
    return f"data: {json.dumps(keep_alive_data, ensure_ascii=False)}\n\n"


class BufferCapacityError(Exception):
    pass


class ResumableBuffer:
    """一次回复的服务端权威副本（有序、带序号、可多次读取）。"""

    def __init__(self, stream_id: str, model: str = "", kind: str = "stream"):
        self.id = stream_id
        self.model = model
        self.kind = kind
        self.live_request_id: Optional[str] = None
        self.pump_started = False
        self.created_at = time.time()
        self.finished_at: Optional[float] = None
        self.last_access = self.created_at
        self.status = "running"
        self.error: Optional[str] = None
        self.events: List[str] = []
        self.payload: Optional[dict] = None
        self.status_code: int = 200
        self.fully_delivered = False
        self.delivered_at: Optional[float] = None
        self.has_model_output = False
        self.saw_midstream_error = False
        self.content_chars = 0
        self._reply_tool_text = ""
        self.reasoning_chars = 0
        self.tool_call_chunks = 0
        self.finish_reasons: set[str] = set()
        self.byte_size: int = 0
        self.readers = 0
        self.last_reader_left_at: Optional[float] = None
        self.keep_on_disconnect = False
        self.fork_on_roll = False
        self.request_key = stream_id
        self.body_key = stream_id
        self._cond = asyncio.Condition()

    async def append(self, frame: str, payload: Optional[dict] = None) -> int:
        async with self._cond:
            for choice in (payload or {}).get("choices") or []:
                if choice.get("finish_reason"):
                    self.finish_reasons.add(choice["finish_reason"])
                delta = choice.get("delta") or {}
                self.content_chars += len(delta.get("content") or "")
                self.reasoning_chars += len(delta.get("reasoning_content") or "")
                self.tool_call_chunks += bool(delta.get("tool_calls"))
            if self.content_chars or self.reasoning_chars or self.tool_call_chunks:
                self.has_model_output = True
            self.events.append(frame)
            self.byte_size += len(frame.encode("utf-8", errors="ignore"))
            self._cond.notify_all()
            return len(self.events) - 1

    async def finish(self, status: str = "done", error: Optional[str] = None,
                     payload: Optional[dict] = None, status_code: Optional[int] = None) -> None:
        async with self._cond:
            if self.status == "cancelled":
                return
            self.status = status
            self.error = error
            if payload is not None:
                self.payload = payload
                if self.kind == "json" and status == "done" and isinstance(payload, dict):
                    self.content_chars = len(_visible_text(payload, "message"))
                try:
                    self.byte_size = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
                except Exception:
                    pass
            if status_code is not None:
                self.status_code = status_code
            if status == "done" and not self.content_chars:
                if self.kind == "json" and isinstance(self.payload, dict):
                    self._reply_tool_text = _response_body_text([self.payload], "message")
                elif self.tool_call_chunks:
                    payloads = (_sse_payload(_sse_data(frame)) for frame in self.events)
                    self._reply_tool_text = _response_body_text(payloads, "delta")
                self.content_chars = len(self._reply_tool_text)
            days = _setting("reply_archive_days")
            if status in {"done", "error"} and self.content_chars and days:
                try:
                    await asyncio.to_thread(self._archive_reply, status, days)
                except (OSError, sqlite3.Error) as exc:
                    print(f"⚠️ [回复存档] {self.id} 保存失败：{type(exc).__name__}")
            self.finished_at = time.time()
            self._cond.notify_all()

    @property
    def next_seq(self) -> int:
        return len(self.events)

    @property
    def done(self) -> bool:
        return self.status != "running"

    def snapshot(self, start: int, limit: int) -> List[str]:
        start = max(0, start)
        return self.events[start:start + max(1, limit)]

    def _archive_reply(self, status: str, days: int) -> None:
        if self._reply_tool_text:
            # 取回专用的最后一段。保留已读帧的位置，切换到存档后也能从原游标继续。
            chunks = [""] * self.next_seq + [self._reply_tool_text]
        elif self.kind == "json":
            chunks = [_visible_text(self.payload, "message")]
        else:
            chunks = [self._frame_text(frame) for frame in self.events]
        reply_archive.save_reply(self.id, self.created_at, self.model, status, days, chunks)

    @staticmethod
    def _frame_text(frame: str) -> str:
        payload = _sse_payload(_sse_data(frame))
        return "" if _stream_error(payload) else _visible_text(payload, "delta")

    def visible_reply_page(self, start: int, limit: int) -> dict:
        if self._reply_tool_text:
            # 跟随读取时客户端可能已读完所有帧。只给取回接口追加正文，不改原始回放。
            end = max(start, min(start + max(1, limit), self.next_seq + 1))
            text = self._reply_tool_text if start <= self.next_seq < end else ""
        elif self.kind == "json":
            text = _visible_text(self.payload, "message") if start == 0 and self.content_chars else ""
            end = max(start, int(self.done))
        else:
            frames = self.snapshot(start, limit)
            text = "".join(self._frame_text(frame) for frame in frames)
            end = start + len(frames)
        return {
            "text": text,
            "next": end,
            "done": self.done and end >= self.next_seq + bool(self._reply_tool_text),
            "status": self.status,
            "created_at": self.created_at,
        }

    async def wait_for(self, seq: int, timeout: float) -> None:
        if timeout <= 0:
            return
        deadline = time.monotonic() + timeout
        async with self._cond:
            while len(self.events) <= seq and self.status == "running":
                remain = deadline - time.monotonic()
                if remain <= 0:
                    return
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout=remain)
                except asyncio.TimeoutError:
                    return

    async def wait_next(self, seq: int, timeout: float) -> Optional[str]:
        deadline = time.monotonic() + max(0.05, timeout)
        async with self._cond:
            while len(self.events) <= seq and self.status == "running":
                remain = deadline - time.monotonic()
                if remain <= 0:
                    return None
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout=remain)
                except asyncio.TimeoutError:
                    return None
            if seq < len(self.events):
                self.last_access = time.time()
                return self.events[seq]
            return None

    async def iter_from(self, seq: int = 0) -> AsyncIterator[Tuple[int, str]]:
        i = max(0, seq)
        self.readers += 1
        try:
            while True:
                async with self._cond:
                    while len(self.events) <= i and self.status == "running":
                        await self._cond.wait()
                    if len(self.events) <= i:
                        break
                    frame = self.events[i]
                self.last_access = time.time()
                yield i, frame
                i += 1
        finally:
            self.readers = max(0, self.readers - 1)
            if self.readers == 0:
                self.last_reader_left_at = time.time()

    def mark_delivered(self) -> None:
        self.fully_delivered = True
        self.delivered_at = time.time()
        self.last_access = self.delivered_at

    def meta(self) -> dict:
        return {
            "id": self.id,
            "live_request_id": self.live_request_id,
            "model": self.model,
            "kind": self.kind,
            "status": self.status,
            "error": self.error,
            "events": len(self.events),
            "bytes": self.byte_size,
            "next": len(self.events),
            "done": self.done,
            "fully_delivered": self.fully_delivered,
            "has_model_output": self.has_model_output,
            "saw_midstream_error": self.saw_midstream_error,
            "content_chars": self.content_chars,
            "reasoning_chars": self.reasoning_chars,
            "tool_call_chunks": self.tool_call_chunks,
            "readers": self.readers,
            "keep_on_disconnect": self.keep_on_disconnect,
            "fork_on_roll": self.fork_on_roll,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "age_seconds": round(time.time() - self.created_at, 1),
        }


class ResumableStore:
    """缓冲区登记处：并发安全、带 TTL 与容量上限。"""

    def __init__(self):
        self._buffers: Dict[str, ResumableBuffer] = {}
        self._lock = asyncio.Lock()
        self._pumps: Dict[str, asyncio.Task] = {}

    async def get(self, stream_id: str, *, touch: bool = True) -> Optional[ResumableBuffer]:
        async with self._lock:
            buf = self._buffers.get(stream_id)
            if buf and touch:
                buf.last_access = time.time()
            return buf

    async def create(self, stream_id: str, model: str = "", kind: str = "stream") -> ResumableBuffer:
        async with self._lock:
            self._cancel_pump_locked(stream_id)
            buf = ResumableBuffer(stream_id, model=model, kind=kind)
            self._buffers[stream_id] = buf
            await self._evict_locked()
            return buf

    async def acquire(self, request_key: str, body_key: str, model: str, kind: str,
                      *, resume: bool = False, resume_id: str = "") -> Tuple[ResumableBuffer, bool]:
        # Match a POST by request contents, but address each generation independently.
        async with self._lock:
            named = self._buffers.get(resume_id)
            if named is not None and named.body_key == body_key and named.kind == kind:
                if resume:
                    named.last_access = time.time()
                    return named, False
                request_key = named.request_key
            buf = next((item for item in reversed(self._buffers.values())
                        if item.request_key == request_key and item.kind == kind
                        and (resume or not item.fork_on_roll)), None)
            if buf is not None:
                reusable = not buf.done or (not buf.fully_delivered and buf.status == "done"
                                            and (kind == "json" or buf.has_model_output))
                if resume or reusable:
                    buf.last_access = time.time()
                    return buf, False
                # Ordinary completed replies keep the existing re-roll semantics.
                self._buffers.pop(buf.id)
            if sum(item.fork_on_roll and not item.done for item in self._buffers.values()) >= max_streams():
                raise BufferCapacityError("缓冲已被保留中的回复占满，请增加续传缓冲最大条数或等待一条结束。")
            prefix = request_key.partition("-")[0]
            buf = ResumableBuffer(f"{prefix}-{secrets.token_hex(16)}", model=model, kind=kind)
            buf.request_key = request_key
            buf.body_key = body_key
            self._buffers[buf.id] = buf
            await self._evict_locked()
            return buf, True

    def _cancel_pump_locked(self, stream_id: str) -> None:
        task = self._pumps.pop(stream_id, None)
        if task and not task.done() and task is not asyncio.current_task():
            task.cancel()

    async def drop(self, stream_id: str, *, expected: Optional[ResumableBuffer] = None) -> bool:
        async with self._lock:
            if expected is not None and self._buffers.get(stream_id) is not expected:
                return False
            self._cancel_pump_locked(stream_id)
            return self._buffers.pop(stream_id, None) is not None

    async def keep_live_request(self, req_id: str, *, fork_on_roll: bool = False) -> Optional[str]:
        async with self._lock:
            for buf in self._buffers.values():
                if buf.live_request_id == req_id and not buf.done:
                    buf.keep_on_disconnect = True
                    if fork_on_roll:
                        buf.fork_on_roll = True
                    return buf.id
        return None

    async def abandon_unread(self, buf: ResumableBuffer, *, disconnected_at: Optional[float] = None) -> bool:
        async with self._lock:
            if (self._buffers.get(buf.id) is not buf or buf.keep_on_disconnect or buf.readers > 0
                    or buf.done or buf.has_model_output):
                return False
            if disconnected_at is not None and buf.last_reader_left_at != disconnected_at:
                return False
            self._cancel_pump_locked(buf.id)
            self._buffers.pop(buf.id)
            return True

    async def cancel_live_request(self, req_id: str) -> bool:
        async with self._lock:
            buf = next((buf for buf in self._buffers.values() if buf.live_request_id == req_id), None)
            if buf is None:
                return False
            await buf.finish("cancelled", error="控制台已中止请求", status_code=499)
            self._buffers.pop(buf.id)
            # An unstarted stream still needs to enter the upstream generator's cancellation cleanup.
            if buf.pump_started:
                self._cancel_pump_locked(buf.id)
            return True

    async def list_meta(self) -> List[dict]:
        async with self._lock:
            return [b.meta() for b in sorted(self._buffers.values(),
                                             key=lambda x: x.created_at, reverse=True)]

    def register_pump(self, stream_id: str, task: asyncio.Task) -> None:
        self._pumps[stream_id] = task

        def _cleanup_done(done_task: asyncio.Task, sid: str = stream_id) -> None:
            # 仅当当前注册表中的任务仍是自己时才移除，防止新请求覆盖同 stream_id 后被旧任务的回调误删！
            if self._pumps.get(sid) is done_task:
                self._pumps.pop(sid, None)

        task.add_done_callback(_cleanup_done)

    def cancel_all_pumps(self) -> None:
        for task in list(self._pumps.values()):
            if not task.done():
                task.cancel()
        self._pumps.clear()

    async def _evict_locked(self) -> None:
        limit = max_streams()
        max_total_bytes = 64 * 1024 * 1024  # 64MB 全局内存软顶保护（防超大图生图 base64 驻留撑爆容器）
        total_bytes = sum(b.byte_size for b in self._buffers.values())
        if len(self._buffers) <= limit and total_bytes <= max_total_bytes:
            return
        # 优先淘汰「客户端已完整签收 (fully_delivered)」的已完成缓冲，其次再淘汰尚未签收的旧已完成缓冲
        finished = sorted(
            (b for b in self._buffers.values() if b.done and b.readers == 0),
            key=lambda x: (0 if x.fully_delivered else 1, x.finished_at or x.created_at),
        )
        for buf in finished:
            if len(self._buffers) <= limit and total_bytes <= max_total_bytes:
                return
            self._cancel_pump_locked(buf.id)
            removed_buf = self._buffers.pop(buf.id, None)
            if removed_buf is not None:
                total_bytes -= removed_buf.byte_size
        while len(self._buffers) > limit:
            eligible = (buf for buf in self._buffers.values() if not buf.fork_on_roll)
            oldest = min(eligible, key=lambda x: x.created_at, default=None)
            if oldest is None:
                break
            self._cancel_pump_locked(oldest.id)
            self._buffers.pop(oldest.id, None)

    async def sweep(self) -> int:
        ttl = ttl_seconds()
        active_minutes = app_state.get_generation_timing("resumable_active_timeout_minutes")
        active_timeout = active_minutes * 60 if active_minutes else max(ttl * 4, 1800)
        delivered_ttl = min(ttl, app_state.get_generation_timing("resumable_delivered_ttl_seconds"))
        early_error_ttl = min(ttl, app_state.get_generation_timing("resumable_early_error_ttl_seconds"))
        now = time.time()
        removed = 0
        async with self._lock:
            for sid, buf in list(self._buffers.items()):
                if buf.readers > 0:
                    continue
                ref = buf.finished_at or buf.last_access
                if buf.status == "error" and not buf.saw_midstream_error and (now - ref) > early_error_ttl:
                    self._cancel_pump_locked(sid)
                    self._buffers.pop(sid, None)
                    removed += 1
                elif buf.done and buf.fully_delivered and not buf.fork_on_roll and (now - (buf.delivered_at or ref)) > delivered_ttl:
                    self._cancel_pump_locked(sid)
                    self._buffers.pop(sid, None)
                    removed += 1
                elif buf.done and (now - ref) > ttl:
                    self._cancel_pump_locked(sid)
                    self._buffers.pop(sid, None)
                    removed += 1
                elif not buf.done and (now - buf.created_at) > active_timeout:
                    self._cancel_pump_locked(sid)
                    self._buffers.pop(sid, None)
                    removed += 1
            await self._evict_locked()
        if removed:
            print(f"🧹 [续传缓冲] 已清理 {removed} 个过期或已签收的响应缓冲。")
        return removed

    async def sweeper_loop(self, interval: float = 60.0) -> None:
        while True:
            try:
                await asyncio.sleep(interval)
                await self.sweep()
                await asyncio.to_thread(reply_archive.prune)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                print(f"⚠️ [续传缓冲] 清理任务异常（已忽略）：{type(e).__name__} - {e}")


resumable_store = ResumableStore()


class DetachedRequest:
    """带智能断连感知的请求包装器。"""

    def __init__(self, request: Any, buf: Optional[ResumableBuffer] = None):
        self._request = request
        self._buf = buf

    def bind_live_request(self, req_id: str) -> Optional[str]:
        if self._buf is not None:
            self._buf.live_request_id = req_id
            return self._buf.id
        return None

    async def is_disconnected(self) -> bool:
        if self._buf is not None:
            return self._buf.done
        try:
            return await self._request.is_disconnected()
        except Exception:
            return False

    def __getattr__(self, item):
        return getattr(self._request, item)


def _as_text(chunk: Any) -> str:
    if isinstance(chunk, bytes):
        return chunk.decode("utf-8", errors="replace")
    return str(chunk)


def frame_with_id(seq: int, frame: str) -> str:
    if frame.startswith("data:"):
        return f"id: {seq}\n{frame}"
    return frame


async def pump_stream(buf: ResumableBuffer, body_iterator: AsyncIterator[Any]) -> None:
    buf.pump_started = True
    error_message = None
    saw_done = False

    async def append_error(message: str, code: str) -> None:
        err = {"error": {"message": message[:2000], "type": "upstream_error", "code": code}}
        await buf.append(frame_with_id(buf.next_seq, f"data: {json.dumps(err, ensure_ascii=False)}\n\n"))

    try:
        try:
            async for chunk in body_iterator:
                text = _as_text(chunk)
                if buf.status == "cancelled":
                    continue
                data = _sse_data(text).strip()
                if data == "[DONE]":
                    saw_done = True
                if saw_done or not data:
                    continue
                payload = _sse_payload(data)
                if payload.get("id") == "chatcmpl-keepalive":
                    continue
                frame_error = _stream_error(payload)
                error_message = error_message or frame_error
                await buf.append(frame_with_id(buf.next_seq, text), payload=None if frame_error else payload)

            if buf.status == "cancelled":
                return
            if not saw_done and error_message is None:
                error_message = "上游流在结束标记前关闭，回复可能不完整。"
                await append_error(error_message, "incomplete_stream")
            if error_message is None and not buf.content_chars and not buf.tool_call_chunks:
                error_message = (
                    "上游只返回了思考内容，没有回复正文。"
                    if buf.reasoning_chars else "上游未返回回复正文或工具调用。"
                )
                if "length" in buf.finish_reasons:
                    error_message += "结束原因为 length：生成正文前已达到输出上限，请检查思考强度和输出预算。"
                await append_error(error_message, "empty_response")
        except asyncio.CancelledError:
            await buf.finish("error", error="上游读取任务已取消。")
            raise
        except Exception as exc:
            error_message = f"{type(exc).__name__} - {exc}"
            await append_error(error_message, "upstream_error")
        buf.saw_midstream_error = bool(error_message and buf.has_model_output)
        await buf.append(frame_with_id(buf.next_seq, DONE_FRAME))
        await buf.finish("error" if error_message else "done", error=error_message)
        if error_message and not buf.has_model_output:
            await resumable_store.drop(buf.id, expected=buf)
    finally:
        aclose = getattr(body_iterator, "aclose", None)
        if aclose:
            try:
                await aclose()
            except Exception:
                pass


async def _cancel_if_abandoned(buf: ResumableBuffer, disconnected_at: float) -> None:
    try:
        await asyncio.sleep(app_state.get_generation_timing("resumable_disconnect_grace_seconds"))
        if await resumable_store.abandon_unread(buf, disconnected_at=disconnected_at):
            print(f"🛑 [客户端取消] {buf.id} 前端已断开且尚未产出内容，终止后台上游请求与重试。")
    except asyncio.CancelledError:
        pass
    except Exception:
        pass


async def sse_from_buffer(
    buf: ResumableBuffer,
    start_seq: int = 0,
    fastapi_request: Optional[Any] = None,
    *,
    heartbeat_interval: Optional[float] = None,
) -> AsyncIterator[str]:
    if start_seq > 0:
        print(f"↩️ [续传] {buf.id} 从事件 #{start_seq} 续传（缓冲区已有 {buf.next_seq} 个事件）。")
    delivered_done = False
    i = max(0, start_seq)
    buf.readers += 1
    try:
        yield KEEP_ALIVE_FRAME
        while True:
            fake_on = bool(_setting("fake_streaming"))
            try:
                raw_interval = float(_setting("fake_streaming_interval") or 1.0)
            except (TypeError, ValueError):
                raw_interval = 1.0
            hb_interval = heartbeat_interval if heartbeat_interval is not None else (
                max(0.5, raw_interval) if fake_on else 3.0
            )

            frame = await buf.wait_next(i, timeout=hb_interval)
            if buf.status == "cancelled":
                yield DONE_FRAME
                break
            if frame is not None:
                yield frame
                if _sse_data(frame).strip() == "[DONE]":
                    delivered_done = True
                i += 1
                continue

            if buf.done and i >= buf.next_seq:
                break

            if fastapi_request is not None:
                try:
                    if await fastapi_request.is_disconnected():
                        break
                except Exception:
                    pass

            if fake_on:
                yield make_keepalive_sse(buf.model)
            else:
                yield KEEP_ALIVE_FRAME
    finally:
        buf.readers = max(0, buf.readers - 1)
        if buf.readers == 0:
            buf.last_reader_left_at = time.time()
            if not buf.done and not buf.has_model_output and not buf.keep_on_disconnect:
                asyncio.create_task(_cancel_if_abandoned(buf, buf.last_reader_left_at))

    if delivered_done and buf.status == "done":
        buf.mark_delivered()
