"""Offline regression tests: no Google calls or real credentials required."""
import asyncio
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
os.environ.setdefault("STATE_DIR", str(ROOT / "test-state"))

import api_helpers
from fastapi import Request
from models import OpenAIRequest
from resumable import (DONE_FRAME, ResumableBuffer, pump_stream, sse_from_buffer)
from routes.chat_api import _resume_start_seq


def event(delta=None, **extra):
    payload = {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": None}]}
    payload.update(extra)
    return "data: " + json.dumps(payload) + "\n\n"


async def frames(*items):
    for item in items:
        yield item


def request(headers=(), query=b""):
    return Request({"type": "http", "headers": headers, "query_string": query})


class BufferTests(unittest.IsolatedAsyncioTestCase):
    async def test_console_recovers_one_stream_without_acknowledging_or_switching_replies(self):
        import httpx
        from fastapi import FastAPI
        from resumable import ResumableStore
        from routes import admin_api as admin

        app = FastAPI()
        app.include_router(admin.router)
        store = ResumableStore()
        target = await store.create("req-target", model="gemini-test")
        target.live_request_id = "first"
        await store.create("req-other", model="gemini-test")
        await store.create("req-json", kind="json")
        await target.append(event({"content": "already sent"}))
        await target.append(event({"reasoning_content": "private thinking"}))
        token = admin._issue_session()
        transport = httpx.ASGITransport(app=app)
        last_access = target.last_access
        try:
            with patch.object(admin, "resumable_store", store), patch.object(
                admin.live_tracker, "snapshot", return_value=[{"req_id": "first"}, {"req_id": "second"}]
            ):
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    self.assertEqual((await client.get("/api/reply-buffers/req-target")).status_code, 401)
                    client.cookies.set(admin.AUTH_COOKIE, token)
                    listing = (await client.get("/api/reply-buffers")).json()["buffers"]
                    self.assertEqual({buf["id"] for buf in listing}, {"req-target", "req-other", "req-json"})
                    live = (await client.get("/api/live")).json()["active"]
                    self.assertEqual(live[0]["reply_buffer"]["id"], "req-target")
                    self.assertNotIn("reply_buffer", live[1])

                    url = "/api/reply-buffers/req-target"
                    first = (await client.get(url)).json()
                    self.assertEqual((first["text"], first["next"], first["done"]), ("already sent", 2, False))
                    pending = asyncio.create_task(client.get(url, params={"start": 2, "wait": 1}))
                    await asyncio.sleep(0)
                    await target.append(event({"content": " plus new text"}))
                    await target.finish()
                    last = (await pending).json()
                    self.assertEqual((last["text"], last["done"]), (" plus new text", True))
                    self.assertFalse(target.fully_delivered)
                    self.assertEqual(target.last_access, last_access)

                    await store.create("req-target")
                    stale = await client.get(url, params={"created_at": first["created_at"], "start": 3})
                    self.assertEqual(stale.status_code, 409)
                    await store.drop("req-target")
                    self.assertEqual((await client.get(url)).status_code, 404)
        finally:
            admin._revoke_session(token)

    async def test_archive_after_restart_preserves_rolls_offsets_and_only_visible_text(self):
        import tempfile
        import time
        import reply_archive
        from fastapi import HTTPException
        from resumable import ResumableStore
        from routes import admin_api as admin

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            reply_archive, "ARCHIVE_PATH", Path(tmp) / "replies.db"
        ), patch("resumable._setting", return_value=7):
            first = ResumableBuffer("same", "test-model")
            await pump_stream(first, frames(event({"content": "甲"}), event({"reasoning_content": "私密"}),
                                            event({"content": "乙"}), DONE_FRAME))
            second = ResumableBuffer("same", "test-model", kind="json")
            await second.finish(payload={"choices": [{"message": {"content": "新回复"}}]})
            partial = ResumableBuffer("partial", "test-model")
            await pump_stream(partial, frames(event({"content": "保留这段"})))
            aborted = ResumableBuffer("aborted")
            await aborted.append(event({"content": "丢弃"}), {"choices": [{"delta": {"content": "丢弃"}}]})
            await aborted.finish("cancelled")
            with patch("resumable._setting", return_value=0):
                off = ResumableBuffer("off", kind="json")
                await off.finish(payload={"choices": [{"message": {"content": "关闭存档"}}]})
            with patch.object(admin, "resumable_store", ResumableStore()):
                listing = json.loads((await admin.get_reply_buffers_api(True)).body)["buffers"]
                self.assertEqual(len(listing), 3)
                self.assertTrue(all(item["archived"] for item in listing))
                for sid, stamp, start, expected in (
                    ("same", None, 0, "新回复"), ("same", first.created_at, 0, "甲乙"),
                    ("same", first.created_at, 1, "乙"), ("partial", None, 0, "保留这段"),
                ):
                    page = json.loads((await admin.get_reply_buffer_api(sid, start, 0, stamp, True)).body)
                    self.assertEqual(page["text"], expected)
                    self.assertTrue(page["done"])
                    self.assertEqual(page["status"], "error" if sid == "partial" else "done")
                self.assertIsNone(await admin.resumable_store.get("same"))
                with patch.object(reply_archive.time, "time", return_value=time.time() + 8 * 86400):
                    reply_archive.prune()
                    self.assertEqual(reply_archive.list_replies(), [])
                    with self.assertRaises(HTTPException) as gone:
                        await admin.get_reply_buffer_api("same", 0, 0, None, True)
                    self.assertEqual(gone.exception.status_code, 404)

    async def test_sweep_honors_independent_active_delivered_and_error_retention(self):
        import time
        from resumable import ResumableStore

        store = ResumableStore()
        now = time.time()
        orphan = await store.create("orphan")
        connected = await store.create("connected")
        delivered = await store.create("delivered")
        early_error = await store.create("early-error")
        orphan.created_at = connected.created_at = now - 120
        connected.readers = 1
        await delivered.finish()
        delivered.mark_delivered()
        await early_error.finish("error", "offline")
        delivered.delivered_at = early_error.finished_at = now - 10
        timings = {"resumable_active_timeout_minutes": 1, "resumable_delivered_ttl_seconds": 5,
                   "resumable_early_error_ttl_seconds": 20}
        with patch.object(api_helpers.app_state, "get_generation_timing", side_effect=timings.__getitem__):
            self.assertEqual(await store.sweep(), 2)
        self.assertIsNone(await store.get("orphan"))
        self.assertIsNone(await store.get("delivered"))
        self.assertIs(await store.get("connected"), connected)
        self.assertIs(await store.get("early-error"), early_error)

    async def test_idle_stream_sends_initial_and_periodic_heartbeats(self):
        buf = ResumableBuffer("idle")
        reader = sse_from_buffer(buf, heartbeat_interval=0.01)
        try:
            self.assertTrue((await asyncio.wait_for(anext(reader), 0.2)).startswith(":"))
            self.assertTrue((await asyncio.wait_for(anext(reader), 0.2)).startswith(":"))
            self.assertEqual(buf.events, [])
        finally:
            await reader.aclose()
        self.assertEqual(buf.readers, 0)

    async def test_disconnect_keeps_background_generation_for_replay(self):
        gate = asyncio.Event()
        async def upstream():
            await gate.wait()
            yield event({"content": "saved"})
            yield DONE_FRAME
        buf = ResumableBuffer("disconnect")
        task = asyncio.create_task(pump_stream(buf, upstream()))
        reader = sse_from_buffer(buf, heartbeat_interval=0.01)
        await anext(reader)
        waiting = asyncio.create_task(anext(reader))
        await asyncio.sleep(0)
        waiting.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiting
        self.assertFalse(task.cancelled())
        gate.set()
        await task
        replay = "".join([x async for x in sse_from_buffer(buf)])
        self.assertIn("saved", replay)
        self.assertTrue(buf.fully_delivered)

    async def test_console_stop_discards_stream_but_network_disconnect_can_replay(self):
        from fastapi.responses import StreamingResponse
        from live_tracker import LiveRequestTracker
        from resumable import ResumableStore
        from routes import admin_api as admin, chat_api as chat

        store = ResumableStore()
        tracker = LiveRequestTracker()
        old_closed = asyncio.Event()
        request_ids = []
        completion = OpenAIRequest(model="gemini-4-carbon", stream=True, messages=[])

        async def upstream(_, detached):
            req_id = tracker.start(model=completion.model)
            request_ids.append(req_id)
            detached.bind_live_request(req_id)
            first = len(request_ids) == 1

            async def body():
                try:
                    yield event({"content": "old reply" if first else "new reply"})
                    if first:
                        await asyncio.Future()
                    yield DONE_FRAME
                finally:
                    tracker.finish(req_id)
                    if first:
                        old_closed.set()

            return StreamingResponse(body())

        with patch.object(chat, "_call_upstream", side_effect=upstream), \
             patch.object(chat, "resumable_store", store), \
             patch.object(admin, "resumable_store", store), \
             patch.object(admin, "live_tracker", tracker):
            first = await chat._resumable_stream(request(), completion, "offline-test")
            stream_id = first.headers["x-resume-id"]
            reader = first.body_iterator
            await anext(reader)
            self.assertIn("old reply", await asyncio.wait_for(anext(reader), 1))
            await reader.aclose()

            resumed = await chat._resumable_stream(request(), completion, "offline-test")
            self.assertEqual(resumed.headers["x-resumable-replay"], "1")
            reader = resumed.body_iterator
            await anext(reader)
            self.assertIn("old reply", await asyncio.wait_for(anext(reader), 1))
            self.assertEqual(len(request_ids), 1)

            await admin.keep_live_request_api(request_ids[0], _auth=True)
            stop = await admin.abort_live_request_api(request_ids[0], _auth=True)
            self.assertEqual(stop.status_code, 200)
            self.assertIsNone(await store.get(stream_id))
            self.assertEqual(await asyncio.wait_for(anext(reader), 1), DONE_FRAME)
            await reader.aclose()

            reroll = await chat._resumable_stream(request(), completion, "offline-test")
            self.assertNotEqual(reroll.headers["x-resume-id"], stream_id)
            self.assertNotIn("x-resumable-replay", reroll.headers)
            self.assertEqual(len(request_ids), 2)
            await asyncio.wait_for(old_closed.wait(), 1)
            self.assertIn("new reply", "".join([chunk async for chunk in reroll.body_iterator]))

    async def test_identical_roll_keeps_old_stream_and_follows_new_stream_by_its_own_id(self):
        import httpx
        from fastapi import FastAPI
        from fastapi.responses import StreamingResponse
        import tempfile
        import resumable
        import reply_archive
        from routes import admin_api as admin, chat_api as chat

        gates = [asyncio.Event(), asyncio.Event()]
        calls = []
        store = resumable.ResumableStore()
        completion = OpenAIRequest(model="example", stream=True, messages=[])
        async def upstream(_, detached):
            number = len(calls)
            calls.append(number)
            detached.bind_live_request(str(number))
            async def generate():
                yield event({"content": str(number)})
                await gates[number].wait()
                yield event({"content": " finished"})
                yield DONE_FRAME
            return StreamingResponse(generate())

        app = FastAPI()
        app.include_router(admin.router)
        token = admin._issue_session()
        self.addCleanup(admin._revoke_session, token)
        with tempfile.TemporaryDirectory() as tmp, patch.object(reply_archive, "ARCHIVE_PATH", Path(tmp) / "replies.db"), \
             patch.dict(resumable.app_config.DEFAULT_SETTINGS, reply_archive_days=7), \
             patch.object(chat, "_call_upstream", side_effect=upstream), \
             patch.object(chat, "resumable_store", store), patch.object(admin, "resumable_store", store):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                old = await chat._resumable_stream(request(), completion, "client")
                old_id = old.headers["x-resume-id"]
                await anext(old.body_iterator)
                await anext(old.body_iterator)
                url = "/api/live/0/keep-and-fork"
                self.assertEqual((await client.post(url)).status_code, 401)
                client.cookies.set(admin.AUTH_COOKIE, token)
                for _ in range(2):
                    self.assertEqual((await client.post(url)).json()["id"], old_id)
                await old.body_iterator.aclose()

                cursor = request([(b"x-resume-id", old_id.encode())], query=b"resume_from=0")
                explicit = await chat._resumable_stream(cursor, completion, "client")
                self.assertEqual(explicit.headers["x-resume-id"], old_id)
                new, duplicate = await asyncio.gather(*(
                    chat._resumable_stream(request(), completion, "client") for _ in range(2)))
                new_id = new.headers["x-resume-id"]
                self.assertNotEqual(new_id, old_id)
                self.assertEqual(duplicate.headers["x-resume-id"], new_id)
                self.assertEqual(calls, [0, 1])
                self.assertFalse((await store.get(old_id)).done)
                self.assertFalse((await store.get(new_id)).done)
                # A stale double-click on the old card cannot fork the newer one.
                self.assertTrue((await client.post(url)).is_success)
                again = await chat._resumable_stream(request(), completion, "client")
                self.assertEqual(again.headers["x-resume-id"], new_id)
                for n, sid in ((1, new_id), (0, old_id)):
                    buf = await store.get(sid)
                    gates[n].set()
                    await buf.wait_for(100, 2)
                    self.assertTrue(buf.done)
                    if n == 1:
                        self.assertFalse((await store.get(old_id)).done)
                    endpoint = "/api/reply-buffers/" + sid
                    self.assertEqual((await client.get(endpoint)).json()["text"], f"{n} finished")
                    await store.drop(sid, expected=buf)
                    recovered = (await client.get(endpoint)).json()
                    self.assertTrue(recovered["archived"])
                    self.assertEqual(recovered["text"], f"{n} finished")
                self.assertEqual((await client.post(url)).status_code, 409)

    async def test_fork_capacity_and_abort_do_not_cancel_the_kept_reply(self):
        from resumable import BufferCapacityError, ResumableStore

        store = ResumableStore()
        old, _ = await store.acquire("req-fingerprint", "req-fingerprint", "model", "stream")
        old.live_request_id = "old"
        await store.keep_live_request("old", fork_on_roll=True)
        with patch("resumable.max_streams", return_value=1), self.assertRaises(BufferCapacityError):
            await store.acquire("req-fingerprint", "req-fingerprint", "model", "stream")
        new, fresh = await store.acquire("cid-echoed", "req-fingerprint", "model", "stream", resume_id=old.id)
        self.assertTrue(fresh)
        self.assertNotEqual(old.id, new.id)
        replay, fresh = await store.acquire("req-fingerprint", "req-fingerprint", "model", "stream")
        self.assertFalse(fresh)
        self.assertIs(replay, new)
        new.live_request_id = "new"
        self.assertTrue(await store.cancel_live_request("new"))
        self.assertIsNone(await store.get(new.id))
        self.assertIs(await store.get(old.id), old)
        self.assertFalse(old.done)

    async def test_unary_kept_before_first_word_runs_alongside_identical_new_roll(self):
        from fastapi.responses import JSONResponse
        from resumable import ResumableStore
        from routes import admin_api as admin, chat_api as chat

        store = ResumableStore()
        bound = [asyncio.Event(), asyncio.Event()]
        release = [asyncio.Event(), asyncio.Event()]
        ids = []
        async def upstream(_, detached):
            index = len(ids)
            ids.append(detached.bind_live_request(f"request-{index}"))
            bound[index].set()
            await release[index].wait()
            return JSONResponse({"choices": [{"message": {"content": f"reply {index}"}}]})

        completion = OpenAIRequest(model="example", stream=False, messages=[])
        async def disconnected():
            return True
        away = SimpleNamespace(headers={}, is_disconnected=disconnected)
        with patch.object(chat, "_call_upstream", side_effect=upstream), \
             patch.object(chat, "resumable_store", store), patch.object(admin, "resumable_store", store):
            first = asyncio.create_task(chat._resumable_json(away, completion, "fixture"))
            await asyncio.wait_for(bound[0].wait(), 2)
            await admin.keep_and_fork_api("request-0", True)
            self.assertEqual((await asyncio.wait_for(first, 2)).status_code, 499)
            second = asyncio.create_task(chat._resumable_json(away, completion, "fixture"))
            await asyncio.wait_for(bound[1].wait(), 2)
            self.assertNotEqual(*ids)
            release[1].set()
            self.assertEqual((await asyncio.wait_for(second, 2)).status_code, 200)
            self.assertFalse((await store.get(ids[0])).done)
            release[0].set()
            for index, sid in enumerate(ids):
                page = await admin.get_reply_buffer_api(sid, 0, 2, None, True)
                self.assertEqual(json.loads(page.body)["text"], f"reply {index}")

    async def test_console_keep_running_retains_only_the_selected_stream_before_first_output(self):
        from fastapi.responses import StreamingResponse
        import resumable
        from routes import admin_api as admin, chat_api as chat

        store = resumable.ResumableStore()
        release = asyncio.Event()
        discarded = asyncio.Event()
        completion = OpenAIRequest(model="gemini-4-carbon", stream=True, messages=[])

        async def upstream(_, detached):
            req_id = detached.headers["x-request-id"]
            detached.bind_live_request(req_id)

            async def body():
                try:
                    await release.wait()
                    yield event({"content": "background reply"})
                    yield DONE_FRAME
                finally:
                    if req_id == "ordinary":
                        discarded.set()

            return StreamingResponse(body())

        with patch.object(chat, "_call_upstream", side_effect=upstream), \
             patch.object(chat, "resumable_store", store), \
             patch.object(resumable, "resumable_store", store), \
             patch.object(admin, "resumable_store", store), \
             patch.object(resumable.app_state, "get_generation_timing", return_value=0):
            kept = await chat._resumable_stream(request([(b"x-request-id", b"keep")]), completion, "offline")
            other = await chat._resumable_stream(request([(b"x-request-id", b"ordinary")]), completion, "offline")
            keep_id = kept.headers["x-resume-id"]
            for response in (kept, other):
                await anext(response.body_iterator)
                await response.body_iterator.aclose()
            self.assertEqual(await admin.keep_live_request_api("keep", _auth=True), {"id": keep_id})
            await asyncio.wait_for(discarded.wait(), 1)
            self.assertIsNone(await store.get(other.headers["x-resume-id"]))
            buf = await store.get(keep_id)
            self.assertFalse(buf.done)
            self.assertEqual(buf.readers, 0)
            release.set()
            await buf.wait_for(10, 1)
            self.assertEqual(buf.visible_reply_page(0, 500)["text"], "background reply")
            self.assertFalse(buf.fully_delivered)

    async def test_console_keep_running_preserves_unary_reply_after_client_disconnect(self):
        from fastapi.responses import JSONResponse
        from resumable import ResumableStore
        from routes import admin_api as admin, chat_api as chat

        store = ResumableStore()
        bound = asyncio.Event()
        release = asyncio.Event()
        completion = OpenAIRequest(model="gemini-4-carbon", stream=False, messages=[])

        async def disconnected():
            return True

        async def upstream(_, detached):
            detached.bind_live_request("keep-unary")
            bound.set()
            await release.wait()
            self.assertFalse(await detached.is_disconnected())
            return JSONResponse({"choices": [{"message": {"content": "unary reply", "reasoning_content": "hidden"}}]})

        with patch.object(chat, "_call_upstream", side_effect=upstream), \
             patch.object(chat, "_json_wait_seconds", return_value=5), \
             patch.object(chat, "resumable_store", store), patch.object(admin, "resumable_store", store):
            client = SimpleNamespace(headers={}, is_disconnected=disconnected)
            waiter = asyncio.create_task(chat._resumable_json(client, completion, "offline"))
            await asyncio.wait_for(bound.wait(), 1)
            result = await admin.keep_live_request_api("keep-unary", _auth=True)
            self.assertEqual((await asyncio.wait_for(waiter, 2)).status_code, 499)
            buf = await store.get(result["id"])
            self.assertFalse(buf.done)
            release.set()
            page = await admin.get_reply_buffer_api(buf.id, start=0, wait=1, _auth=True)
            self.assertEqual(json.loads(page.body)["text"], "unary reply")
            self.assertEqual(buf.content_chars, len("unary reply"))
            self.assertFalse(buf.fully_delivered)

    async def test_console_stop_aborts_unary_waiters_without_dropping_reroll(self):
        from fastapi.responses import JSONResponse
        from live_tracker import LiveRequestTracker
        from resumable import ResumableStore
        from routes import admin_api as admin, chat_api as chat

        store = ResumableStore()
        tracker = LiveRequestTracker()
        started = asyncio.Event()
        request_ids = []
        completion = OpenAIRequest(model="gemini-4-carbon", stream=False, messages=[])

        async def upstream(_, detached):
            req_id = tracker.start(model=completion.model, is_stream=False)
            request_ids.append(req_id)
            detached.bind_live_request(req_id)
            try:
                if len(request_ids) == 1:
                    started.set()
                    await asyncio.Future()
                return JSONResponse(content={"reply": "new reply"})
            finally:
                tracker.finish(req_id)

        with patch.object(chat, "_call_upstream", side_effect=upstream), \
             patch.object(chat, "_json_wait_seconds", return_value=5), \
             patch.object(chat, "resumable_store", store), \
             patch.object(admin, "resumable_store", store), \
             patch.object(admin, "live_tracker", tracker):
            old = asyncio.create_task(chat._resumable_json(request(), completion, "offline-test"))
            await asyncio.wait_for(started.wait(), 1)
            stop = await admin.abort_live_request_api(request_ids[0], _auth=True)
            self.assertEqual(stop.status_code, 200)
            new = await chat._resumable_json(request(), completion, "offline-test")
            self.assertEqual((await asyncio.wait_for(old, 1)).status_code, 499)
            self.assertEqual(new.status_code, 200)
            self.assertEqual(json.loads(new.body), {"reply": "new reply"})
            self.assertEqual(len(request_ids), 2)

    async def test_error_frame_is_not_reported_as_success(self):
        buf = ResumableBuffer("error")
        await pump_stream(buf, frames('data: {"error":{"message":"upstream down"}}\n\n', DONE_FRAME))
        self.assertEqual(buf.status, "error")
        self.assertIn("upstream down", buf.error)

    async def test_eof_without_done_is_incomplete(self):
        buf = ResumableBuffer("incomplete")
        await pump_stream(buf, frames(event({"content": "partial"})))
        self.assertEqual(buf.status, "error")
        self.assertIn("incomplete_stream", "".join(buf.events))

    async def test_reasoning_only_produces_explicit_error(self):
        buf = ResumableBuffer("reasoning")
        await pump_stream(buf, frames(event({"reasoning_content": "thought"}), DONE_FRAME))
        self.assertEqual(buf.status, "error")
        self.assertEqual(buf.meta()["content_chars"], 0)
        self.assertEqual(buf.meta()["reasoning_chars"], 7)
        self.assertIn("empty_response", "".join(buf.events))

    async def test_reasoning_length_limit_has_actionable_error(self):
        buf = ResumableBuffer("length")
        final = event(choices=[{"delta": {}, "finish_reason": "length"}])
        await pump_stream(buf, frames(event({"reasoning_content": "thinking"}), final, DONE_FRAME))
        self.assertEqual(buf.status, "error")
        self.assertIn("length", buf.error)

    async def test_midstream_exception_is_saved_as_error(self):
        async def broken():
            yield event({"content": "partial"})
            raise RuntimeError("broken transport")
        buf = ResumableBuffer("exception")
        await pump_stream(buf, broken())
        self.assertEqual(buf.status, "error")
        self.assertIn("broken transport", buf.error)
        self.assertIn("[DONE]", buf.events[-1])

    async def test_tool_call_is_a_valid_response_without_text(self):
        buf = ResumableBuffer("tool")
        await pump_stream(buf, frames(event({"tool_calls": [{"index": 0, "function": {"name": "foo"}}]}), DONE_FRAME))
        self.assertEqual(buf.status, "done")

    async def test_response_body_recovery_preserves_wire_replay_and_archive_cursor(self):
        import tempfile
        import reply_archive

        text = '正文\n"第二行" 🌙'
        call = {"id": "call-1", "type": "function", "function": {
            "name": "response_body", "arguments": json.dumps({"content": text})}}
        message = {"content": None, "tool_calls": [call], "reasoning_content": "not visible"}
        payload = {"choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}]}
        original = json.dumps(payload)
        stream = ResumableBuffer("stream")
        fake = ResumableBuffer("fake")
        unary = ResumableBuffer("unary", kind="json")
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            reply_archive, "ARCHIVE_PATH", Path(tmp) / "replies.db"
        ), patch("resumable._setting", return_value=7):
            frame = event({**message, "tool_calls": [dict(call, index=0)]})
            await pump_stream(stream, frames(frame, DONE_FRAME))
            await pump_stream(fake, api_helpers._chunk_openai_response_dict_for_sse(payload))
            await unary.finish(payload=payload)
            self.assertEqual(stream.events, ["id: 0\n" + frame, "id: 1\n" + DONE_FRAME])
            self.assertEqual(json.dumps(unary.payload), original)
            for buf in (stream, fake, unary):
                with self.subTest(kind=buf.id):
                    page = buf.visible_reply_page(0, 500)
                    self.assertEqual((page["text"], buf.content_chars), (text, len(text)))
                    self.assertTrue(page["done"])
                    self.assertEqual(buf.visible_reply_page(page["next"], 500)["text"], "")
                    saved = reply_archive.read_reply(buf.id, buf.created_at, 0)
                    self.assertEqual((saved["text"], saved["next"], saved["created_at"]),
                                     (text, page["next"], buf.created_at))
                    self.assertEqual(reply_archive.read_reply(buf.id, buf.created_at, page["next"])["text"], "")
                    # 即使刚好读到最后一个原始事件，取回游标也不能跳过正文。
                    if buf.events:
                        boundary = buf.visible_reply_page(0, buf.next_seq)
                        self.assertEqual((boundary["text"], boundary["done"]), ("", False))
                        self.assertEqual(buf.visible_reply_page(boundary["next"], 1)["text"], text)
                        self.assertEqual(reply_archive.read_reply(buf.id, buf.created_at, boundary["next"])["text"], text)

    async def test_full_response_body_with_unicode_line_separators_and_archive_disabled(self):
        text = "甲\u2028乙\u2029丙" * 10000
        call = {"index": 0, "function": {"name": "response_body",
                "arguments": json.dumps({"content": text}, ensure_ascii=False)}}
        payload = {"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}
        frame = "data: " + json.dumps(payload, ensure_ascii=False) + "\r\n\r\n"
        buf = ResumableBuffer("memory-only")
        with patch("resumable._setting", return_value=0), patch("reply_archive.save_reply") as save:
            await pump_stream(buf, frames(frame, DONE_FRAME))
            self.assertEqual(buf.visible_reply_page(0, 500)["text"], text)
            save.assert_not_called()

    async def test_follow_response_body_after_consuming_every_tool_frame(self):
        buf = ResumableBuffer("following")
        before = []

        async def upstream():
            yield event({"tool_calls": [{"index": 0, "id": "call-1", "type": "function", "function": {
                "name": "response_body", "arguments": '{"content":"first'}}]})
            yield event({"tool_calls": [{"index": 0, "function": {"arguments": ' second"}'}}]})
            before.append(buf.visible_reply_page(0, 500))
            yield DONE_FRAME

        with patch("resumable._setting", return_value=0):
            await pump_stream(buf, upstream())
        self.assertFalse(before[0]["done"])
        after = buf.visible_reply_page(before[0]["next"], 500)
        self.assertTrue(after["done"])
        self.assertEqual(before[0]["text"] + after["text"], "first second")
        self.assertEqual(buf.visible_reply_page(after["next"], 500)["text"], "")

    async def test_reply_recovery_never_archives_unrelated_or_ambiguous_tool_arguments(self):
        def tool(args, name="response_body", index=0):
            return {"index": index, "type": "function", "function": {"name": name, "arguments": args}}

        args = '{"content":"private"}'
        with patch("resumable._setting", return_value=7), patch("reply_archive.save_reply") as save:
            for calls in ([tool(args, "search")], [tool('{"content":"private","other":1}')],
                          [tool(args[:-1])], [tool('{"content":42}')],
                          [tool(args), tool(args, index=1)]):
                with self.subTest(calls=calls):
                    buf = ResumableBuffer("other")
                    await pump_stream(buf, frames(event({"tool_calls": calls}), DONE_FRAME))
                    self.assertEqual(buf.visible_reply_page(0, 500)["text"], "")
                    self.assertEqual(buf.content_chars, 0)
            incomplete = ResumableBuffer("interrupted")
            await pump_stream(incomplete, frames(event({"tool_calls": [tool(args)]})))
            self.assertEqual(incomplete.status, "error")
            self.assertEqual(incomplete.visible_reply_page(0, 500)["text"], "")
            changed = ResumableBuffer("changed-id")
            await pump_stream(changed, frames(event({"tool_calls": [dict(tool(""), id="a")]}),
                                              event({"tool_calls": [dict(tool(args), id="b")]}), DONE_FRAME))
            self.assertEqual(changed.visible_reply_page(0, 500)["text"], "")
            save.assert_not_called()
            mixed = ResumableBuffer("mixed")
            await pump_stream(mixed, frames(event({"tool_calls": [tool(args)]}),
                                            event({"content": "visible"}), DONE_FRAME))
            self.assertEqual(mixed.visible_reply_page(0, 500)["text"], "visible")
            self.assertEqual("".join(save.call_args.args[-1]), "visible")

    async def test_success_metrics_and_heartbeats_do_not_consume_sequences(self):
        buf = ResumableBuffer("success")
        await pump_stream(buf, frames(": upstream heartbeat\n\n", event({"content": "hello"}), DONE_FRAME))
        self.assertEqual(buf.status, "done")
        self.assertEqual(len(buf.events), 2)
        self.assertTrue(buf.events[0].startswith("id: 0\n"))
        self.assertEqual(buf.meta()["content_chars"], 5)
        self.assertFalse(buf.fully_delivered)

    async def test_heartbeat_does_not_drop_later_content(self):
        buf = ResumableBuffer("late")
        reader = sse_from_buffer(buf, heartbeat_interval=0.01)
        await anext(reader)
        await anext(reader)
        await pump_stream(buf, frames(event({"content": "later"}), DONE_FRAME))
        remaining = "".join([x async for x in reader])
        self.assertIn("later", remaining)
        self.assertIn("[DONE]", remaining)
        self.assertTrue(buf.fully_delivered)


class CursorTests(unittest.TestCase):
    def test_last_event_id_is_last_received_not_next(self):
        self.assertEqual(_resume_start_seq(request([(b"last-event-id", b"3")])), 4)

    def test_query_cursor_is_already_next(self):
        self.assertEqual(_resume_start_seq(request(query=b"resume_from=3")), 3)

    def test_invalid_header_falls_back_to_query(self):
        self.assertEqual(_resume_start_seq(request([(b"last-event-id", b"oops")], b"resume_from=2")), 2)

    def test_usage_includes_thinking_tokens(self):
        response = SimpleNamespace(usage_metadata=SimpleNamespace(prompt_token_count=27766,
                                   candidates_token_count=44619, thoughts_token_count=5381,
                                   total_token_count=77766))
        self.assertEqual(api_helpers._extract_usage(response), (27766, 50000, 77766))

    def test_argon_unary_budget_is_capped(self):
        request = OpenAIRequest(model="gemini-4-argon", messages=[], max_tokens=500000)
        config = api_helpers.create_generation_config(request)
        self.assertEqual(config["max_output_tokens"], 32768)

    def test_argon_real_stream_preserves_frontend_budget(self):
        request = OpenAIRequest(model="gemini-4-argon", messages=[], max_completion_tokens=500000, stream=True)
        with patch.object(api_helpers.app_state, "get_setting", return_value=False):
            config = api_helpers.create_generation_config(request)
        self.assertEqual(config["max_output_tokens"], 500000)

    def test_express_unary_long_decode_uses_requested_budget(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                request = OpenAIRequest(model="gemini-4-argon", messages=[], max_tokens=500000, stream=stream)
                with patch.object(api_helpers.app_state, "get_effective_settings",
                                  return_value={"express_unary_long_decode": True}), \
                     patch.object(api_helpers.app_state, "get_setting", return_value=True):
                    config = api_helpers.create_generation_config(request)
                self.assertEqual(config["max_output_tokens"], 500000)
                self.assertTrue(config["automatic_continuation"])
                self.assertNotIn("http_options", config)

    def test_unary_wait_only_extends_for_long_decode(self):
        from routes.chat_api import _json_wait_seconds

        request = OpenAIRequest(model="gemini-4-neon", messages=[], max_completion_tokens=50000)
        settings = {"express_unary_long_decode": True}
        with patch.object(api_helpers.app_state, "get_effective_settings", return_value=settings), \
             patch.object(api_helpers.app_state, "get_setting",
                          side_effect={"unary_buffer_wait_minutes": 25, "express_unary_wait_minutes": 90}.get), \
             patch.object(api_helpers.app_state, "is_web_proxy_enabled", return_value=False):
            self.assertEqual(_json_wait_seconds(request), 1500)
            self.assertEqual(_json_wait_seconds(request.model_copy(update={"max_completion_tokens": 500000})), 5400)


class TagStopTests(unittest.TestCase):
    def test_only_complete_outermost_pairs_count_and_exempt_blocks_are_ignored(self):
        from tag_stop import TagStop

        rule = TagStop.from_settings({
            "tag_stop_name": "A", "tag_stop_count": 2, "tag_stop_exempt": "skip",
        })
        self.assertIsNone(rule.cutoff("</A><sk"))
        self.assertIsNone(rule.cutoff("ip><A>ignored</A></skip><A><A>nested</A></A>"))
        self.assertIsNone(rule.cutoff('<A id="1">ignored</A><A>second</'))
        self.assertEqual(rule.cutoff("A>discard"), len("A>"))

    def test_invalid_settings_leave_the_rule_inactive(self):
        from tag_stop import TagStop

        for settings in ({}, {"tag_stop_name": "<A>"}, {"tag_stop_name": "A", "tag_stop_count": True},
                         {"tag_stop_name": "A", "tag_stop_exempt": "A"}):
            with self.subTest(settings=settings):
                self.assertIsNone(TagStop.from_settings(settings))


class SDKTests(unittest.IsolatedAsyncioTestCase):
    async def test_tavern_long_decode_resends_request_with_top_level_token(self):
        from contextlib import redirect_stdout
        from io import StringIO
        import httpx
        from google import genai
        from google.genai import errors, types
        import time
        from express_resume import StreamTrace, log_stream_request, log_stream_response, stream_express_content

        checkpoint = "-_8="
        outbound = []
        first_hop = [
            {"content": {"parts": [{"text": "fixture thought", "thought": True}]}},
            {"content": {"parts": [{"functionCall": {
                "name": "response_body",
                "partialArgs": [{"jsonPath": "$.content", "stringValue": "fixture body"}],
            }}]}},
            {"continuationToken": checkpoint, "finishReason": "CONTINUATION"},
        ]

        def capture(request):
            outbound.append((request.url, json.loads(request.content)))
            if len(outbound) == 1:
                frames = "".join(f'data: {json.dumps({"candidates": [item]})}\n\n' for item in first_hop)
                return httpx.Response(200, text=frames)
            return httpx.Response(400, json={
                "error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "fixture error"},
            })

        config = {
            "max_output_tokens": 500_000,
            "system_instruction": "fixture instruction",
            "tools": [{"function_declarations": [{
                "name": "response_body",
                "parameters_json_schema": {
                    "type": "object", "properties": {"content": {"type": "string"}}, "required": ["content"],
                },
            }]}],
            "tool_config": {"function_calling_config": {"mode": "ANY", "stream_function_call_arguments": True}},
        }
        hooks = {"request": [log_stream_request], "response": [log_stream_response]}
        output = StringIO()
        async with httpx.AsyncClient(transport=httpx.MockTransport(capture), event_hooks=hooks) as http:
            options = types.HttpOptions(api_version="v1beta1", timeout=3_600_000, httpx_async_client=http)
            client = genai.Client(vertexai=True, api_key="offline-test", http_options=options)
            with redirect_stdout(output), self.assertRaises(errors.APIError) as failure:
                async for _ in stream_express_content(
                    client.aio.models, model="gemini-4-carbon", contents="fixture prompt", config=config,
                ):
                    pass

        self.assertEqual(failure.exception.code, 400)
        self.assertEqual(len(outbound), 2)
        (first_url, request_body), (resume_url, resume_body) = outbound
        self.assertEqual(first_url, resume_url)
        self.assertEqual(resume_body.pop("continuationToken"), checkpoint)
        self.assertEqual(request_body, resume_body)
        self.assertIn("令牌位置=请求顶层 · 除令牌外与首段一致", output.getvalue())
        self.assertIn("收到首个上游正文或工具数据", output.getvalue())
        self.assertNotIn(checkpoint, output.getvalue())

        outbound.clear()
        trace = StreamTrace(time.monotonic())
        async with httpx.AsyncClient(transport=httpx.MockTransport(capture), event_hooks=hooks) as http:
            options = types.HttpOptions(api_version="v1beta1", timeout=3_600_000, httpx_async_client=http)
            client = genai.Client(vertexai=True, api_key="offline-test", http_options=options)
            with redirect_stdout(output):
                frames = [frame async for frame in stream_express_content(
                    client.aio.models, model="gemini-4-carbon", contents="fixture prompt", config=config, trace=trace,
                )]
        self.assertEqual(len(frames), 3)
        self.assertEqual(trace.rejected_resume.code, 400)
        self.assertEqual(len(outbound), 2)

    async def test_503_opening_checkpoint_retries_original_request_at_most_once(self):
        import httpx
        from google import genai
        from google.genai import errors, types
        from express_resume import stream_express_content

        checkpoint = "Y2hlY2twb2ludA=="
        for repeated_error in (False, True):
            with self.subTest(repeated_error=repeated_error):
                outbound = []

                def capture(request):
                    outbound.append((request.url, json.loads(request.content)))
                    if len(outbound) == 1:
                        candidate = {"continuationToken": checkpoint, "finishReason": "CONTINUATION"}
                    elif len(outbound) == 2 or repeated_error:
                        return httpx.Response(503, headers={"Retry-After": "0"}, json={
                            "error": {"code": 503, "status": "UNAVAILABLE", "message": "fixture unavailable"},
                        })
                    else:
                        candidate = {"content": {"parts": [{"text": "resumed"}]}, "finishReason": "STOP"}
                    return httpx.Response(200, text=f'data: {json.dumps({"candidates": [candidate]})}\n\n')

                frames = []
                async with httpx.AsyncClient(transport=httpx.MockTransport(capture)) as http:
                    options = types.HttpOptions(api_version="v1beta1", httpx_async_client=http,
                                                retry_options=types.HttpRetryOptions(attempts=1))
                    client = genai.Client(vertexai=True, api_key="offline-test", http_options=options)
                    try:
                        async for frame in stream_express_content(
                            client.aio.models, model="gemini-4-argon", contents="original prompt",
                            config={"max_output_tokens": 200000, "system_instruction": "fixture preset"},
                            retry_interval=0,
                        ):
                            frames.append(frame)
                    except errors.ServerError as error:
                        self.assertTrue(repeated_error)
                        self.assertEqual(error.code, 503)
                    else:
                        self.assertFalse(repeated_error)
                        self.assertEqual(frames[-1].candidates[0].content.parts[0].text, "resumed")
                        self.assertEqual(frames[-1].candidates[0].finish_reason, "STOP")
                self.assertEqual(len(outbound), 3)
                url, original = outbound[0]
                expected = (url, {**original, "continuationToken": checkpoint})
                self.assertEqual(outbound[1:], [expected, expected])

    def test_continuation_token_is_redacted_before_log_truncation(self):
        checkpoint = "fixture-secret-token" * 100
        sampler = api_helpers._RawSampler()
        sampler.add({"candidates": [{"continuation_token": checkpoint}, {"continuationToken": checkpoint}]})
        self.assertEqual(sampler.dump().count("<redacted>"), 2)

        self.assertNotIn("fixture-secret-token", sampler.dump())
        error = SimpleNamespace(
            code=400, status="INVALID_ARGUMENT", message="fixture error",
            details={"error": {"details": [{"continuationToken": checkpoint, "field": "generationConfig"}]}},
        )
        _, message = api_helpers.extract_upstream_error(error)
        self.assertIn("<redacted>", message)
        self.assertIn("generationConfig", message)
        self.assertNotIn("fixture-secret-token", message)

    def test_resume_retry_wait_uses_configured_interval_and_upstream_hint(self):
        import httpx
        from express_resume import _retry_delay

        self.assertEqual(_retry_delay(SimpleNamespace(), 8), 8)
        for hint, expected in (("0", 8), ("12", 12), ("301", None)):
            error = SimpleNamespace(response=httpx.Response(429, headers={"Retry-After": hint}))
            self.assertEqual(_retry_delay(error, 8), expected)

        hint = {"details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "49s"}]}
        error = SimpleNamespace(response=httpx.Response(429, headers={"Retry-After": "12"}), details=hint)
        with patch("error_utils.random.uniform", return_value=0):
            self.assertEqual([_retry_delay(SimpleNamespace(), 10, n) for n in range(6)], [10, 20, 40, 80, 120, 120])
            self.assertEqual(_retry_delay(error, 10, 2), 49)

    def test_regular_retry_after_accepts_http_date_and_ignores_invalid_hint(self):
        from datetime import datetime, timedelta, timezone
        from email.utils import format_datetime
        from error_utils import extract_retry_after_seconds

        now = datetime(2026, 12, 5, tzinfo=timezone.utc)
        retry_at = format_datetime(now + timedelta(seconds=45), usegmt=True)
        with patch("error_utils.datetime", wraps=datetime) as clock:
            clock.now.return_value = now
            error = SimpleNamespace(headers={"Retry-After": retry_at})
            self.assertEqual(extract_retry_after_seconds(error), 45)
        error = SimpleNamespace(headers={"Retry-After": "invalid"}, details={"retryDelay": "75s"})
        self.assertEqual(extract_retry_after_seconds(error), 75)

    async def test_express_wire_sends_mixed_tools_and_replays_signed_server_parts(self):
        import httpx
        from google import genai
        from google.genai import types
        from express_resume import express_wire_args
        from message_processing import ordinary_parts_from_extra, server_tool_part_metadata
        from upstreams.express_sdk import ExpressSDKUpstream

        request = OpenAIRequest(model="gemini-4-carbon-search", tool_choice="auto", messages=[
            {"role": "user", "content": "search"},
        ], tools=[
            {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}},
            {"type": "code_execution", "code_execution": {}},
        ])
        with patch.object(api_helpers.app_state, "get_effective_settings", return_value={}):
            context, error = ExpressSDKUpstream().prepare_express_context(request, disable_sandbox=True)
        self.assertIsNone(error)
        config = context["gen_config_dict"]
        part = types.Part(tool_call={"tool_type": "GOOGLE_SEARCH_WEB", "id": "search-1", "args": {"queries": ["search"]}},
                          thought_signature=b"signed")
        extra = {"extra_content": {"google": {"ordinary_parts": [server_tool_part_metadata(part)]}}}
        recovered = ordinary_parts_from_extra(extra)
        self.assertEqual(recovered, [part])
        observed = []

        def capture(request):
            observed.append(json.loads(request.content))
            return httpx.Response(200, json={"candidates": [{"finishReason": "STOP"}]})

        contents = [types.Content(role="user", parts=[types.Part(text="search")]),
                    types.Content(role="model", parts=recovered),
                    types.Content(role="user", parts=[types.Part(text="continue")])]
        async with httpx.AsyncClient(transport=httpx.MockTransport(capture)) as http:
            client = genai.Client(vertexai=True, api_key="offline-test", http_options=types.HttpOptions(
                api_version="v1beta1", httpx_async_client=http,
            ))
            await client.aio.models.generate_content(model="gemini-4-carbon", **express_wire_args(contents, config))
        payload, = observed
        self.assertTrue(payload["toolConfig"]["includeServerSideToolInvocations"])
        self.assertEqual(payload["toolConfig"]["functionCallingConfig"]["mode"], "VALIDATED")
        self.assertSetEqual({key for tool in payload["tools"] for key in tool},
                            {"functionDeclarations", "googleSearch", "codeExecution"})
        self.assertEqual(payload["contents"][1]["parts"], [part.model_dump(by_alias=True, mode="json", exclude_none=True)])

    async def test_express_sdk_sends_configured_deadline_to_google(self):
        import httpx
        from google import genai
        import upstreams.express_sdk as express

        observed = []

        def capture(request):
            observed.append((request.headers["X-Server-Timeout"], request.extensions["timeout"]["read"]))
            if request.url.path.endswith(":generateContent"):
                return httpx.Response(200, json={"candidates": [{"finishReason": "STOP"}]})
            return httpx.Response(200, text='data: {"candidates":[{"finishReason":"STOP"}]}\n\n')

        def make_client(api_key, http_options):
            return genai.Client(
                vertexai=True, api_key=api_key,
                http_options=http_options.model_copy(update={"httpx_async_client": http}),
            )

        ctx = {"base_model_name": "gemini-4-carbon", "inj_settings": {}}
        key = {"key": "offline-test"}
        upstream = express.ExpressSDKUpstream()
        async with httpx.AsyncClient(transport=httpx.MockTransport(capture)) as http:
            with patch.object(express, "create_express_genai_client", side_effect=make_client):
                for minutes in (10, 20, 45):
                    spec = upstream.build_key_call_spec(ctx, key, timeout_minutes=minutes)
                    for client in (spec["client"], spec["fallback_client_factory"]()):
                        stream = await client.aio.models.generate_content_stream(
                            model=spec["model_to_call"], contents="offline",
                        )
                        self.assertEqual(len([chunk async for chunk in stream]), 1)
                        await client.aio.models.generate_content(model=spec["model_to_call"], contents="offline")
        self.assertEqual(observed, [("600", 600.0)] * 4 + [("1200", 1200.0)] * 4 + [("2700", 2700.0)] * 4)

    @staticmethod
    def sdk_chunk(text=None, finish_reason=None):
        from google.genai import types

        if text is None:
            return types.GenerateContentResponse(
                usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=2)
            )
        return types.GenerateContentResponse(candidates=[types.Candidate(
            index=0, finish_reason=finish_reason,
            content=types.Content(role="model", parts=[types.Part(text=text)]),
        )])

    async def run_stream(self, sequences, *, output_limit=None, record_sink=None, model_settings=None,
                         timings=None, stream=True, fake_stream=False, expect_timeout_minutes=10,
                         request_fields=None, outbound=None, expect_client_builds=None, sdk_models=None,
                         retry_settings=(1, 0), key_count=1, attempted_regions=None, real_routing=False):
        import httpx
        from fastapi import FastAPI
        import routes.chat_api as chat
        import upstreams.express_sdk as express
        import resumable
        from auth import get_api_key
        from logger import CallRecorder
        import call_tracker

        class FakeModels:
            calls = 0

            async def generate_content(self, **kwargs):
                item = sequences[self.calls][0]
                self.calls += 1
                if callable(item):
                    item = await item()
                if isinstance(item, Exception):
                    raise item
                return item

            async def generate_content_stream(self, **kwargs):
                if outbound is not None:
                    outbound.append(kwargs)
                if sdk_models is not None:
                    self.calls += 1
                    return await sdk_models.generate_content_stream(**kwargs)
                items = sequences[self.calls]
                self.calls += 1

                async def generate():
                    for item in items:
                        if callable(item):
                            item = await item()
                        if isinstance(item, Exception):
                            raise item
                        yield item

                return generate()

        models = FakeModels()
        client = SimpleNamespace(aio=SimpleNamespace(models=models))
        app = FastAPI()
        app.include_router(chat.router)
        app.dependency_overrides[get_api_key] = lambda: "offline-test"
        app.state.express_key_manager = SimpleNamespace(get_ordered_express_records=lambda: [
            {"key": f"fixture-key-{index}", "project_id": "fixture-project", "index": index}
            for index in range(key_count)
        ])
        payload = {"model": "gemini-4-argon", "stream": stream,
                   "messages": [{"role": "user", "content": "test"}]}
        payload.update(request_fields or {})
        if output_limit is not None:
            payload["max_tokens"] = output_limit
        store = resumable.ResumableStore()
        recorder = record_sink if record_sink is not None else CallRecorder()
        settings = {"fake_streaming": fake_stream, "cross_channel_fallback": False, **(timings or {})}
        spec = {"client": client, "model_to_call": payload["model"], "fallback_model": None,
                "fallback_client_factory": None}
        builder = chat.express_upstream.build_key_call_spec if real_routing else None
        with patch.object(api_helpers, "get_retry_settings", return_value=retry_settings), \
             patch.object(api_helpers.app_state, "get_effective_settings", return_value=model_settings or {}), \
             patch.object(api_helpers.app_state, "get_setting", side_effect=lambda key, default=None: settings.get(key, default)), \
             patch.object(chat, "resumable_enabled", return_value=True), \
             patch.object(chat, "resumable_store", store), \
             patch.object(resumable, "resumable_store", store), \
             patch.object(call_tracker, "call_recorder", recorder), \
             patch.object(express, "create_express_genai_client", return_value=client), \
             patch.object(chat.express_upstream, "build_key_call_spec", side_effect=builder, return_value=spec) as build_spec:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as http:
                response = await http.post("/v1/chat/completions", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            [call.kwargs["timeout_minutes"] for call in build_spec.call_args_list],
            [expect_timeout_minutes] * (models.calls if expect_client_builds is None else expect_client_builds),
        )
        if attempted_regions is not None:
            attempted_regions.extend(c.args[0]["inj_settings"].get("express_location") for c in build_spec.call_args_list)
        return models.calls, response.text

    def test_fallback_regions_validate_and_normalize(self):
        from config import fallback_regions
        self.assertEqual(fallback_regions("US，us, eu"), ["us", "eu"])
        self.assertEqual(fallback_regions(""), [])
        for bad in ("us,eu,global", "../x", 42, "us/x", "x x"):
            with self.assertRaises(ValueError):
                fallback_regions(bad)

    async def test_unsupported_region_switches_and_memoizes_in_three_modes(self):
        import express_regions as er
        from google.genai.errors import ClientError
        settings = {"express_location": "global", "express_location_fallbacks": "us, eu"}
        for stream, fake in [(True, False), (False, False), (True, True)]:
            with self.subTest(stream=stream, fake=fake), patch.object(er, "_unsupported", {}):
                options = dict(stream=stream, fake_stream=fake, model_settings=settings, real_routing=True)
                attempts = []
                _, reply = await self.run_stream([
                    [ClientError(404, {"message":"Publisher Model not found"})],
                    [ClientError(400, {"message":"Invalid hostname"})],
                    [self.sdk_chunk("routed", "STOP")],
                ], **options, attempted_regions=attempts)
                self.assertIn("routed", reply)
                self.assertEqual(attempts, ["global", "us", "eu"])
                again = []
                await self.run_stream([[self.sdk_chunk("cached", "STOP")]], **options, attempted_regions=again)
                self.assertEqual(again, ["eu"])
                self.assertEqual(settings["express_location"], "global")

    async def test_unavailable_regions_fall_back_once_and_never_replay_started_stream(self):
        import express_regions as er
        from google.genai.errors import ClientError
        error = ClientError(404, {"message":"Publisher Model not found"})
        settings = {"express_location": "global", "express_location_fallbacks": "us"}
        with patch.object(er, "_unsupported", {}):
            outbound = []
            calls, text = await self.run_stream([[error], [error], [self.sdk_chunk("bare", "STOP")]],
                outbound=outbound, model_settings=settings, real_routing=True, expect_client_builds=2)
            self.assertEqual(calls, 3)
            self.assertIn("bare", text)
            self.assertEqual(outbound[-1]["model"], "gemini-4-argon")
        with patch.object(er, "_unsupported", {}):
            calls, text = await self.run_stream([[self.sdk_chunk("sent"), error]],
                model_settings=settings, real_routing=True, expect_client_builds=1)
            self.assertEqual(calls, 1)
            self.assertIn("sent", text)
            self.assertFalse(er._unsupported)

    async def test_model_filter_preselects_first_valid_region_without_mutating_settings(self):
        import express_regions as er
        settings = {"express_location": "us-central1", "express_location_fallbacks": "us, eu"}
        with patch.object(er, "_unsupported", {}), patch.object(er.mc, "get_profile",
                wraps=er.mc.get_profile) as lookup:
            profile = dict(lookup("gemini-4-argon"), express_locations=["us", "eu"])
            lookup.return_value = profile
            attempts = []
            await self.run_stream([[self.sdk_chunk("first", "STOP")]], attempted_regions=attempts,
                model_settings=settings, real_routing=True)
            self.assertEqual(attempts, ["us"])
            self.assertEqual(settings["express_location"], "us-central1")

    async def test_backup_regions_require_full_key_cycle_in_all_modes(self):
        from google.genai.errors import ClientError, ServerError
        for stream, fake in [(True, False), (False, False), (True, True)]:
            for value, expected in [("", ["global"] * 5), ("us,eu", ["global", "global", "us", "us", "eu"])]:
                with self.subTest(stream=stream, fake=fake, regions=value):
                    settings = {"express_location": "global", "express_location_fallbacks": value}
                    attempts = []
                    failures = [[ClientError(429, {"message": "fixture"})], [ServerError(503, {"message": "fixture"})]]
                    calls, output = await self.run_stream(failures * 2 + [[self.sdk_chunk("ok", "STOP")]],
                        stream=stream, fake_stream=fake, retry_settings=(4, 0), key_count=2, model_settings=settings,
                        attempted_regions=attempts)
                    self.assertEqual(attempts, expected)
                    self.assertEqual(settings["express_location"], "global")

    async def test_unary_and_fake_preserve_first_prompt_and_total_accounting(self):
        from google.genai import types
        from logger import CallRecorder
        for fake in [False, True]:
            recorder = CallRecorder()
            result = self.sdk_chunk("OK", "STOP")
            result.usage_metadata = types.GenerateContentResponseUsageMetadata(
                prompt_token_count=260, cached_content_token_count=120, candidates_token_count=20, total_token_count=280)
            result.usage_metadata._initial_prompt_token_count = 100
            _, text = await self.run_stream([[result]], stream=fake, fake_stream=fake,
                record_sink=recorder, request_fields={"stream_options": {"include_usage": True}})
            events = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")] if fake else [json.loads(text)]
            usage = next(e["usage"] for e in events if e.get("usage"))
            self.assertEqual(usage, {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120})
            self.assertEqual(recorder.get_payload()["records"][0]["p_tk"], 260)

    def test_upstream_gap_excludes_time_before_first_body(self):
        from express_resume import StreamTrace
        trace = StreamTrace(0)
        with patch("express_resume.time.monotonic", side_effect=[40, 44, 58]):
            for _ in range(3):
                trace.observe_body(quiet=True)
        self.assertEqual((trace.first_body_at, trace.max_body_gap), (40, 14))

    async def test_congestion_retries_back_off_for_each_credential_in_all_express_modes(self):
        from google.genai.errors import ClientError, ServerError

        failures = [ClientError(429, {"status": "RESOURCE_EXHAUSTED", "message": "fixture"}) for _ in range(5)]
        failures[2] = ServerError(503, {"status": "UNAVAILABLE", "message": "fixture"})
        real_sleep = asyncio.sleep

        async def skip_wait(_):
            await real_sleep(0)

        defaults = [10, 20, 40, 80, 120]
        for stream, fake_stream, timings, expected_waits in [
            (True, False, {}, defaults),
            (True, True, {}, defaults),
            (False, False, {}, defaults),
            (True, False, {"retry_backoff_multiplier": 1.5, "retry_backoff_ceiling_seconds": 25},
             [10, 15, 22.5, 25, 25]),
            (False, False, {"retry_backoff_multiplier": 1, "retry_backoff_ceiling_seconds": 6}, [6] * 5),
        ]:
            waits = []
            credentials = []
            note_failure = api_helpers.CallTraceTracker.note_attempt_failure

            def record_wait(tracker, target, status, wait_sec=None):
                waits.append(wait_sec)
                credentials.append(target["key_record"]["index"])
                return note_failure(tracker, target, status, wait_sec)

            with self.subTest(stream=stream, fake_stream=fake_stream, timings=timings), \
                 patch.object(asyncio, "sleep", new=skip_wait), \
                 patch.object(api_helpers.CallTraceTracker, "note_attempt_failure", new=record_wait), \
                 patch("error_utils.random.uniform", return_value=0) as jitter:
                calls, output = await self.run_stream(
                    [[failure] for failure in failures] + [[self.sdk_chunk("recovered", "STOP")]],
                    stream=stream, fake_stream=fake_stream, retry_settings=(5, 10), key_count=5, timings=timings,
                )
                if timings.get("retry_backoff_multiplier") == 1:
                    jitter.assert_not_called()
                self.assertEqual(waits, expected_waits)
                self.assertEqual(credentials, [0, 1, 2, 3, 4])
                self.assertEqual(calls, 6)
                self.assertIn("recovered", output)

    async def test_congestion_retry_respects_longest_upstream_hint_and_stops_at_wait_limit(self):
        import httpx
        from google.genai.errors import ClientError

        def limited(header, retry_info):
            return ClientError(429, {"error": {"status": "RESOURCE_EXHAUSTED", "message": "fixture", "details": [
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_info},
            ]}}, response=httpx.Response(429, headers={"Retry-After": header}))

        real_sleep = asyncio.sleep
        waited = []

        async def skip_wait(seconds):
            waited.append(seconds)
            await real_sleep(0)

        with patch.object(asyncio, "sleep", new=skip_wait), patch("error_utils.random.uniform", return_value=0):
            calls, output = await self.run_stream(
                [[limited("3", "1s")], [limited("18", "75s")], [limited("301", "20s")]],
                retry_settings=(5, 10), key_count=5,
                timings={"retry_backoff_ceiling_seconds": 20},
            )
        self.assertEqual(calls, 3)
        self.assertEqual(sum(waited), 85)
        self.assertIn('"code": 429', output)

    async def test_each_express_mode_reads_its_own_saved_deadline(self):
        timings = {
            "express_stream_timeout_minutes": 30,
            "express_fake_stream_timeout_minutes": 31,
            "express_unary_timeout_minutes": 32,
            "express_unary_long_decode_timeout_minutes": 33,
        }
        for stream, fake_stream, long, expected in (
            (True, False, False, 30), (True, True, False, 31), (False, False, False, 32),
            (True, True, True, 33), (False, False, True, 33),
        ):
            with self.subTest(stream=stream, fake_stream=fake_stream, long=long):
                calls, _ = await self.run_stream(
                    [[self.sdk_chunk("done", "STOP")]], timings=timings, stream=stream, fake_stream=fake_stream,
                    model_settings={"express_unary_long_decode": long},
                    output_limit=500000 if long else None, expect_timeout_minutes=expected,
                )
                self.assertEqual(calls, 1)

    async def test_delivered_text_counts_actual_characters(self):
        from live_tracker import live_tracker

        async def inspect():
            active, = live_tracker.snapshot()
            self.assertEqual(active["chars"], len("正文 abc"))
            return self.sdk_chunk("!", "STOP")

        calls, _ = await self.run_stream([[self.sdk_chunk("正文 abc"), inspect]])
        self.assertEqual(calls, 1)

    def test_partial_usage_details_across_checkpoints(self):
        from google.genai import types
        from express_resume import _merge_usage_snapshot, _combine_usage
        from call_tracker import _extract_raw_usage_fields
        U = types.GenerateContentResponseUsageMetadata
        first = _merge_usage_snapshot(None, U(candidates_tokens_details=[{"modality": "TEXT", "token_count": 17}]))
        second = _merge_usage_snapshot(None, U(candidates_token_count=9))
        self.assertEqual(_combine_usage(first, second).candidates_token_count, 26)
        self.assertEqual(_extract_raw_usage_fields({"usageMetadata": {"candidatesTokenCount": 5,
            "candidatesTokensDetails": [{"tokenCount": 5}]}})[2], 5)

    def test_priority_requires_opt_in_pinned_global_and_separate_client_cache(self):
        import upstreams.express_sdk as express
        from http_options import get_http_options
        normal = get_http_options()
        priority = get_http_options(priority_paygo=True)
        self.assertNotEqual(express._client_cache_key("fixture", normal), express._client_cache_key("fixture", priority))
        upstream = express.ExpressSDKUpstream()
        for on, region, project, expected in ((False, "global", "proj", False), (True, "global", "proj", True),
                                               (True, "us", "proj", False), (True, "global", "", False)):
            with self.subTest(on=on, region=region, project=project), patch.object(
                express.app_state, "get_setting", return_value=on
            ), patch.object(express, "create_express_genai_client", side_effect=lambda api_key, http_options: http_options):
                spec = upstream.build_key_call_spec(
                    {"base_model_name": "gemini-4-carbon", "inj_settings": {"express_location": region}},
                    {"key": "fixture", "project_id": project}, timeout_minutes=60,
                )
                self.assertEqual((spec["client"].headers or {}).get("X-Vertex-AI-LLM-Shared-Request-Type"),
                                 "priority" if expected else None)
                self.assertFalse(spec["fallback_client_factory"]().headers)

    def test_parallel_upstream_ids_round_trip_without_copying_a_later_signature(self):
        from google.genai import types
        from message_processing import process_gemini_response_to_openai_dict, create_gemini_prompt
        from models import OpenAIMessage
        from signature_store import signature_store
        parts = [types.Part(function_call=types.FunctionCall(name="lookup", id=cid, args={"q":i}), thought_signature=sig)
                 for i, (cid, sig) in enumerate((("opaque-1", None), ("opaque-2", b"second"), (None, None)))]
        response = types.GenerateContentResponse(candidates=[types.Candidate(
            content=types.Content(role="model", parts=parts), finish_reason="STOP")])
        msg = process_gemini_response_to_openai_dict(response, "gemini-4-carbon")["choices"][0]["message"]
        calls = msg["tool_calls"]
        self.assertNotIn("extra_content", calls[0])
        signature_store.add_late_signature("opaque-1", b"late")
        history = [OpenAIMessage(role="user", content="go"), OpenAIMessage(**msg)]
        history.extend(OpenAIMessage(role="tool", content="ok", tool_call_id=c["id"]) for c in calls)
        decoded = [p for c in create_gemini_prompt(history, "gemini-4-carbon") for p in c.parts]
        self.assertEqual([p.function_call.id for p in decoded if p.function_call], ["opaque-1", "opaque-2", None])
        self.assertEqual([p.function_response.id for p in decoded if p.function_response], ["opaque-1", "opaque-2", None])
        self.assertEqual([p.thought_signature for p in decoded if p.function_call][:2], [b"late", b"second"])

    async def test_metadata_only_does_not_disable_retry(self):
        import httpx
        calls, output = await self.run_stream([
            [self.sdk_chunk(), httpx.RemoteProtocolError("connection lost")],
            [self.sdk_chunk("recovered", "STOP")],
        ])
        self.assertEqual(calls, 2)
        self.assertIn("recovered", output)

    async def test_partial_response_failure_remains_visible(self):
        import httpx
        calls, output = await self.run_stream([
            [self.sdk_chunk("partial"), httpx.RemoteProtocolError("connection lost")],
        ])
        self.assertEqual(calls, 1)
        self.assertIn('"error"', output)
        self.assertIn("partial", output)

    async def test_silent_sdk_eof_is_not_a_successful_stop(self):
        calls, output = await self.run_stream([[self.sdk_chunk("partial")]])
        self.assertEqual(calls, 1)
        self.assertIn('"error"', output)
        self.assertNotIn('"finish_reason": "stop"', output)
        self.assertIn("partial", output)


    async def test_orphaned_continuation_keeps_partial_text_and_records_failure(self):
        from logger import CallRecorder
        from google.genai import types

        recorder = CallRecorder()
        partial = self.sdk_chunk("segment body", "CONTINUATION")
        partial.usage_metadata = types.GenerateContentResponseUsageMetadata(
            prompt_token_count=20, thoughts_token_count=10, candidates_token_count=4, total_token_count=34,
        )
        calls, output = await self.run_stream([[partial]], output_limit=500000, record_sink=recorder)
        self.assertEqual(calls, 1)
        self.assertIn("segment body", output)
        self.assertIn("Long Decode", output)
        self.assertNotIn('"finish_reason": "stop"', output)
        self.assertEqual(output.count("data: [DONE]"), 1)
        record = recorder.get_payload()["records"][0]
        self.assertEqual(record["group"], "err")
        self.assertEqual(record["raw_finish_reason"], "CONTINUATION")
        self.assertEqual(record["requested_max_tokens"], 500000)
        self.assertEqual(record["sent_max_tokens"], 500000)
        self.assertEqual((record["p_tk"], record["th_tk"], record["out_tk"]), (20, 10, 4))

    async def test_call_record_shows_normal_stop_and_output_budget(self):
        from logger import CallRecorder

        recorder = CallRecorder()
        calls, output = await self.run_stream(
            [[self.sdk_chunk("full reply", "STOP")]], output_limit=500000, record_sink=recorder,
        )
        self.assertEqual(calls, 1)
        self.assertIn("full reply", output)
        record = recorder.get_payload()["records"][0]
        self.assertEqual(record["group"], "ok")
        self.assertEqual(record["raw_finish_reason"], "STOP")
        self.assertEqual(record["sent_max_tokens"], 500000)

    @staticmethod
    def tavern_fields():
        tool = {"type": "function", "function": {
            "name": "response_body",
            "description": "以下是创作的详细内容说明：fixture",
            "parameters": {"type": "object", "required": ["content"], "properties": {
                "content": {"type": "string", "description": "保证回复内容是正常的，带需要标签格式的可读文本哦"},
            }},
        }}
        return {"tools": [tool], "tool_choice": "required"}

    @staticmethod
    def full_guard_fields():
        fields = SDKTests.tavern_fields()
        schema = fields["tools"][0]["function"]["parameters"]
        schema["additionalProperties"] = False
        schema["properties"]["content"]["description"] = (
            "把完整回复全部放进这个 content 字段里（含所有标签格式的可读文本）。不要新增 content 以外的任何字段。"
        )
        return {"model": "gemini-4-carbon", **fields}

    async def test_full_guard_carbon_stream_logs_only_first_tool_and_delivers_text(self):
        import io
        from contextlib import redirect_stdout
        from google.genai import types
        from logger import CallRecorder

        for choice, limit in (("required", 100000), ("auto", 8192)):
            with self.subTest(choice=choice):
                log, outbound, recorder = io.StringIO(), [], CallRecorder()
                thought = types.GenerateContentResponse(candidates=[types.Candidate(
                    index=0, content=types.Content(role="model", parts=[types.Part(text="thinking", thought=True)]),
                )])
                stop = types.GenerateContentResponse(candidates=[types.Candidate(index=0, finish_reason="STOP")])
                with redirect_stdout(log):
                    calls, output = await self.run_stream(
                        [[thought, self.tavern_fragment("First private sentence. "),
                          self.tavern_fragment("Second private sentence."), stop]],
                        output_limit=limit, record_sink=recorder, outbound=outbound,
                        request_fields={**self.full_guard_fields(), "tool_choice": choice},
                    )
                self.assertEqual(calls, 1)
                fc = outbound[0]["config"]["tool_config"]["function_calling_config"]
                self.assertTrue(fc.get("stream_function_call_arguments"))
                chunks = [json.loads(line[6:]) for line in output.splitlines() if line.startswith("data: {")]
                deltas = [c["delta"] for chunk in chunks for c in chunk["choices"]]
                self.assertEqual("".join(d.get("content") or "" for d in deltas),
                                 "First private sentence. Second private sentence.")
                self.assertFalse(any(d.get("tool_calls") for d in deltas))
                record = recorder.get_payload()["records"][0]
                self.assertIn("response_body", record["route"])
                self.assertTrue(record["sandbox"])
                self.assertFalse(record["tool_calls"])
                self.assertEqual(record["reply_tool"], "response_body")
                self.assertEqual(record["reply_tool_args"], "参数分片")
                self.assertTrue(output.rstrip().endswith("data: [DONE]"))
                logs = log.getvalue()
                self.assertIn("response_body 已启用 Express 真流式参数分片", logs)
                self.assertEqual(logs.count("收到工具调用 response_body"), 1)
                self.assertIn("参数分片", logs.split("收到工具调用 response_body")[1].splitlines()[0])
                self.assertNotIn("private sentence", logs)

    async def test_full_guard_text_does_not_claim_tool_received(self):
        import io
        from contextlib import redirect_stdout

        log = io.StringIO()
        with redirect_stdout(log):
            _, output = await self.run_stream(
                [[self.sdk_chunk("Plain answer", "STOP")]], request_fields=self.full_guard_fields(),
            )
        self.assertIn("Plain answer", output)
        self.assertIn("已启用 Express 真流式参数分片", log.getvalue())
        self.assertNotIn("收到工具调用", log.getvalue())
        self.assertIn("分片请求已启用 | 未检测到正文工具调用", log.getvalue())

    async def test_full_guard_one_shot_does_not_claim_partial_arguments(self):
        import io
        from contextlib import redirect_stdout
        from google.genai import types

        part = types.Part(function_call=types.FunctionCall(name="response_body", args={"content": "Complete reply"}))
        frame = types.GenerateContentResponse(candidates=[types.Candidate(
            index=0, content=types.Content(role="model", parts=[part]), finish_reason="STOP",
        )])
        log = io.StringIO()
        with redirect_stdout(log):
            _, output = await self.run_stream([[frame]], request_fields=self.full_guard_fields())
        self.assertIn("Complete reply", output)
        self.assertIn("收到工具调用 response_body（完整参数）", log.getvalue())
        self.assertIn("分片请求已启用 | 已收到完整参数", log.getvalue())

    def test_full_guard_only_reports_expected_tool_and_upgrades_name_only_frame(self):
        import io
        from contextlib import redirect_stdout
        from express_resume import StreamTrace
        from google.genai import types

        parts = self.tavern_fragment("hidden").candidates[0].content.parts
        opener = types.Part(function_call=types.FunctionCall(name="response_body", will_continue=True))
        log = io.StringIO()
        with redirect_stdout(log):
            for expected in ("", "compose_reply", "not_a_reply_tool"):
                trace = StreamTrace(0, expected_reply_tool=expected)
                trace.observe_reply_tool(parts)
                self.assertFalse(trace.reply_tool)
            self.assertEqual(log.getvalue(), "")
            trace = StreamTrace(0, expected_reply_tool="response_body")
            trace.observe_reply_tool([opener, opener])
            self.assertEqual(trace.reply_tool_args, "调用起始帧")
            trace.observe_reply_tool(parts)
            trace.observe_reply_tool(parts)
            self.assertEqual(trace.reply_tool_args, "参数分片")
        self.assertEqual(log.getvalue().count("收到工具调用 response_body"), 1)
        self.assertEqual(log.getvalue().count("已收到参数分片"), 1)
        self.assertNotIn("hidden", log.getvalue())

    async def test_full_guard_unnamed_arguments_update_the_receipt_and_log_summary(self):
        import io
        from contextlib import redirect_stdout
        from google.genai import types
        from logger import CallRecorder

        opener = types.GenerateContentResponse(candidates=[types.Candidate(
            index=0, content=types.Content(role="model", parts=[types.Part(
                function_call=types.FunctionCall(name="response_body", will_continue=True),
            )]),
        )])
        for limit in (8192, 500000):
            with self.subTest(output_limit=limit):
                recorder, log = CallRecorder(), io.StringIO()
                fragment = self.tavern_fragment("Only in the response")
                fragment.candidates[0].content.parts[0].function_call.name = None
                with redirect_stdout(log):
                    _, output = await self.run_stream(
                        [[opener, fragment, self.sdk_chunk("", "STOP")]],
                        output_limit=limit, record_sink=recorder, request_fields=self.full_guard_fields(),
                    )
                self.assertIn("Only in the response", output)
                self.assertEqual(recorder.get_payload()["records"][0]["reply_tool_args"], "参数分片")
                self.assertIn("[抗截断结果] response_body | 分片请求已启用 | 已收到参数分片", log.getvalue())
                self.assertEqual(log.getvalue().count("[抗截断结果]"), 1)
                self.assertNotIn("Only in the response", log.getvalue())

    def test_full_guard_summary_uses_final_config_and_never_echoes_untrusted_values(self):
        import io
        from contextlib import redirect_stdout
        from express_resume import StreamTrace

        log = io.StringIO()
        with redirect_stdout(log):
            StreamTrace(0, expected_reply_tool="not_a_reply_tool").log_tavern_result({}, "private")
            self.assertEqual(log.getvalue(), "")
            StreamTrace(0, expected_reply_tool="response_body").log_tavern_result({}, "完整参数")
        self.assertIn("分片请求未启用 | 已收到完整参数", log.getvalue())
        self.assertNotIn("private", log.getvalue())

    def test_full_guard_unnamed_frames_need_a_matching_open_call(self):
        from express_resume import StreamTrace
        from google.genai import types
        def frame(name, call_id=None, more=True, args=None):
            return [types.Part(function_call=types.FunctionCall(
                name=name, id=call_id, will_continue=more, args=args,
            ))]

        for case in ("no_opener", "closed", "other_candidate", "other_id", "other_tool", "same_id"):
            with self.subTest(case=case):
                trace = StreamTrace(0, expected_reply_tool="response_body")
                if case != "no_opener":
                    trace.observe_reply_tool(frame("response_body", "a", more=case != "closed"))
                if case == "other_tool":
                    trace.observe_reply_tool(frame("lookup"))
                trace.observe_reply_tool(frame(None, "b" if case == "other_id" else "a", False, {"content":"ok"}),
                                         1 if case == "other_candidate" else 0)
                expected = {"no_opener": "", "same_id": "完整参数"}.get(case, "调用起始帧")
                self.assertEqual(trace.reply_tool_args, expected)

    def test_full_guard_rejects_unrelated_tools_and_unexpected_shapes(self):
        from express_resume import is_tavern_request, is_tavern_reply
        base = {"messages": [{"role": "user", "content": "Test"}]}
        for case in ("old", "current", "other_tool", "mixed", "extra", "wrong_field",
                     "wrong_type", "optional", "wrong_description", "wrong_prefix", "none"):
            with self.subTest(case=case):
                fields = self.tavern_fields() if case == "old" else self.full_guard_fields()
                fields["model"] = "gemini-4-carbon"
                fn = fields["tools"][0]["function"]
                schema = fn["parameters"]
                prop = schema["properties"]["content"]
                if case == "other_tool":
                    fn["name"] = "search"
                elif case == "mixed":
                    fields["tools"].append({"type": "function", "function": {"name": "lookup"}})
                elif case == "extra":
                    schema["properties"]["notes"] = {"type": "string"}
                elif case == "wrong_field":
                    schema["properties"] = {"text": prop}
                elif case == "wrong_type":
                    prop["type"] = "number"
                elif case == "optional":
                    schema["required"] = []
                elif case == "wrong_description":
                    prop["description"] += "Unrelated schema."
                elif case == "wrong_prefix":
                    fn["description"] = "Ordinary tool"
                elif case == "none":
                    fields["tool_choice"] = "none"
                req = OpenAIRequest(**base, **fields)
                expected = case in ("old", "current")
                self.assertEqual(is_tavern_request(req), expected)
                self.assertEqual(is_tavern_reply(api_helpers.create_generation_config(req)), expected)

    @staticmethod
    def tavern_fragment(value, checkpoint=None, tool_name="response_body"):
        from google.genai import types
        return types.GenerateContentResponse(candidates=[types.Candidate(
            index=0, continuation_token=checkpoint,
            content=types.Content(role="model", parts=[types.Part(
                function_call=types.FunctionCall(
                    name=tool_name, will_continue=True,
                    partial_args=[types.PartialArg(json_path="$.content", string_value=value, will_continue=True)],
                ),
            )]),
        )])

    async def test_malformed_tavern_tool_preserves_received_body_and_tail(self):
        from google.genai import types
        from logger import CallRecorder

        first = ("The traveler opened the observatory door and stepped into the cold hall. "
                 "A thin line of lamplight crossed the tiled floor beside a forgotten coat. ")
        last = "A clock was still ticking behind the curtain."
        malformed = types.GenerateContentResponse(candidates=[
            types.Candidate(index=0, finish_reason="MALFORMED_FUNCTION_CALL"),
        ])
        recorder = CallRecorder()
        calls, output = await self.run_stream(
            [[self.tavern_fragment(first, b"checkpoint"), self.tavern_fragment(last), malformed]],
            output_limit=65536, record_sink=recorder, request_fields=self.tavern_fields(),
        )
        events = [json.loads(line[6:]) for line in output.splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
        choices = [choice for event in events for choice in event.get("choices", [])]
        self.assertEqual(calls, 1)
        self.assertEqual("".join(choice["delta"].get("content") or "" for choice in choices), first + last)
        self.assertEqual([choice["finish_reason"] for choice in choices if choice["finish_reason"]], ["length"])
        self.assertTrue(any(choice["delta"].get("content") for choice in choices if not choice["finish_reason"]))
        self.assertTrue(output.rstrip().endswith("data: [DONE]"))
        record = recorder.get_payload()["records"][0]
        self.assertEqual(record["raw_finish_reason"], "MALFORMED_FUNCTION_CALL")

    async def test_tavern_text_fallback_reuses_full_context_and_appends_only_new_body(self):
        from google.genai import types
        from logger import CallRecorder

        first = ("The first page was found beneath the heavy stone. "
                 "Somebody had carefully marked the route to the observatory. "
                 "Outside, the road disappeared behind a row of crooked trees.")
        overlap = "Outside, the road disappeared behind a row of crooked trees."
        second = " The traveler followed the road until the station lights came into view."
        third = " A blue lantern still burned from the window."
        first = " ".join(f"第{i}号站台的蓝灯还亮着。" for i in range(210)) + " " + first
        recorder, outbound = CallRecorder(), []
        fields = self.tavern_fields()
        fields["stream_options"] = {"include_usage": True}
        fields["messages"] = [
            {"role": "system", "content": "Preset and character settings."},
            {"role": "user", "content": "The first conversation turn."},
            {"role": "assistant", "content": "The original story response."},
            {"role": "user", "content": "Write the next part in the same format."},
        ]
        def finish(reason, usage):
            return types.GenerateContentResponse(
                candidates=[types.Candidate(index=0, finish_reason=reason)],
                usage_metadata=types.GenerateContentResponseUsageMetadata(
                    prompt_token_count=usage, candidates_token_count=10, thoughts_token_count=2,
                    cached_content_token_count=usage // 10,
                ),
            )
        thought = types.GenerateContentResponse(candidates=[types.Candidate(
            index=0, content=types.Content(role="model", parts=[types.Part(text="internal fixture", thought=True)]),
        )])
        calls, output = await self.run_stream(
            [
                [thought, self.tavern_fragment(first, b"checkpoint"), finish("MALFORMED_FUNCTION_CALL", 100)],
                [self.tavern_fragment(overlap[:22]), self.tavern_fragment(overlap[22:] + second), finish("MAX_TOKENS", 120)],
                [self.tavern_fragment(first[:40]), self.tavern_fragment(first[40:] + second),
                 self.tavern_fragment(third), finish("STOP", 140)],
            ],
            output_limit=100000, record_sink=recorder, request_fields=fields, outbound=outbound, expect_client_builds=1,
        )
        events = [json.loads(line[6:]) for line in output.splitlines() if line.startswith("data: {")]
        choices = [choice for event in events for choice in event.get("choices", [])]
        self.assertEqual(calls, 3)
        self.assertEqual({entry["model"] for entry in outbound}, {"gemini-4-argon"})
        self.assertEqual("".join(choice["delta"].get("content") or "" for choice in choices), first + second + third)
        self.assertEqual([choice["finish_reason"] for choice in choices if choice["finish_reason"]], ["stop"])
        final = next(choice for choice in choices if choice["finish_reason"])
        self.assertEqual(final["delta"]["extra_content"]["google"]["ordinary_parts"], [
            {"kind": "text", "text": first + second + third},
        ])
        self.assertEqual(len({event["id"] for event in events}), 1)
        self.assertEqual(output.count("data: [DONE]"), 1)
        self.assertEqual([entry["config"]["max_output_tokens"] for entry in outbound], [100000, 32768, 1696])
        for call, prefix in zip(outbound[1:], (first, first + second)):
            self.assertEqual(call["contents"][:-2], outbound[0]["contents"])
            history, instruction = call["contents"][-2:]
            self.assertEqual((history.role, instruction.role), ("model", "user"))
            self.assertEqual([part.text for part in history.parts], [prefix])
            self.assertEqual(
                [part.text for part in instruction.parts],
                ["从上一条正文的最后一个字接着写，延续原有视角、语气和格式。\n"
                 "通过 response_body 工具的 content 参数输出接下来的正文。"],
            )
            for key in ("tools", "tool_config", "thinking_config"):
                self.assertEqual(call["config"].get(key), outbound[0]["config"].get(key))
            self.assertNotIn("continuation_token", call["config"])
        record = recorder.get_payload()["records"][0]
        self.assertEqual(record["text_continuation_segments"], 2)
        self.assertTrue(record["saw_continuation_token"])
        self.assertEqual((record["p_tk"], record["th_tk"], record["out_tk"]), (360, 6, 30))
        self.assertEqual(record["cached_tk"], 36)
        usage = next(event["usage"] for event in events if event.get("usage"))
        self.assertEqual((usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]), (100, 36, 136))
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 10)
        self.assertEqual(record["initial_prompt_tokens"], 100)
        self.assertIn("response_body", record["route"])
        self.assertEqual(record["stream_hops"], 3)
        self.assertEqual(record["out_chars"], len(first + second + third))
        self.assertEqual([stage["out_chars"] for stage in record["text_segment_usage"]],
                         [len(first), len(second), len(third)])
        self.assertEqual([(s["segment"], s["output_tokens"], s["usage_status"]) for s in record["text_segment_usage"]],
                         [(1, 10, "reported"), (2, 10, "reported"), (3, 10, "reported")])

    def test_text_followup_extends_a_trailing_model_prefill_without_repeating_it(self):
        from google.genai import types
        from express_resume import TextContinuation

        prefill = types.Part(text="The door opened.", thought_signature=b"fixture-signature")
        previous = types.Content(role="model", parts=[prefill])
        original = [types.Content(role="user", parts=[types.Part(text="Write the scene.")]), previous]
        state = TextContinuation(200000, "response_body", 32768)
        state.accept_text("The door opened. A cold wind blew in.")

        contents, _ = state.next_request(original, {}, 65536)

        self.assertEqual([item.role for item in contents], ["user", "model", "user"])
        self.assertEqual(contents[0], original[0])
        self.assertEqual(contents[1].parts, [prefill, types.Part(text=" A cold wind blew in.")])
        self.assertEqual(original[-1].parts, [prefill])

    async def test_text_followup_uses_configured_budget_and_marks_missing_first_stage_usage(self):
        from google.genai import types
        from logger import CallRecorder

        recorder, outbound = CallRecorder(), []
        first_end = types.GenerateContentResponse(
            candidates=[types.Candidate(index=0, finish_reason="MALFORMED_FUNCTION_CALL")],
            usage_metadata=types.GenerateContentResponseUsageMetadata(traffic_type="ON_DEMAND"),
        )
        final = types.GenerateContentResponse(
            candidates=[types.Candidate(index=0, finish_reason="STOP")],
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=92844, candidates_token_count=16802, thoughts_token_count=1, total_token_count=109647,
            ),
        )
        first_body = "The first segment was delivered in full to the reader."
        second_body = " The second segment ends here."
        calls, output = await self.run_stream(
            [[self.tavern_fragment(first_body), first_end], [self.tavern_fragment(second_body), final]],
            output_limit=500000, timings={"express_text_segment_tokens": 49152},
            record_sink=recorder, request_fields=self.tavern_fields(), outbound=outbound, expect_client_builds=1,
        )
        self.assertEqual(calls, 2)
        self.assertEqual([request["config"]["max_output_tokens"] for request in outbound], [500000, 49152])
        self.assertIn("data: [DONE]", output)
        record = recorder.get_payload()["records"][0]
        self.assertEqual([(s["max_output_tokens"], s["finish_reason"], s["usage_status"]) for s in record["text_segment_usage"]],
                         [(500000, "MALFORMED_FUNCTION_CALL", "missing"), (49152, "STOP", "reported")])
        self.assertEqual(record["text_segment_usage"][0]["estimated_output_tokens"], round(len(first_body) / 1.65))
        self.assertIsNone(record["text_segment_usage"][1]["estimated_output_tokens"])
        self.assertTrue(record["buffer_id"].startswith("req-"))
        self.assertEqual(record["out_tk"], 16802)
        self.assertEqual([stage["out_chars"] for stage in record["text_segment_usage"]],
                         [len(first_body), len(second_body)])
        self.assertIsNone(record["tps"])

    async def test_tavern_text_fallback_stops_on_safety_finish(self):
        from google.genai import types
        from logger import CallRecorder
        body = ("A traveler watched the streets empty out as the sun dropped. "
                "The setting sun reflected on the canal. "
                "A small ferry passed under the town bridge for a final time.")
        safety = types.GenerateContentResponse(candidates=[types.Candidate(index=0, finish_reason="SAFETY")])
        recorder = CallRecorder()
        calls, _ = await self.run_stream(
            [[self.tavern_fragment(body, b"checkpoint"), safety]], output_limit=100000,
            record_sink=recorder, request_fields=self.tavern_fields(),
        )
        self.assertEqual(calls, 1)
        record = recorder.get_payload()["records"][0]
        self.assertEqual(record["text_continuation_segments"], 0)
        self.assertEqual(record["raw_finish_reason"], "SAFETY")

    async def test_native_continuation_uses_latest_checkpoint_with_open_arguments(self):
        checkpoint_a = b"first-checkpoint"
        checkpoint_b = b"second-checkpoint"
        first = "旅人从老车站出发。"
        second = "山间铁路逐渐隐入雾中。"
        third = "黎明时才望见对面的村庄。"
        from google.genai import errors, types
        import httpx

        def checkpoint(value):
            return types.GenerateContentResponse(candidates=[
                types.Candidate(index=0, continuation_token=value, finish_reason="CONTINUATION"),
            ])

        def unnamed(text):
            response = self.tavern_fragment(text)
            response.candidates[0].content.parts[0].function_call.name = None
            return response

        outbound = []
        unavailable = errors.ServerError(503, {"error": {"status": "UNAVAILABLE", "message": "fixture"}},
                                         httpx.Response(503, headers={"Retry-After": "0"}))
        calls, output = await self.run_stream(
            [
                [self.tavern_fragment(first), checkpoint(checkpoint_a), httpx.ReadTimeout("segment timeout")],
                [unnamed(second), checkpoint(checkpoint_b), unavailable],
                [unnamed(third), self.sdk_chunk("", "STOP")],
            ],
            output_limit=200000, request_fields=self.tavern_fields(), outbound=outbound, expect_client_builds=1,
        )
        self.assertEqual(calls, 3)
        self.assertEqual([item["config"].get("continuation_token") for item in outbound],
                         [None, checkpoint_a, checkpoint_b])
        for item in outbound[1:]:
            self.assertEqual(item["contents"], outbound[0]["contents"])
            self.assertEqual({key: value for key, value in item["config"].items() if key != "continuation_token"},
                             outbound[0]["config"])
        choices = [choice for line in output.splitlines() if line.startswith("data: {")
                   for choice in json.loads(line[6:]).get("choices", [])]
        self.assertEqual("".join(choice["delta"].get("content") or "" for choice in choices), first + second + third)
        self.assertEqual([choice["finish_reason"] for choice in choices if choice["finish_reason"]], ["stop"])
        self.assertEqual(output.count("data: [DONE]"), 1)

    async def test_native_checkpoint_first_input_excludes_refill(self):
        from google.genai import types
        from logger import CallRecorder
        recorder = CallRecorder()
        def counted(text, reason, prompt):
            frame = self.sdk_chunk(text, reason)
            if reason == "CONTINUATION":
                frame.candidates[0].continuation_token = b"fixture"
            frame.usage_metadata = types.GenerateContentResponseUsageMetadata(
                prompt_token_count=prompt, candidates_token_count=5, total_token_count=prompt + 5)
            return frame
        _, output = await self.run_stream(
            [[counted("hello", "CONTINUATION", 60)], [counted("world", "STOP", 65)]],
            output_limit=120000, record_sink=recorder, expect_client_builds=1,
            request_fields={"stream_options": {"include_usage": True}})
        events = [json.loads(line[6:]) for line in output.splitlines() if line.startswith("data: {")]
        usage = next(e["usage"] for e in events if e.get("usage"))
        self.assertEqual((usage["prompt_tokens"], usage["total_tokens"]), (60, 70))
        record = recorder.get_payload()["records"][0]
        self.assertEqual((record["stream_hops"], record["p_tk"]), (2, 125))

    async def test_stale_checkpoint_does_not_replay_already_delivered_arguments(self):
        import httpx
        from google.genai import errors
        first = "车站的灯一盏一盏亮起。"
        after_checkpoint = "月光一直落在空荡的长椅上。"
        unavailable = errors.ServerError(503, {"error": {"status": "UNAVAILABLE", "message": "fixture"}})
        long_wait = errors.ServerError(503, {"error": {"status": "UNAVAILABLE", "message": "fixture"}},
                                      httpx.Response(503, headers={"Retry-After": "301"}))
        for token, error, retries in ((b"stale", httpx.ReadTimeout("late"), 3),
                                      (b"stale", unavailable, 0), (None, long_wait, 3)):
            with self.subTest(token=token, error=type(error).__name__, retries=retries):
                calls, output = await self.run_stream(
                    [[self.tavern_fragment(first, token), self.tavern_fragment(after_checkpoint), error]],
                    output_limit=200000, request_fields=self.tavern_fields(), expect_client_builds=1,
                    timings={"express_resume_retry_max": retries, "express_resume_retry_seconds": 0},
                )
                self.assertEqual(calls, 1)
                rendered = "".join(choice["delta"].get("content") or ""
                                   for line in output.splitlines() if line.startswith("data: {")
                                   for choice in json.loads(line[6:]).get("choices", []))
                self.assertEqual(rendered, first + after_checkpoint)
                self.assertIn('"error"', output)

    async def test_midstream_503_with_no_safe_checkpoint_resumes_from_delivered_body(self):
        from google.genai import errors, types
        from logger import CallRecorder

        first = "The lamps along the platform were lit one after another as the rain stopped. "
        after_checkpoint = "In the distance a bell rang."
        ending = " The station master opened the gate."
        unavailable = errors.ServerError(503, {"error": {"status": "UNAVAILABLE", "message": "fixture"}})
        done = types.GenerateContentResponse(candidates=[types.Candidate(index=0, finish_reason="STOP")])
        for token in (b"stale", None):
            with self.subTest(token=token):
                recorder, outbound = CallRecorder(), []
                calls, output = await self.run_stream(
                    [[self.tavern_fragment(first, token), self.tavern_fragment(after_checkpoint), unavailable],
                     [self.tavern_fragment(first + after_checkpoint + ending), done]],
                    output_limit=200000, request_fields=self.tavern_fields(), expect_client_builds=1,
                    timings={"express_resume_retry_max": 3, "express_resume_retry_seconds": 0},
                    outbound=outbound, record_sink=recorder,
                )
                self.assertEqual(calls, 2)
                self.assertNotIn("continuation_token", outbound[1]["config"])
                history = outbound[1]["contents"][-2]
                self.assertEqual(history.role, "model")
                self.assertEqual(history.parts[0].text, first + after_checkpoint)
                choices = [choice for line in output.splitlines() if line.startswith("data: {")
                           for choice in json.loads(line[6:]).get("choices", [])]
                self.assertEqual("".join(choice["delta"].get("content") or "" for choice in choices),
                                 first + after_checkpoint + ending)
                self.assertEqual([choice["finish_reason"] for choice in choices if choice["finish_reason"]], ["stop"])
                self.assertEqual(output.count("data: [DONE]"), 1)
                self.assertEqual(recorder.get_payload()["records"][0]["text_segment_usage"][0]["finish_reason"], "HTTP 503")

    async def test_stalled_express_stream_uses_safe_checkpoint_or_continues_delivered_body(self):
        from google.genai import types
        from logger import CallRecorder

        first = "The first reply already reached the reader."
        later = " Another sentence arrived after the checkpoint."
        ending = " The door closed."
        token = b"fixture-checkpoint"
        stopped = False

        async def metadata_only():
            await asyncio.sleep(0.28)
            return types.GenerateContentResponse(usage_metadata=types.GenerateContentResponseUsageMetadata(
                traffic_type="ON_DEMAND",
            ))

        async def stall():
            nonlocal stopped
            try:
                await asyncio.sleep(2)
                return self.sdk_chunk("unexpected", "STOP")
            finally:
                stopped = True

        done = types.GenerateContentResponse(candidates=[types.Candidate(index=0, finish_reason="STOP")])
        for progress_after_checkpoint in (False, True):
            with self.subTest(progress_after_checkpoint=progress_after_checkpoint):
                stopped = False
                recorder, outbound = CallRecorder(), []
                prefix = [self.tavern_fragment(first, token)]
                if progress_after_checkpoint:
                    prefix.append(self.tavern_fragment(later))
                calls, output = await self.run_stream(
                    [prefix + [metadata_only, metadata_only, stall], [self.tavern_fragment(ending), done]],
                    output_limit=200000, request_fields=self.tavern_fields(), timings={"express_stream_idle_seconds": 1},
                    outbound=outbound, record_sink=recorder, expect_client_builds=1,
                )
                self.assertTrue(stopped)
                self.assertEqual(calls, 2)
                first_body = first + later if progress_after_checkpoint else first
                choices = [choice for line in output.splitlines() if line.startswith("data: {")
                           for choice in json.loads(line[6:]).get("choices", [])]
                self.assertEqual("".join(choice["delta"].get("content") or "" for choice in choices), first_body + ending)
                self.assertEqual(output.count("data: [DONE]"), 1)
                if progress_after_checkpoint:
                    self.assertNotIn("continuation_token", outbound[1]["config"])
                    self.assertEqual(outbound[1]["contents"][-2].parts[0].text, first_body)
                    self.assertEqual(recorder.get_payload()["records"][0]["text_segment_usage"][0]["finish_reason"],
                                     "上游输出停滞")
                else:
                    self.assertEqual(outbound[1]["config"]["continuation_token"], token)
                    self.assertEqual(outbound[1]["contents"], outbound[0]["contents"])

    async def test_express_idle_watchdog_waits_for_first_body_and_renews_on_progress(self):
        from google.genai import types

        async def first():
            await asyncio.sleep(1.1)
            return self.tavern_fragment("First. ")

        async def middle():
            await asyncio.sleep(0.6)
            return self.tavern_fragment("Middle. ")

        async def final():
            await asyncio.sleep(0.6)
            return self.tavern_fragment("Last.")

        stop = types.GenerateContentResponse(candidates=[types.Candidate(index=0, finish_reason="STOP")])
        calls, output = await self.run_stream(
            [[first, middle, final, stop]], output_limit=200000,
            request_fields=self.tavern_fields(), timings={"express_stream_idle_seconds": 1},
        )
        self.assertEqual(calls, 1)
        self.assertIn('"finish_reason": "stop"', output)

    async def test_first_segment_length_limit_finishes_without_a_new_request(self):
        from google.genai import types

        body = "傍晚，一列空车缓缓进站。"
        length = types.GenerateContentResponse(candidates=[
            types.Candidate(index=0, finish_reason="MAX_TOKENS"),
        ])
        calls, output = await self.run_stream(
            [[self.tavern_fragment(body), length]], output_limit=200000, request_fields=self.tavern_fields(),
        )
        self.assertEqual(calls, 1)
        self.assertIn(body, output)
        self.assertEqual(output.count('"finish_reason": "length"'), 1)

    @staticmethod
    def twin_fields():
        return {"tools": [{"type": "function", "function": {
            "name": "submit_story_output",
            "description": "Emit the entire reply inside this tool. Place every part of the answer in the response field and do not write plain assistant text outside this tool call.",
            "parameters": {"type": "object", "required": ["response"], "properties": {
                "response": {"type": "string", "description": "Complete reply text following all requested tags and structure."},
            }},
        }}], "tool_choice": "auto"}

    async def test_twintail_stream_and_text_fallback(self):
        from google.genai import types
        name = "submit_story_output"
        first = "清晨的列车进站了。" * 16
        last = "车门打开。"
        def partial(text):
            item = self.tavern_fragment(text, tool_name=name)
            item.candidates[0].content.parts[0].function_call.partial_args[0].json_path = "$.response"
            return item

        def finish(reason):
            return types.GenerateContentResponse(candidates=[types.Candidate(index=0, finish_reason=reason)])

        for choice in ("auto", "required", {"type": "function", "function": {"name": name}}):
            with self.subTest(choice=choice):
                outbound = []
                calls, output = await self.run_stream(
                    [[partial(first), finish("MALFORMED_FUNCTION_CALL")], [partial(last), finish("STOP")]],
                    output_limit=100000, model_settings={"synthetic_sandbox_enabled": True},
                    outbound=outbound, expect_client_builds=1, request_fields={**self.twin_fields(), "tool_choice": choice})
                self.assertEqual(calls, 2)
                self.assertIn("submit_story_output 工具的 response 参数", outbound[1]["contents"][-1].parts[0].text)
                self.assertTrue(outbound[0]["config"]["tool_config"]["function_calling_config"]["stream_function_call_arguments"])
                chunks = [json.loads(line[6:]) for line in output.splitlines() if line.startswith("data: {")]
                self.assertEqual("".join(c["delta"].get("content", "") or "" for chunk in chunks for c in chunk["choices"]), first + last)
                self.assertNotIn("compose_reply", output)

    def test_twintail_no_accidental_tool_capture(self):
        from express_resume import is_tavern_request
        from synthetic_wrapper import should_enable_sandbox
        base = {"messages": [{"role": "user", "content": "Test"}], "model": "gemini-4-carbon"}
        for case in ("extra", "wrong", "other", "none"):
            fields = self.twin_fields()
            fn = fields["tools"][0]["function"]
            if case == "extra":
                fn["parameters"]["properties"]["notes"] = {"type": "string"}
            elif case == "wrong":
                fn["description"] = "Another real tool."
            elif case == "other":
                fields["tools"].append({"type": "function", "function": {"name": "lookup"}})
            else:
                fields["tool_choice"] = "none"
            req = OpenAIRequest(**base, **fields)
            self.assertFalse(is_tavern_request(req))
            self.assertFalse(should_enable_sandbox(req.model, req, {"synthetic_sandbox_enabled": True})[0])

    def test_twintail_plain_contract_and_json_bypass(self):
        from synthetic_wrapper import should_enable_sandbox
        settings = {"synthetic_sandbox_enabled": True}
        msg = [{"role": "system", "content": "<xml_curtain_staging_contract>"},
               {"role": "user", "content": [{"type": "text", "text": "[Curtain Staging: 3]"}]}]
        req = OpenAIRequest(model="gemini-4-carbon", messages=msg)
        self.assertFalse(should_enable_sandbox(req.model, req, settings)[0])
        req.messages.pop(0)
        self.assertTrue(should_enable_sandbox(req.model, req, settings)[0])
        req.response_format = {"type": "json_schema"}
        self.assertFalse(should_enable_sandbox(req.model, req, settings)[0])

    async def test_compose_reply_fallback_keeps_its_original_tool(self):
        from google.genai import types

        first = ("A quiet ship glided into the harbor before sunrise. "
                 "The crew unloaded boxes under the watchful eye of the harbor keeper. "
                 "A bell marked the beginning of another shift.")
        ending = " The keeper turned toward the next ship."
        interrupted = types.GenerateContentResponse(candidates=[
            types.Candidate(index=0, finish_reason="MALFORMED_FUNCTION_CALL"),
        ])
        finished = types.GenerateContentResponse(candidates=[types.Candidate(index=0, finish_reason="STOP")])
        reserved_tool = {"type": "function", "function": {"name": "compose_reply", "parameters": {"type": "object"}}}
        unique_id = SimpleNamespace(hex="0123456789abcdef0123456789abcdef")
        for name, fields in (
            ("compose_reply", {}),
            ("compose_0123456789abcdef01234567", {"tool_choice": "none", "tools": [reserved_tool]}),
        ):
            with self.subTest(name=name), patch("synthetic_wrapper.uuid", SimpleNamespace(uuid4=lambda: unique_id)):
                outbound = []
                calls, output = await self.run_stream(
                    [
                        [self.tavern_fragment(first, tool_name=name), interrupted],
                        [self.tavern_fragment(ending, tool_name=name), finished],
                    ],
                    output_limit=100000, model_settings={"synthetic_sandbox_enabled": True},
                    outbound=outbound, expect_client_builds=1, request_fields=fields,
                )
                self.assertEqual(calls, 2)
                self.assertEqual(outbound[1]["contents"][:-2], outbound[0]["contents"])
                instruction = outbound[1]["contents"][-1].parts[0].text
                self.assertIn(f"call {name} exactly once", instruction)
                self.assertIn("only the new continuation text in its content string", instruction)
                self.assertEqual(outbound[1]["contents"][-2].role, "model")
                self.assertEqual(outbound[1]["contents"][-2].parts[0].text, first)
                for key in ("tools", "tool_config"):
                    self.assertEqual(outbound[1]["config"][key], outbound[0]["config"][key])
                chunks = [json.loads(line[6:]) for line in output.splitlines() if line.startswith("data: {")]
                choices = [choice for chunk in chunks for choice in chunk.get("choices", [])]
                self.assertEqual("".join(choice["delta"].get("content") or "" for choice in choices), first + ending)
                self.assertEqual([choice["finish_reason"] for choice in choices if choice["finish_reason"]], ["stop"])

    async def test_tavern_retries_503_and_429_across_token_and_text_continuation(self):
        import httpx
        from google import genai
        from google.genai import types
        from express_resume import log_stream_request, log_stream_response

        checkpoint = "Y2hlY2twb2ludA=="
        first = ("The station master opened the drawer and found a bundle of letters. "
                 "The envelopes still smelled of rain and the ink had stained their corners. "
                 "Outside the train bell rang.")
        ending = " They reached the last carriage before the train departed."
        wire = []

        def fragment(text):
            return {"content": {"role": "model", "parts": [{"functionCall": {
                "name": "response_body", "willContinue": True,
                "partialArgs": [{"jsonPath": "$.content", "stringValue": text, "willContinue": True}],
            }}]}}

        def capture(request):
            wire.append((request.url, json.loads(request.content)))
            if len(wire) == 1:
                candidates = [fragment(first), {"continuationToken": checkpoint, "finishReason": "CONTINUATION"}]
            elif len(wire) in (2, 3, 5, 6):
                status = 503 if len(wire) < 5 else 429
                return httpx.Response(status, headers={"Retry-After": "0"}, json={
                    "error": {"code": status, "status": "UNAVAILABLE" if status == 503 else "RESOURCE_EXHAUSTED",
                              "message": "fixture transient error"},
                })
            elif len(wire) == 4:
                return httpx.Response(400, json={
                    "error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "fixture error"},
                })
            else:
                candidates = [fragment(ending), {"finishReason": "STOP"}]
            return httpx.Response(200, text="".join(
                f'data: {json.dumps({"candidates": [candidate]})}\n\n' for candidate in candidates
            ))

        hooks = {"request": [log_stream_request], "response": [log_stream_response]}
        async with httpx.AsyncClient(transport=httpx.MockTransport(capture), event_hooks=hooks) as http:
            options = types.HttpOptions(api_version="v1beta1", timeout=600_000, httpx_async_client=http)
            client = genai.Client(vertexai=True, api_key="offline-test", http_options=options)
            calls, output = await self.run_stream(
                [], output_limit=100000, request_fields=self.tavern_fields(), expect_client_builds=1,
                sdk_models=client.aio.models,
                timings={"express_resume_retry_max": 2, "express_resume_retry_seconds": 0},
            )
        self.assertEqual(calls, 7)
        self.assertEqual(len(wire), 7)
        self.assertEqual(len({url for url, _ in wire}), 1)
        first_body, *attempts = (body for _, body in wire)
        self.assertEqual(attempts[:3], [{**first_body, "continuationToken": checkpoint}] * 3)
        text_body = attempts[3]
        self.assertEqual(attempts[3:], [text_body] * 3)
        self.assertNotIn("continuationToken", text_body)
        self.assertEqual(text_body["contents"][:-2], first_body["contents"])
        self.assertEqual(text_body["contents"][-2], {"role": "model", "parts": [{"text": first}]})
        self.assertEqual(text_body["contents"][-1]["role"], "user")
        self.assertIn("response_body", text_body["contents"][-1]["parts"][0]["text"])
        self.assertEqual(text_body["tools"], first_body["tools"])
        self.assertEqual(text_body["toolConfig"], first_body["toolConfig"])
        chunks = [json.loads(line[6:]) for line in output.splitlines() if line.startswith("data: {")]
        choices = [choice for chunk in chunks for choice in chunk.get("choices", [])]
        self.assertEqual("".join(choice["delta"].get("content") or "" for choice in choices), first + ending)
        self.assertEqual([choice["finish_reason"] for choice in choices if choice["finish_reason"]], ["stop"])
        self.assertEqual(output.count("data: [DONE]"), 1)

    async def test_tag_stop_cuts_at_closing_tag_and_closes_upstream(self):
        from logger import CallRecorder

        recorder = CallRecorder()
        calls, output = await self.run_stream(
            [[self.sdk_chunk("before<A>body</"), self.sdk_chunk("A>discard"),
              RuntimeError("the stream should stop before reading this frame")]],
            record_sink=recorder, model_settings={"tag_stop_name": "A", "tag_stop_count": 1},
        )
        self.assertEqual(calls, 1)
        rendered = "".join(choice["delta"].get("content") or ""
                           for line in output.splitlines() if line.startswith("data: {")
                           for choice in json.loads(line[6:]).get("choices", []))
        self.assertEqual(rendered, "before<A>body</A>")
        self.assertNotIn('"error"', output)
        self.assertEqual(output.count("data: [DONE]"), 1)
        self.assertEqual(recorder.get_payload()["records"][0]["badge_type"], "tag_stop")


class RouteTests(unittest.IsolatedAsyncioTestCase):
    def test_express_prefill_tag_guard_follows_console_setting(self):
        from upstreams.express_sdk import ExpressSDKUpstream

        request = OpenAIRequest(model="gemini-4-carbon", stream=True, messages=[
            {"role": "user", "content": "Write a scene."},
            {"role": "assistant", "content": "<think>Draft heading"},
        ])
        for enabled in (True, False):
            with self.subTest(enabled=enabled), patch.object(api_helpers.app_state, "get_effective_settings",
                    return_value={"prefill_mode": "keep_turn", "prefill_cot_guard": enabled}):
                context, error = ExpressSDKUpstream().prepare_express_context(request)
                self.assertIsNone(error)
                self.assertEqual(context["prefill_text"], "<think>Draft heading")
                instruction = context["request_obj"].messages[-1].content
                self.assertEqual("</think>" in instruction, enabled)

    def test_live_body_idle_tracks_the_last_body_update(self):
        from live_tracker import LiveRequestTracker

        tracker = LiveRequestTracker()
        clock = SimpleNamespace(now=100.0)
        with patch("live_tracker.time", SimpleNamespace(monotonic=lambda: clock.now, time=lambda: clock.now)):
            req_id = tracker.start(model="fixture")
            self.assertIsNone(tracker.snapshot()[0]["body_idle_sec"])
            tracker.update(req_id, add_chars=30)
            clock.now += 20
            tracker.update(req_id, add_thought_chars=4)
            self.assertEqual(tracker.snapshot()[0]["body_idle_sec"], 20)
            tracker.update(req_id, add_chars=9)
            self.assertEqual(tracker.snapshot()[0]["body_idle_sec"], 0)

    async def test_dashboard_password_cannot_be_saved_or_probed_as_express_key(self):
        import tempfile
        from unittest.mock import AsyncMock

        import httpx
        import main
        import runtime_state
        from routes import admin_api

        password = "offline-dashboard-password"
        records = [{"key": "fixture-express-key", "project_id": "fixture-project"}]
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            state_file = str(Path(temp) / "web_state.json")
            with patch.object(runtime_state, "STATE_FILE", state_file):
                state = runtime_state.AppState()
                with patch.object(admin_api, "app_state", state), \
                     patch.object(main.config, "API_KEY", password), \
                     patch.object(admin_api.express_key_probe, "probe_all", new_callable=AsyncMock) as probe_all, \
                     patch.object(admin_api.express_key_probe, "probe_and_store", new_callable=AsyncMock) as probe_single:
                    async with httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=main.app), base_url="http://offline",
                    ) as client:
                        self.assertEqual((await client.post("/api/login", json={"password": password})).status_code, 200)
                        route = "/api/express-keys"
                        self.assertEqual((await client.post(route, json={"keys": records})).status_code, 200)
                        for path, payload in (
                            (route, {"keys": [{"key": f" {password} "}]}),
                            (route, {"keys": [password]}),
                            (route + "/probe", {"all": True, "keys": [password]}),
                            (route + "/probe", {"key": password, "keys": []}),
                        ):
                            with self.subTest(path=path):
                                response = await client.post(path, json=payload)
                                self.assertEqual(response.status_code, 400)
                                self.assertEqual(response.json()["keys"][0]["key"], records[0]["key"])
                        self.assertEqual(runtime_state.AppState().get_express_keys()[0]["key"], records[0]["key"])
                        state.set_express_keys([password])
                        self.assertEqual((await client.post(route + "/probe", json={"all": True})).status_code, 400)
                        probe_all.assert_not_called()
                        probe_single.assert_not_called()

    async def test_dashboard_persists_only_valid_stream_deadlines(self):
        import tempfile

        import httpx
        import main
        import runtime_state
        from routes import admin_api

        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            state_file = str(Path(temp) / "web_state.json")
            with patch.object(runtime_state, "STATE_FILE", state_file), \
                 patch.object(admin_api, "app_state", runtime_state.AppState()), \
                 patch.object(main.config, "API_KEY", "offline-test"):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=main.app), base_url="http://offline",
                ) as client:
                    login = await client.post("/api/login", json={"password": "offline-test"})
                    self.assertEqual(login.status_code, 200)
                    page = await client.get("/")
                    self.assertTrue('id="express_stream_timeout_minutes"' in page.text)
                    self.assertIn('id="express_unary_long_decode"', page.text)
                    self.assertIn('id="tag_stop_name"', page.text)
                    self.assertEqual(page.text.count('id="prefill_cot_guard"'), 1)
                    self.assertEqual((await client.get("/api/live")).status_code, 200)
                    js = await client.get("/static/app.js")
                    self.assertEqual(js.status_code, 200)
                    self.assertIn("renderContinuationDetails", js.text)
                    key = "express_stream_timeout_minutes"
                    route = "/api/settings"
                    defaults = (await client.get(route)).json()
                    self.assertEqual(defaults[key], 10)
                    self.assertEqual(defaults["express_stream_idle_seconds"], 0)
                    self.assertEqual(defaults["retry_backoff_multiplier"], 2)
                    self.assertEqual(defaults["retry_backoff_ceiling_seconds"], 120)
                    updated = await client.post(route, json={key: 20})
                    self.assertEqual(updated.status_code, 200)
                    self.assertEqual(updated.json()[key], 20)
                    for value in (0, 241, True, 20.5, "20", None):
                        self.assertEqual((await client.post(route, json={key: value})).status_code, 400)
                    self.assertEqual(runtime_state.AppState().get_setting(key), 20)
                    for timing, (lower, upper, fractional) in main.config.GENERATION_TIMING_RANGES.items():
                        with self.subTest(timing=timing):
                            self.assertTrue(f'id="{timing}" data-generation-timing' in page.text)
                            value = lower + 0.5 if fractional else upper
                            response = await client.post(route, json={timing: value})
                            self.assertEqual(response.status_code, 200)
                            self.assertEqual(runtime_state.AppState().get_generation_timing(timing), value)
                            self.assertEqual((await client.post(route, json={timing: upper + 1})).status_code, 400)

    async def test_parallel_identical_requests_share_one_upstream(self):
        import httpx
        from fastapi import FastAPI
        from fastapi.responses import StreamingResponse
        from unittest.mock import AsyncMock
        import routes.chat_api as chat
        from resumable import ResumableStore
        from auth import get_api_key

        app = FastAPI()
        app.include_router(chat.router)
        app.dependency_overrides[get_api_key] = lambda: "offline-test"
        gate = asyncio.Event()
        async def upstream():
            await gate.wait()
            yield event({"content": "shared"})
            yield DONE_FRAME
        mock = AsyncMock(side_effect=lambda *args: StreamingResponse(upstream()))
        store = ResumableStore()
        with patch.object(chat, "_call_upstream", mock), \
             patch.object(chat, "resumable_enabled", return_value=True), \
             patch.object(chat, "resumable_store", store):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
                payload = {"model": "gemini-4-argon", "stream": True, "messages": [{"role": "user", "content": "test"}]}
                tasks = [asyncio.create_task(client.post("/v1/chat/completions", json=payload)) for _ in range(2)]
                for _ in range(100):
                    meta = await store.list_meta()
                    if meta and meta[0]["readers"] == 2:
                        break
                    await asyncio.sleep(0.005)
                gate.set()
                responses = await asyncio.gather(*tasks)
        self.assertEqual(mock.await_count, 1)
        for response in responses:
            self.assertEqual(response.status_code, 200)
            self.assertIn("shared", response.text)
            self.assertEqual(response.headers["x-accel-buffering"], "no")
        self.assertTrue(any(r.headers.get("x-resumable-replay") == "1" for r in responses))

    async def test_model_override_ignores_frontend_xhigh(self):
        import model_capabilities as mc
        req = OpenAIRequest(model="gemini-4-argon", messages=[], reasoning_effort="xhigh")
        resolved = mc.resolve_thinking(req.model, req, {"native_thinking_mode": "console", "thinking_g3_level": "medium"})
        self.assertEqual(resolved["level"], "medium")
        self.assertTrue(resolved["include_thoughts"])

    async def test_explicit_frontend_strength_survives_prefill(self):
        import model_capabilities as mc
        for strength in ("low", "medium", "high"):
            req = OpenAIRequest(model="gemini-4-argon", messages=[], reasoning_effort=strength)
            resolved = mc.resolve_thinking(req.model, req,
                {"native_thinking_mode": "request", "prefill_suppress_thinking": True}, prefill_active=True)
            self.assertEqual(resolved["level"], strength)
            self.assertTrue(resolved["include_thoughts"])


if __name__ == "__main__":
    unittest.main()
