"""Offline routing checks against the real Google GenAI SDK and a mock HTTP transport."""
import io
import json
import os
import ssl
import sys
import unittest
from collections import OrderedDict
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
with patch.dict(os.environ, {"STATE_DIR": str(ROOT / "test-state")}):
    from express_resume import stream_express_content
    from upstreams import express_sdk as sdk


MODEL = "gemini-4-carbon"
DEFAULT_HOST = "aiplatform.googleapis.com"
MODEL_PATH = f"publishers/google/models/{MODEL}"


class ExpressEndpointTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.sent = []
        self.log = self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.multiple(sdk, _CLIENT_CACHE=OrderedDict(), _ENDPOINT_LOGGED=False))
        self.enterContext(patch.multiple(sdk.app_config, VERTEX_BASE_URL=None, PROXY_URL=None, SSL_CERT_FILE=None))
        self.enterContext(patch.object(sdk.app_state, "get_setting", return_value=True))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("unexpected network access")))
        self.enterContext(patch.dict(os.environ))
        for name in ("GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION", "GOOGLE_VERTEX_BASE_URL",
                     "GOOGLE_API_KEY", "GEMINI_API_KEY", "SSL_CERT_FILE", "SSL_CERT_DIR"):
            os.environ.pop(name, None)

        original = sdk.get_http_options
        # No TLS connection is made. Skip the SDK's platform certificate discovery.
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

        def offline_options(*args, **kwargs):
            options = original(*args, **kwargs)
            for attr in ("client_args", "async_client_args"):
                local = dict(getattr(options, attr) or {})
                local.update(transport=httpx.MockTransport(self.respond), trust_env=False, verify=context)
                setattr(options, attr, local)
            options.async_client_args["ssl"] = context
            return options

        self.enterContext(patch.object(sdk, "get_http_options", offline_options))

    async def asyncTearDown(self):
        for client in sdk._CLIENT_CACHE.values():
            await client.aio.aclose()
            client.close()

    def respond(self, request):
        self.sent.append(request)
        frame = {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        if request.url.path.endswith(":streamGenerateContent"):
            return httpx.Response(200, text=f"data: {json.dumps(frame)}\n\n",
                                  headers={"Content-Type": "text/event-stream"})
        return httpx.Response(200, json=frame)

    def spec(self, location, project="offline-project", minutes=47):
        return sdk.ExpressSDKUpstream().build_key_call_spec(
            {"base_model_name": MODEL, "inj_settings": {"express_location": location}},
            {"key": "fixture-only", "project_id": project}, timeout_minutes=minutes,
        )

    async def check_requests(self, client, model, host, *, location="", prefix="", priority=False):
        models = client.aio.models
        self.sent.clear()
        response = await models.generate_content(model=model, contents="test")
        self.assertEqual(response.text, "ok")
        frames = [frame.text async for frame in stream_express_content(
            models, model=model, contents="test", config={})]
        self.assertEqual(frames, ["ok"])
        self.assertEqual(len(self.sent), 2)
        resource = f"projects/offline-project/locations/{location}/" if location else ""
        for request, method in zip(self.sent, ("generateContent", "streamGenerateContent")):
            self.assertEqual(request.method, "POST")
            self.assertEqual(request.url.host, host)
            self.assertEqual(request.url.path, f"{prefix}/v1beta1/{resource}{MODEL_PATH}:{method}")
            self.assertEqual(request.url.params.get("alt"), "sse" if method.startswith("stream") else None)
            self.assertEqual(request.headers.get("X-Server-Timeout"), str(47 * 60))
            self.assertEqual(request.extensions["timeout"]["read"], 47 * 60)
            self.assertEqual(request.headers.get("X-Vertex-AI-LLM-Request-Type"), "shared" if priority else None)
            self.assertEqual(request.headers.get("X-Vertex-AI-LLM-Shared-Request-Type"), "priority" if priority else None)

    async def test_bound_host_path_cache_and_bare_model_fallback(self):
        routes = {
            "global": DEFAULT_HOST,
            "us": "aiplatform.us.rep.googleapis.com",
            "eu": "aiplatform.eu.rep.googleapis.com",
            "europe-west2": "europe-west2-aiplatform.googleapis.com",
        }
        clients = []
        for location, host in routes.items():
            with self.subTest(location=location):
                spec = self.spec(location)
                self.assertEqual(spec["effective_location"], location)
                self.assertEqual(spec["endpoint"], host)
                client = spec["client"]
                self.assertIs(self.spec(" " + location.upper() + " ")["client"], client)
                self.assertNotIn(client, clients)
                clients.append(client)
                await self.check_requests(client, spec["model_to_call"], host,
                                          location=location, priority=location == "global")
                fallback = spec["fallback_client_factory"]()
                self.assertEqual(spec["fallback_model"], MODEL)
                await self.check_requests(fallback, spec["fallback_model"], DEFAULT_HOST)
        self.assertIsNot(self.spec("eu", minutes=35)["client"], self.spec("eu")["client"])

    async def test_no_project_or_invalid_location_never_pins_an_endpoint(self):
        for location, project in (("us", ""), ("global", " "), ("", "offline-project"),
                                  ("us.example", "offline-project"), ("eu/path", "offline-project")):
            with self.subTest(location=location, project=project):
                spec = self.spec(location, project)
                self.assertEqual(spec["endpoint"], DEFAULT_HOST)
                self.assertEqual(spec["model_to_call"], MODEL)
                self.assertIsNone(spec["fallback_model"])
                self.assertEqual(spec["effective_location"], "")
                await self.check_requests(spec["client"], spec["model_to_call"], DEFAULT_HOST)

    async def test_custom_url_is_kept_and_only_its_host_is_logged(self):
        sdk.app_config.VERTEX_BASE_URL = "https://user:sample-pass@gateway.example.test/private-route/"
        self.assertIsNone(sdk.resolve_express_base_url("us"))
        spec = self.spec("us")
        self.assertEqual(spec["endpoint"], "gateway.example.test")
        await self.check_requests(spec["client"], spec["model_to_call"], "gateway.example.test",
                                  location="us", prefix="/private-route")
        await self.check_requests(spec["fallback_client_factory"](), spec["fallback_model"],
                                  "gateway.example.test", prefix="/private-route")
        self.assertIn("endpoint=gateway.example.test", self.log.getvalue())
        for private in ("user:", "sample-pass", "private-route", "fixture-only"):
            self.assertNotIn(private, self.log.getvalue())
