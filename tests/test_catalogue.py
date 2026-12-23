"""Offline checks for the model catalogue and Tavern-specific overrides."""
import asyncio
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import AsyncMock, patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import auth
import model_capabilities as mc
import model_loader as loader


class ModelTests(unittest.TestCase):
    def test_helium_and_existing_decode_budgets(self):
        with patch.object(loader, "_model_cache", None):
            name = "gemini-helium"
            self.assertEqual(mc.get_profile(name)["thinking_levels"],
                             {"minimal", "low", "medium", "high", "xhigh"})
            self.assertEqual(mc.clamp_max_output_tokens(name, 200000, False), 65536)
            self.assertEqual(mc.clamp_max_output_tokens(name, 200000, True), 200000)
            self.assertEqual(mc.clamp_max_output_tokens(name, 2000000, True), 1048576)
            self.assertEqual(mc.clamp_max_output_tokens("gemini-4-carbon", 80000, False), 32768)
            self.assertEqual(mc.express_unary_long_decode_budget(
                name, 200000, {"express_unary_long_decode": True}), 200000)

    def test_both_orders_keep_search_and_explicit_effort_during_prefill(self):
        for suffix in ("-think-xhigh-search", "-search-think-xhigh"):
            name = "publishers/google/models/gemini-helium" + suffix
            self.assertTrue(mc.has_search_suffix(name))
            self.assertEqual(mc._strip_known_suffixes(name), "gemini-helium")
            self.assertEqual(mc.resolve_thinking(name, SimpleNamespace(), {}, True)["level"], "xhigh")
        self.assertFalse(mc.has_search_suffix("gemini-search-preview"))

    def test_legacy_thinking(self):
        req = SimpleNamespace(reasoning_effort="high")
        self.assertIsNone(mc.resolve_thinking("gemini-2.0-flash", req, {})["mode"])
        self.assertEqual(mc.resolve_thinking("gemini-2.5-pro", req, {})["mode"], "toggle")
        self.assertEqual(mc.resolve_thinking("gemini-helium", req, {"native_thinking_mode": "off"})["level"], "minimal")

    def test_api_key_comparison(self):
        with patch.object(auth, "API_KEY", "test-only"):
            self.assertTrue(auth.validate_api_key("test-only"))
            for key in ("", None, "other", "未匹配"):
                self.assertFalse(auth.validate_api_key(key))


class CatalogueTests(unittest.IsolatedAsyncioTestCase):
    async def test_etag_reuse_and_refresh_lock(self):
        requests = []

        def serve(request):
            requests.append(request)
            if len(requests) == 1:
                return httpx.Response(200, json={"models": ["gemini-catalogue-test"]},
                                      headers={"ETag": '"v1"'})
            return httpx.Response(304)

        client = httpx.AsyncClient
        transport = httpx.MockTransport(serve)
        with (patch.multiple(loader, _model_cache=None, _last_refresh_mono=0.0,
                             _cache_lock=asyncio.Lock(), _last_refresh_fallback=False,
                             _remote_configs_by_url={}, _remote_etags={}),
              patch.object(loader.app_config, "MODELS_CONFIG_URL", "https://example.test/models"),
              patch.object(loader.httpx, "AsyncClient", side_effect=lambda **kw: client(transport=transport))):
            results = await asyncio.gather(*(loader.ensure_models_config_fresh() for _ in range(3)))
            self.assertEqual(results.count(True), 1)
            self.assertTrue(await loader.ensure_models_config_fresh(0))
            self.assertEqual(len(requests), 2)
            self.assertEqual(requests[-1].headers["if-none-match"], '"v1"')
            self.assertIn("gemini-catalogue-test", await loader.get_express_models())
            self.assertIn("gemini-helium", await loader.get_express_models())

    async def test_local_fallback_shortens_refresh_window(self):
        with (patch.multiple(loader, _model_cache={}, _last_refresh_mono=100.0,
                             _cache_lock=asyncio.Lock(), _last_refresh_fallback=True),
              patch.object(loader.time, "monotonic", return_value=116),
              patch.object(loader, "fetch_and_parse_models_config", new=AsyncMock(return_value={}))):
            self.assertTrue(await loader.ensure_models_config_fresh())
            self.assertFalse(await loader.ensure_models_config_fresh())
