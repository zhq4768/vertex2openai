"""Region decisions use synthetic settings and a simulated clock, no upstream calls."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import os
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
os.environ.setdefault("STATE_DIR", str(ROOT / "test-state"))

import express_regions as er
from error_utils import is_location_pin_failure, is_location_unsupported_error
from google.genai.errors import ClientError, ServerError


class RegionPlanTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(er, "_unsupported", {}))
        self.profile = self.enterContext(patch.object(er.mc, "get_profile", return_value={}))
        self.clock = self.enterContext(patch.object(er, "time", SimpleNamespace(monotonic=lambda: 100)))

    def plan(self, *, primary="global", backups="us,eu", model="gemini-4-carbon", cfg=None, locked=False, **fields):
        ctx = dict(base_model_name=model, gen_config_dict=cfg or {},
                   inj_settings=dict(express_location=primary, express_location_fallbacks=backups))
        return er.RegionPlan(ctx, SimpleNamespace(**fields), locked=locked)

    def test_region_memo_expires_and_does_not_affect_other_models_or_user_order(self):
        plan = self.plan()
        self.assertEqual(plan.unsupported(), "us")
        self.assertEqual(self.plan(model="gemini-4-carbon-think-high-search").pool, ["us", "eu"])
        self.assertEqual(self.plan(model="gemini-4-neon").pool, ["global", "us", "eu"])
        self.assertEqual(self.plan(backups="").pool, ["global"])
        self.assertEqual(self.plan(backups="eu,us").pool, ["eu", "us"])
        self.clock.monotonic = lambda: 1899.9
        self.assertEqual(self.plan().current, "us")
        self.clock.monotonic = lambda: 1900
        self.assertEqual(self.plan().current, "global")

    def test_restricted_requests_never_follow_an_alternative_or_poison_cache(self):
        self.profile.return_value = {"express_locations": ["eu"]}
        explicit = "projects/p/locations/us/publishers/google/models/test"
        plans = [self.plan(locked=True), self.plan(model=explicit)]
        for field in ("cachedContent", "cached_content", "continuationToken", "continuation_token"):
            plans.extend([self.plan(**{field:"opaque"}), self.plan(cfg={field:"opaque"})])
        for plan in plans:
            self.assertEqual(plan.pool, ["global"])
            self.assertIsNone(plan.unsupported())
            self.assertFalse(plan.on_congestion(1, {1}))
        self.assertEqual(er._unsupported, {})
        self.assertEqual(self.plan(primary="").pool, [""])

    def test_only_configured_regions_and_unbound_keys_keep_original_context(self):
        self.profile.return_value = {"express_locations": ["eu"]}
        self.assertEqual(self.plan(backups="us").pool, ["global"])
        self.assertEqual(self.plan(backups="invalid/value").pool, ["global"])
        plan = self.plan()
        self.assertEqual(plan.pool, ["eu"])
        ctx = {"inj_settings":{"express_location":"global", "other": 42}}
        self.assertIs(plan.context(ctx, False), ctx)
        self.assertEqual(plan.context(ctx, True)["inj_settings"], {"express_location":"eu", "other":42})
        self.assertEqual(ctx["inj_settings"]["express_location"], "global")

    def test_removing_unsupported_region_resets_congestion_and_excludes_it_for_the_cycle(self):
        plan = self.plan()
        self.assertFalse(plan.on_congestion("key1", {"key1", "key2"}))
        self.assertEqual(plan.unsupported(), "us")
        self.assertFalse(plan.on_congestion("key2", {"key1", "key2"}))
        self.assertTrue(plan.on_congestion("key1", {"key1", "key2"}))
        self.assertEqual(plan.current, "eu")
        self.assertEqual(plan.unsupported(), "us")
        self.assertIsNone(plan.unsupported())
        self.assertEqual(self.plan().pool, ["global"])

    def test_memo_requires_model_or_location_failure(self):
        for message in ("Invalid hostname", "Location 'us' is not supported", "model not available in location",
                        "unsupported location: eu", "Location europe-west2 is not supported for this model"):
            self.assertTrue(is_location_unsupported_error(ClientError(400, {"message":message})), message)
        self.assertTrue(is_location_unsupported_error(ClientError(404, {"message":"Publisher Model not found"})))
        for code, message in [(403, "Permission denied for projects/p/locations/us/publishers/google/models/m"),
                              (404, "projects/p/locations/us/cachedContents/x not found"),
                              (404, "Project projects/p not found"), (404, "not found"),
                              (400, "tools parameter not supported"), (429, "rate limited")]:
            self.assertFalse(is_location_unsupported_error(ClientError(code, {"message":message})))
        for exc in [ClientError(429, {"message":"Quota on projects/p404 reached"}),
                    ServerError(503, {"message":"Publisher Model temporarily not available in location"})]:
            self.assertFalse(is_location_pin_failure(exc))
            self.assertFalse(is_location_unsupported_error(exc))
