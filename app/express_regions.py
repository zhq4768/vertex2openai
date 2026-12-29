"""Per-request Express region selection. Never move an in-progress generation."""
import time

import config
import model_capabilities as mc

# Process-local negative cache; store neither credentials nor request contents.
_TTL_SECONDS = 30 * 60
_MAX_ENTRIES = 512
_unsupported: dict[tuple[str, str], float] = {}
_BOUND_FIELDS = ("cached_content", "cachedContent", "continuation_token", "continuationToken")


class RegionPlan:
    def __init__(self, ctx, request, *, locked=False):
        settings = ctx.get("inj_settings", {})
        self.primary = str(settings.get("express_location") or "").strip().lower()
        self.pool = [self.primary]
        self.index = 0
        self.congested = set()
        model = ctx.get("base_model_name") or ""
        self.model = mc._strip_known_suffixes(model)
        cfg = ctx.get("gen_config_dict", {})
        self.locked = bool(locked or not self.model or "/" in model or not config.is_valid_region(self.primary)
                           or any(cfg.get(k) or getattr(request, k, None) for k in _BOUND_FIELDS))
        if self.locked:
            return
        try:
            backups = config.fallback_regions(settings.get("express_location_fallbacks", ""))
        except ValueError:
            backups = []
        if not backups:
            return
        allowed = mc.get_profile(model).get("express_locations")
        candidates = [self.primary] + [loc for loc in backups if loc != self.primary]
        now = time.monotonic()
        eligible = [loc for loc in candidates if (not allowed or loc in allowed)
                    and _unsupported.get((self.model, loc), 0) <= now]
        # Never introduce an unconfigured region. If the catalog or cache excludes
        # everything, give the primary a chance rather than failing locally.
        if eligible:
            self.pool = eligible
        skipped = [loc for loc in candidates if loc not in self.pool]
        if skipped:
            print(f"🌐 [区域筛选] 模型区域表或近期不可用记录已跳过 {', '.join(skipped)}，"
                  f"本次候选区域 {' → '.join(self.pool)}。")

    @property
    def current(self):
        return self.pool[self.index]

    def context(self, ctx, pinned):
        if not pinned or self.current == self.primary:
            return ctx
        return {**ctx, "inj_settings": {**ctx["inj_settings"], "express_location": self.current}}

    def unsupported(self):
        """Retire this region for this request and remember the model/location pair."""
        if self.locked or not self.pool:
            return None
        location = self.current
        now = time.monotonic()
        if len(_unsupported) >= _MAX_ENTRIES:
            for k in [k for k, deadline in _unsupported.items() if deadline <= now]:
                del _unsupported[k]
            if len(_unsupported) >= _MAX_ENTRIES:
                del _unsupported[min(_unsupported, key=_unsupported.get)]
        _unsupported[self.model, location] = now + _TTL_SECONDS
        self.congested.clear()
        if len(self.pool) == 1:
            return None
        self.pool.pop(self.index)
        self.index %= len(self.pool)
        return self.current

    def on_congestion(self, key_id, active):
        if len(self.pool) < 2 or key_id not in active:
            return False
        self.congested.add(key_id)
        if not active <= self.congested:
            return False
        self.congested.clear()
        self.index = (self.index + 1) % len(self.pool)
        return True
