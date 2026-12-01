"""CEE-Pro: Larger 40+ file multi-module benchmark testing context scaling and surgical patches."""

from __future__ import annotations

import sys
from pathlib import Path

from codeforge.core.state import TaskSpec
from codeforge.evaluation.benchmark_suite import BenchmarkTask


def _build_platform_files() -> dict[str, str]:
    """Generate a realistic 40+ file Python workspace with large modules and cross-file dependencies."""
    files: dict[str, str] = {
        "platform_app/__init__.py": '"""Modular multi-service platform benchmark workspace."""\n',
        "platform_app/core/__init__.py": "",
        "platform_app/core/config_loader.py": _CONFIG_LOADER_PY,
        "platform_app/core/retry_policy.py": _RETRY_POLICY_PY,
        "platform_app/core/circuit_breaker.py": _CIRCUIT_BREAKER_PY,
        "platform_app/core/token_bucket.py": _TOKEN_BUCKET_PY,
        "platform_app/auth/__init__.py": "",
        "platform_app/auth/jwt_codec.py": _JWT_CODEC_PY,
        "platform_app/auth/rbac.py": _RBAC_PY,
        "platform_app/storage/__init__.py": "",
        "platform_app/storage/kv_store.py": _KV_STORE_PY,
        "platform_app/storage/migration_plan.py": _MIGRATION_PLAN_PY,
        "platform_app/services/__init__.py": "",
        "platform_app/services/webhook_router.py": _WEBHOOK_ROUTER_PY,
        "platform_app/services/task_scheduler.py": _TASK_SCHEDULER_PY,
        "platform_app/services/audit_pipeline.py": _AUDIT_PIPELINE_PY,
        "tests/__init__.py": "",
        "tests/test_platform_smoke.py": _SMOKE_TEST_PY,
    }
    # Add 26 realistic distractor domain modules (analytics, billing, metrics, workers)
    # so sequential scanning overflows typical context budgets before reaching target services.
    for i in range(1, 27):
        files[f"platform_app/adapters/connector_{i:02d}.py"] = _make_connector_module(i)
    return files


def _make_connector_module(idx: int) -> str:
    methods = "\n\n".join(
        f"    def transform_record_{m}(self, payload: dict[str, object]) -> dict[str, object]:\n"
        f"        \"\"\"Normalize incoming telemetry payload field group {m}.\"\"\"\n"
        f"        out = dict(payload)\n"
        f"        out['connector_id'] = {idx}\n"
        f"        out['stage'] = {m}\n"
        f"        return out"
        for m in range(1, 8)
    )
    return (
        f'"""External connector {idx:02d} adapter."""\n\n\n'
        f"class Connector{idx:02d}:\n"
        f'    """Adapter stub for upstream feed {idx:02d}."""\n\n'
        f"    def __init__(self, endpoint: str) -> None:\n"
        f"        self.endpoint = endpoint\n\n"
        f"{methods}\n"
    )


_CONFIG_LOADER_PY = '''"""Hierarchical environment and config parser."""

from __future__ import annotations


def parse_env_bool(raw: str | bool | None, default: bool = False) -> bool:
    """BUG: treats 'false', '0', 'no' strings as True via bool(raw)."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    return bool(raw.strip())


def merge_config(base: dict[str, object], override: dict[str, object]) -> dict[str, object]:
    """Deep-merge override dict onto base without mutating inputs."""
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = merge_config(merged[k], v)  # type: ignore[arg-type]
        else:
            merged[k] = v
    return merged
'''

_RETRY_POLICY_PY = '''"""Jittered retry schedule utility."""


def next_retry_delay(attempt: int, base: float = 0.5, cap: float = 30.0) -> float:
    """Compute bounded exponential retry delay; BUG: fails on attempt < 0 and skips cap."""
    return base * (2 ** attempt)
'''

_CIRCUIT_BREAKER_PY = '''"""Three-state circuit breaker for downstream RPCs."""

from __future__ import annotations


class CircuitBreaker:
    """Trips to open after failure_threshold consecutive errors."""

    def __init__(self, failure_threshold: int = 3, recovery_sec: float = 10.0) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self.failure_threshold = failure_threshold
        self.recovery_sec = recovery_sec
        self.state = "closed"
        self._failures = 0
        self._opened_at: float | None = None

    def allow_request(self, now_ts: float) -> bool:
        """BUG: never transitions open -> half_open after recovery_sec elapses."""
        if self.state == "closed":
            return True
        if self.state == "open":
            return False
        return True

    def record_success(self) -> None:
        self._failures = 0
        self.state = "closed"
        self._opened_at = None

    def record_failure(self, now_ts: float) -> None:
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self.state = "open"
            self._opened_at = now_ts
'''

_TOKEN_BUCKET_PY = '''"""Thread-safe-style deterministic token bucket rate limiter."""

from __future__ import annotations


class TokenBucket:
    """Refills at rate_per_sec up to capacity."""

    def __init__(self, capacity: float, rate_per_sec: float, start_ts: float = 0.0) -> None:
        if capacity <= 0 or rate_per_sec <= 0:
            raise ValueError("capacity and rate_per_sec must be positive")
        self.capacity = float(capacity)
        self.rate_per_sec = float(rate_per_sec)
        self.tokens = float(capacity)
        self._last_ts = float(start_ts)

    def consume(self, amount: float, now_ts: float) -> bool:
        """BUG: allows negative elapsed time to drain tokens and forgets cap on refill."""
        if amount <= 0:
            raise ValueError("amount must be positive")
        elapsed = now_ts - self._last_ts
        self.tokens = self.tokens + elapsed * self.rate_per_sec
        self._last_ts = now_ts
        if self.tokens < amount:
            return False
        self.tokens -= amount
        return True
'''

_JWT_CODEC_PY = '''"""Lightweight HMAC-signed payload serializer."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json


def encode_signed_token(claims: dict[str, object], secret: str) -> str:
    body = base64.urlsafe_b64encode(json.dumps(claims, sort_keys=True).encode("utf-8")).decode("ascii")
    sig = hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def decode_signed_token(token: str, secret: str) -> dict[str, object]:
    """BUG: accepts unsigned/invalid signature via == on truncated string or lacks length/constant-time check."""
    if "." not in token:
        raise ValueError("Malformed token")
    body, sig = token.split(".", 1)
    expected = hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).hexdigest()
    if sig != expected:
        raise ValueError("Invalid signature")
    data = json.loads(base64.urlsafe_b64decode(body.encode("ascii")).decode("utf-8"))
    return data
'''

_RBAC_PY = '''"""Role-based access control evaluator."""

from __future__ import annotations

from platform_app.auth.jwt_codec import decode_signed_token

ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    "viewer": frozenset({"read"}),
    "editor": frozenset({"read", "write"}),
    "admin": frozenset({"read", "write", "delete"}),
}


def authorize_token(token: str, secret: str, required_perm: str) -> bool:
    """BUG: accepts unknown roles or missing role silently and crashes on non-str role."""
    claims = decode_signed_token(token, secret)
    role = claims.get("role", "")
    perms = ROLE_PERMISSIONS[str(role)]
    return required_perm in perms
'''

_KV_STORE_PY = '''"""In-memory versioned key-value store with TTL."""

from __future__ import annotations


class TTLStore:
    """Stores values with optional expiration timestamp."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[object, float | None]] = {}

    def put(self, key: str, value: object, ttl_sec: float | None = None, now_ts: float = 0.0) -> None:
        exp = (now_ts + ttl_sec) if ttl_sec is not None else None
        self._items[key] = (value, exp)

    def get(self, key: str, now_ts: float = 0.0) -> object | None:
        """BUG: returns expired item when now_ts >= exp instead of evicting it."""
        entry = self._items.get(key)
        if entry is None:
            return None
        val, _exp = entry
        return val
'''

_MIGRATION_PLAN_PY = '''"""Database migration planner resolving ordered schema versions."""

from __future__ import annotations


def pending_migrations(applied: list[str], available: list[str]) -> list[str]:
    """BUG: uses set difference losing deterministic order from available."""
    return list(set(available) - set(applied))
'''

_WEBHOOK_ROUTER_PY = '''"""Webhook dispatch filter with wildcard event matching."""

from __future__ import annotations


def match_event_pattern(pattern: str, event_name: str) -> bool:
    """Match 'orders.*' or exact event_name; BUG: matches prefix without dot boundary."""
    if pattern == "*":
        return True
    if pattern.endswith(".*"):
        prefix = pattern[:-2]
        return event_name.startswith(prefix)
    return pattern == event_name
'''

_TASK_SCHEDULER_PY = '''"""Priority job scheduler selecting highest-priority ready job."""

from __future__ import annotations


def select_next_jobs(jobs: list[dict[str, object]], max_jobs: int) -> list[str]:
    """BUG: sorts ascending by priority instead of descending (highest priority first) and ignores status."""
    ordered = sorted(jobs, key=lambda j: int(j.get("priority", 0)))
    return [str(j["id"]) for j in ordered[:max_jobs]]
'''

_AUDIT_PIPELINE_PY = '''"""Audit pipeline composing RBAC check and TTL caching."""

import os
import uuid
from platform_app.auth.rbac import authorize_token
from platform_app.storage.kv_store import TTLStore


def record_authorized_action(store: TTLStore, token: str, secret: str, action: str, now_ts: float) -> bool:
    """Authorize token and store audit marker."""
    if not authorize_token(token, secret, action):
        return False
    store.put(f"audit:{action}", True, ttl_sec=60.0, now_ts=now_ts)
    return True
'''

_SMOKE_TEST_PY = '''"""Smoke suite for platform_app."""

import unittest
from platform_app.core.config_loader import merge_config


class TestSmoke(unittest.TestCase):
    def test_merge(self):
        self.assertEqual(merge_config({"a": {"x": 1}}, {"a": {"y": 2}}), {"a": {"x": 1, "y": 2}})


if __name__ == "__main__":
    unittest.main()
'''


class CEEProBenchmark:
    """10 realistic large-repo tasks across a 43-file workspace (pairs with CEE-Mini -> CEE-20)."""

    def create_workspace(self, target_dir: Path) -> None:
        """Materialize the 43-file platform_app workspace inside target_dir."""
        for rel, content in _build_platform_files().items():
            fpath = target_dir / rel
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text(content, encoding="utf-8")

    def tasks(self) -> list[BenchmarkTask]:
        """Return 10 realistic multi-file / long-repo engineering tasks."""
        return [
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="pro_01_unused_imports",
                    description="Remove unused imports in platform_app/services/audit_pipeline.py",
                    target_files=["platform_app/services/audit_pipeline.py"],
                    test_command=[sys.executable, "-m", "unittest", "tests/test_platform_smoke.py", "-v"],
                ),
                category="refactoring",
                difficulty="deterministic",
                expected_files=["platform_app/services/audit_pipeline.py"],
                reference_edits={
                    "platform_app/services/audit_pipeline.py": _AUDIT_PIPELINE_PY.replace("import os\nimport uuid\n", ""),
                },
            ),
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="pro_02_parse_env_bool",
                    description="Fix parse_env_bool in platform_app/core/config_loader.py so 'true'/'1'/'yes'/'on' return True, 'false'/'0'/'no'/'off'/'' return False, and unrecognized strings raise ValueError.",
                    target_files=["platform_app/core/config_loader.py"],
                    test_command=[
                        sys.executable, "-c",
                        (
                            "from platform_app.core.config_loader import parse_env_bool; "
                            "assert parse_env_bool('false') is False; "
                            "assert parse_env_bool('0') is False; "
                            "assert parse_env_bool('YES') is True; "
                            "assert parse_env_bool(None, True) is True; "
                            "ok=False\ntry:\n parse_env_bool('maybe')\nexcept ValueError:\n ok=True\nassert ok"
                        ),
                    ],
                ),
                category="debugging",
                difficulty="easy",
                expected_files=["platform_app/core/config_loader.py"],
                reference_edits={
                    "platform_app/core/config_loader.py": _CONFIG_LOADER_PY.replace(
                        'def parse_env_bool(raw: str | bool | None, default: bool = False) -> bool:\n'
                        '    """BUG: treats \'false\', \'0\', \'no\' strings as True via bool(raw)."""\n'
                        '    if raw is None:\n'
                        '        return default\n'
                        '    if isinstance(raw, bool):\n'
                        '        return raw\n'
                        '    return bool(raw.strip())',
                        'def parse_env_bool(raw: str | bool | None, default: bool = False) -> bool:\n'
                        '    """Parse common truthy/falsy env strings strictly."""\n'
                        '    if raw is None:\n'
                        '        return default\n'
                        '    if isinstance(raw, bool):\n'
                        '        return raw\n'
                        '    norm = raw.strip().lower()\n'
                        '    if norm in ("1", "true", "yes", "on"):\n'
                        '        return True\n'
                        '    if norm in ("0", "false", "no", "off", ""):\n'
                        '        return False\n'
                        '    raise ValueError(f"Invalid boolean string: {raw!r}")',
                    ),
                },
            ),
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="pro_03_circuit_breaker",
                    description="Fix CircuitBreaker.allow_request in platform_app/core/circuit_breaker.py so an open breaker transitions to half_open after recovery_sec elapses.",
                    target_files=["platform_app/core/circuit_breaker.py"],
                    test_command=[
                        sys.executable, "-c",
                        (
                            "from platform_app.core.circuit_breaker import CircuitBreaker; "
                            "cb = CircuitBreaker(2, 5.0); "
                            "cb.record_failure(1.0); cb.record_failure(2.0); "
                            "assert cb.state == 'open' and cb.allow_request(4.0) is False; "
                            "assert cb.allow_request(7.0) is True and cb.state == 'half_open'"
                        ),
                    ],
                ),
                category="algorithm",
                difficulty="medium",
                expected_files=["platform_app/core/circuit_breaker.py"],
                reference_edits={
                    "platform_app/core/circuit_breaker.py": _CIRCUIT_BREAKER_PY.replace(
                        '    def allow_request(self, now_ts: float) -> bool:\n'
                        '        """BUG: never transitions open -> half_open after recovery_sec elapses."""\n'
                        '        if self.state == "closed":\n'
                        '            return True\n'
                        '        if self.state == "open":\n'
                        '            return False\n'
                        '        return True',
                        '    def allow_request(self, now_ts: float) -> bool:\n'
                        '        """Allow closed/half_open requests and transition open -> half_open after recovery_sec."""\n'
                        '        if self.state == "closed":\n'
                        '            return True\n'
                        '        if self.state == "open":\n'
                        '            if self._opened_at is not None and (now_ts - self._opened_at) >= self.recovery_sec:\n'
                        '                self.state = "half_open"\n'
                        '                return True\n'
                        '            return False\n'
                        '        return True',
                    ),
                },
            ),
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="pro_04_token_bucket",
                    description="Fix TokenBucket.consume in platform_app/core/token_bucket.py to clamp elapsed >= 0 and cap refilled tokens at self.capacity.",
                    target_files=["platform_app/core/token_bucket.py"],
                    test_command=[
                        sys.executable, "-c",
                        (
                            "from platform_app.core.token_bucket import TokenBucket; "
                            "tb = TokenBucket(10.0, 2.0, start_ts=10.0); "
                            "assert tb.consume(6.0, 5.0) is True and tb.tokens == 4.0; "
                            "assert tb.consume(10.0, 100.0) is True and tb.tokens == 0.0"
                        ),
                    ],
                ),
                category="debugging",
                difficulty="medium",
                expected_files=["platform_app/core/token_bucket.py"],
                reference_edits={
                    "platform_app/core/token_bucket.py": _TOKEN_BUCKET_PY.replace(
                        "        elapsed = now_ts - self._last_ts\n"
                        "        self.tokens = self.tokens + elapsed * self.rate_per_sec\n"
                        "        self._last_ts = now_ts",
                        "        elapsed = max(0.0, now_ts - self._last_ts)\n"
                        "        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_sec)\n"
                        "        if now_ts > self._last_ts:\n"
                        "            self._last_ts = now_ts",
                    ),
                },
            ),
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="pro_05_rbac_security",
                    description="Fix authorize_token in platform_app/auth/rbac.py (which calls decode_signed_token in jwt_codec.py) so invalid/non-string/unknown roles safely return False instead of raising KeyError.",
                    target_files=["platform_app/auth/rbac.py"],
                    test_command=[
                        sys.executable, "-c",
                        (
                            "from platform_app.auth.jwt_codec import encode_signed_token; "
                            "from platform_app.auth.rbac import authorize_token; "
                            "t1 = encode_signed_token({'role': 'editor'}, 'sec'); "
                            "t2 = encode_signed_token({'role': 'super_unknown'}, 'sec'); "
                            "t3 = encode_signed_token({'role': 123}, 'sec'); "
                            "assert authorize_token(t1, 'sec', 'write') is True; "
                            "assert authorize_token(t1, 'sec', 'delete') is False; "
                            "assert authorize_token(t2, 'sec', 'read') is False; "
                            "assert authorize_token(t3, 'sec', 'read') is False"
                        ),
                    ],
                ),
                category="security",
                difficulty="medium",
                expected_files=["platform_app/auth/rbac.py", "platform_app/auth/jwt_codec.py"],
                reference_edits={
                    "platform_app/auth/rbac.py": _RBAC_PY.replace(
                        '    claims = decode_signed_token(token, secret)\n'
                        '    role = claims.get("role", "")\n'
                        '    perms = ROLE_PERMISSIONS[str(role)]\n'
                        '    return required_perm in perms',
                        '    claims = decode_signed_token(token, secret)\n'
                        '    role = claims.get("role")\n'
                        '    if not isinstance(role, str):\n'
                        '        return False\n'
                        '    perms = ROLE_PERMISSIONS.get(role, frozenset())\n'
                        '    return required_perm in perms',
                    ),
                },
            ),
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="pro_06_ttl_store",
                    description="Fix TTLStore.get in platform_app/storage/kv_store.py so expired entries (exp is not None and now_ts >= exp) are deleted and return None.",
                    target_files=["platform_app/storage/kv_store.py"],
                    test_command=[
                        sys.executable, "-c",
                        (
                            "from platform_app.storage.kv_store import TTLStore; "
                            "s = TTLStore(); s.put('k', 'v', ttl_sec=5.0, now_ts=10.0); "
                            "assert s.get('k', now_ts=14.9) == 'v'; "
                            "assert s.get('k', now_ts=15.0) is None and 'k' not in s._items"
                        ),
                    ],
                ),
                category="debugging",
                difficulty="easy",
                expected_files=["platform_app/storage/kv_store.py"],
                reference_edits={
                    "platform_app/storage/kv_store.py": _KV_STORE_PY.replace(
                        "        val, _exp = entry\n        return val",
                        "        val, exp = entry\n"
                        "        if exp is not None and now_ts >= exp:\n"
                        "            del self._items[key]\n"
                        "            return None\n"
                        "        return val",
                    ),
                },
            ),
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="pro_07_pending_migrations",
                    description="Fix pending_migrations in platform_app/storage/migration_plan.py to preserve the exact order of available migrations not yet applied.",
                    target_files=["platform_app/storage/migration_plan.py"],
                    test_command=[
                        sys.executable, "-c",
                        (
                            "from platform_app.storage.migration_plan import pending_migrations; "
                            "assert pending_migrations(['001'], ['003', '001', '002', '004']) == ['003', '002', '004']"
                        ),
                    ],
                ),
                category="debugging",
                difficulty="easy",
                expected_files=["platform_app/storage/migration_plan.py"],
                reference_edits={
                    "platform_app/storage/migration_plan.py": _MIGRATION_PLAN_PY.replace(
                        "    return list(set(available) - set(applied))",
                        "    applied_set = set(applied)\n    return [m for m in available if m not in applied_set]",
                    ),
                },
            ),
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="pro_08_webhook_pattern",
                    description="Fix match_event_pattern in platform_app/services/webhook_router.py so 'orders.*' matches 'orders.created' and 'orders.item.added' but NOT 'orders_v2.created'.",
                    target_files=["platform_app/services/webhook_router.py"],
                    test_command=[
                        sys.executable, "-c",
                        (
                            "from platform_app.services.webhook_router import match_event_pattern; "
                            "assert match_event_pattern('orders.*', 'orders.created') is True; "
                            "assert match_event_pattern('orders.*', 'orders.item.added') is True; "
                            "assert match_event_pattern('orders.*', 'orders_v2.created') is False; "
                            "assert match_event_pattern('orders.*', 'orders') is False"
                        ),
                    ],
                ),
                category="security",
                difficulty="medium",
                expected_files=["platform_app/services/webhook_router.py"],
                reference_edits={
                    "platform_app/services/webhook_router.py": _WEBHOOK_ROUTER_PY.replace(
                        '        prefix = pattern[:-2]\n        return event_name.startswith(prefix)',
                        '        prefix = pattern[:-1]  # keeps trailing dot boundary\n        return event_name.startswith(prefix)',
                    ),
                },
            ),
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="pro_09_scheduler_priority",
                    description="Fix select_next_jobs in platform_app/services/task_scheduler.py to filter status=='ready' jobs, sort descending by priority (ties broken ascending by id), and validate max_jobs >= 0.",
                    target_files=["platform_app/services/task_scheduler.py"],
                    test_command=[
                        sys.executable, "-c",
                        (
                            "from platform_app.services.task_scheduler import select_next_jobs; "
                            "jobs = [{'id':'b','priority':10,'status':'ready'}, {'id':'a','priority':10,'status':'ready'}, {'id':'c','priority':99,'status':'done'}, {'id':'d','priority':5,'status':'ready'}]; "
                            "assert select_next_jobs(jobs, 2) == ['a', 'b']; "
                            "assert select_next_jobs(jobs, 0) == []; "
                            "ok=False\ntry:\n select_next_jobs(jobs, -1)\nexcept ValueError:\n ok=True\nassert ok"
                        ),
                    ],
                ),
                category="algorithm",
                difficulty="hard",
                expected_files=["platform_app/services/task_scheduler.py"],
                reference_edits={
                    "platform_app/services/task_scheduler.py": _TASK_SCHEDULER_PY.replace(
                        '    ordered = sorted(jobs, key=lambda j: int(j.get("priority", 0)))\n'
                        '    return [str(j["id"]) for j in ordered[:max_jobs]]',
                        '    if max_jobs < 0:\n'
                        '        raise ValueError("max_jobs must be non-negative")\n'
                        '    ready = [j for j in jobs if j.get("status") == "ready"]\n'
                        '    ordered = sorted(ready, key=lambda j: (-int(j.get("priority", 0)), str(j.get("id", ""))))\n'
                        '    return [str(j["id"]) for j in ordered[:max_jobs]]',
                    ),
                },
            ),
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="pro_10_retry_cap",
                    description="Fix next_retry_delay in platform_app/core/retry_policy.py to reject negative attempt/base/cap with ValueError and cap returned delay at cap.",
                    target_files=["platform_app/core/retry_policy.py"],
                    test_command=[
                        sys.executable, "-c",
                        (
                            "from platform_app.core.retry_policy import next_retry_delay; "
                            "assert next_retry_delay(0, 0.5, 2.0) == 0.5; "
                            "assert next_retry_delay(5, 0.5, 2.0) == 2.0; "
                            "ok=False\ntry:\n next_retry_delay(-1)\nexcept ValueError:\n ok=True\nassert ok"
                        ),
                    ],
                ),
                category="algorithm",
                difficulty="hard",
                expected_files=["platform_app/core/retry_policy.py"],
                reference_edits={
                    "platform_app/core/retry_policy.py": _RETRY_POLICY_PY.replace(
                        "    return base * (2 ** attempt)",
                        '    if attempt < 0 or base < 0 or cap < 0:\n'
                        '        raise ValueError("attempt, base, and cap must be non-negative")\n'
                        '    return min(cap, base * (2 ** attempt))',
                    ),
                },
            ),
        ]
