"""CEE-Mini: Reproducible 10-task multi-module repository benchmark for CODEFORGE."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from codeforge.config import DEFAULT_TIERS
from codeforge.core.state import StrategyTier, TaskSpec
from codeforge.models.adapters import ScriptedModelAdapter, TieredModelRegistry
from codeforge.models.base import ModelRequest


@dataclass(frozen=True)
class BenchmarkTask:
    """Single reproducible engineering task with expected files, difficulty, and reference patch."""

    spec: TaskSpec
    category: str
    difficulty: str  # "deterministic" | "easy" | "medium" | "hard"
    expected_files: list[str]
    reference_edits: dict[str, str]
    distractor_files: list[str] = field(default_factory=list)


_INITIAL_REPO_FILES: dict[str, str] = {
    "shop/__init__.py": '"""Sample multi-module e-commerce & workflow package for CEE-Mini."""\n',
    "tests/__init__.py": "",
    "shop/billing.py": '''"""Billing tax and invoice calculations."""


def compute_tax_amount(subtotal: float, rate: float) -> float:
    """Compute sales tax rounded to 2 decimal places."""
    if subtotal < 0 or rate < 0:
        raise ValueError("subtotal and rate must be non-negative")
    return round(subtotal * rate, 2)


def format_invoice_total(subtotal: float, rate: float) -> str:
    """Return formatted total string including tax."""
    tax = compute_tax_amount(subtotal, rate)
    return f"${subtotal + tax:.2f}"
''',
    "shop/checkout.py": '''"""Checkout flow combining discounts and billing."""

import os
import math
from shop.billing import compute_tax_amount
from shop.discounts import apply_coupon


def calculate_checkout_total(subtotal: float, tax_rate: float, coupon_pct: float = 0.0) -> float:
    """Apply coupon then compute tax and return grand total."""
    discounted = apply_coupon(subtotal, coupon_pct)
    tax = compute_tax_amount(discounted, tax_rate)
    return round(discounted + tax, 2)
''',
    "shop/discounts.py": '''"""Coupon and promotional discount utilities."""


def apply_coupon(subtotal: float, coupon_pct: float) -> float:
    """Apply percentage discount; BUG: allows >100% coupon and negative subtotal."""
    return round(subtotal - (subtotal * (coupon_pct / 100.0)), 2)
''',
    "shop/pagination.py": '''"""Cursor and page offset pagination helper."""


def paginate(items: list, page: int, page_size: int) -> list:
    """Slice items for 1-based page; BUG: uses 0-based page offset and ignores invalid page_size."""
    start = page * page_size
    end = start + page_size
    return items[start:end]
''',
    "shop/rate_limiter.py": '''"""Sliding-window rate limiter."""


class SlidingWindowLimiter:
    """Allow up to max_requests inside window_sec."""

    def __init__(self, max_requests: int, window_sec: float) -> None:
        self.max_requests = max_requests
        self.window_sec = window_sec
        self._hits: dict[str, list[float]] = {}

    def allow(self, client_id: str, now_ts: float) -> bool:
        """BUG: keeps expired timestamps equal to cutoff and forgets to append hit consistently."""
        bucket = self._hits.setdefault(client_id, [])
        cutoff = now_ts - self.window_sec
        bucket = [t for t in bucket if t >= cutoff]
        self._hits[client_id] = bucket
        if len(bucket) > self.max_requests:
            return False
        bucket.append(now_ts)
        return True
''',
    "shop/lru_cache.py": '''"""Bounded LRU cache implementation."""

from collections import OrderedDict


class LRUCache:
    """Fixed-capacity LRU cache; BUG: get() fails to refresh recency."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._data: OrderedDict[str, object] = OrderedDict()

    def get(self, key: str):
        if key not in self._data:
            return None
        return self._data[key]

    def put(self, key: str, value: object) -> None:
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = value
        if len(self._data) > self.capacity:
            self._data.popitem(last=False)
''',
    "shop/query_builder.py": '''"""SQL query builder for reporting tables."""


def build_select_query(table: str, columns: list[str], limit: int = 50) -> str:
    """BUG: accepts unsanitized table/column names vulnerable to SQL injection."""
    cols = ", ".join(columns) if columns else "*"
    return f"SELECT {cols} FROM {table} LIMIT {limit}"
''',
    "shop/retry.py": '''"""Exponential backoff calculator."""


def compute_backoff_delays(max_attempts: int, base_delay: float, max_delay: float) -> list[float]:
    """BUG: ignores max_attempts <= 0 and misses max_delay cap."""
    delays = []
    for attempt in range(max_attempts):
        delays.append(base_delay * (2 ** attempt))
    return delays
''',
    "shop/dag.py": '''"""Dependency DAG topological sorter."""


def topological_sort(graph: dict[str, list[str]]) -> list[str]:
    """Return topological order; BUG: loops infinitely or misses cycle detection."""
    in_deg = {node: 0 for node in graph}
    for deps in graph.values():
        for d in deps:
            in_deg.setdefault(d, 0)
            in_deg[d] += 1

    queue = sorted(n for n, deg in in_deg.items() if deg == 0)
    order: list[str] = []
    while queue:
        cur = queue.pop(0)
        order.append(cur)
        for nxt in graph.get(cur, []):
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                queue.append(nxt)
    return order
''',
    "shop/inventory.py": '''"""In-memory inventory store."""


class InventoryStore:
    def __init__(self, stock: dict[str, int]) -> None:
        self.stock = dict(stock)

    def reserve(self, sku: str, qty: int) -> None:
        if qty <= 0 or self.stock.get(sku, 0) < qty:
            raise ValueError(f"Insufficient stock for {sku}")
        self.stock[sku] -= qty
''',
    "shop/order_service.py": '''"""Transactional order placement service."""

from shop.inventory import InventoryStore


def place_batch_order(store: InventoryStore, items: list[tuple[str, int]]) -> list[str]:
    """BUG: mutates store partially if second item lacks stock instead of atomic rollback."""
    reserved: list[str] = []
    for sku, qty in items:
        store.reserve(sku, qty)
        reserved.append(sku)
    return reserved
''',
    "shop/reporting.py": '''"""Unrelated reporting formatting helpers (noise file for retrieval testing)."""


def summarize_csv_rows(rows: list[dict[str, str]]) -> int:
    return len(rows)


def render_markdown_badge(label: str, value: str) -> str:
    return f"[{label}: {value}]"
''',
    "shop/notifications.py": '''"""Unrelated notification formatter (noise file for retrieval testing)."""


def format_email_subject(order_id: str) -> str:
    return f"Order confirmation #{order_id}"
''',
    "tests/test_shop.py": '''"""Verification suite for CEE-Mini."""

import unittest

from shop.billing import compute_tax_amount, format_invoice_total
from shop.checkout import calculate_checkout_total
from shop.dag import topological_sort
from shop.discounts import apply_coupon
from shop.inventory import InventoryStore
from shop.lru_cache import LRUCache
from shop.order_service import place_batch_order
from shop.pagination import paginate
from shop.query_builder import build_select_query
from shop.rate_limiter import SlidingWindowLimiter
from shop.retry import compute_backoff_delays


class TestBillingAndCheckout(unittest.TestCase):
    def test_tax_and_checkout(self):
        self.assertEqual(compute_tax_amount(100.0, 0.1), 10.0)
        self.assertEqual(format_invoice_total(50.0, 0.2), "$60.00")
        self.assertEqual(calculate_checkout_total(100.0, 0.1, 20.0), 88.0)


if __name__ == "__main__":
    unittest.main()
''',
}


class CEEMiniBenchmark:
    """Creates isolated reproducible benchmark repos and supplies the 10 CEE-Mini tasks."""

    def create_workspace(self, target_dir: Path) -> None:
        """Materialize a fresh copy of the CEE-Mini repository into target_dir."""
        for rel, content in _INITIAL_REPO_FILES.items():
            fpath = target_dir / rel
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text(content, encoding="utf-8")

    def tasks(self) -> list[BenchmarkTask]:
        """Return the 10 reproducible CEE-Mini tasks with hidden per-task tests and reference patches."""
        return [
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="cee_01_rename_tax",
                    description="Rename compute_tax_amount to calculate_tax_amount",
                    test_command=[sys.executable, "-m", "unittest", "tests/test_shop.py", "-v"],
                ),
                category="refactoring",
                difficulty="deterministic",
                expected_files=["shop/billing.py", "shop/checkout.py", "tests/test_shop.py"],
                reference_edits={
                    "shop/billing.py": _INITIAL_REPO_FILES["shop/billing.py"].replace("compute_tax_amount", "calculate_tax_amount"),
                    "shop/checkout.py": _INITIAL_REPO_FILES["shop/checkout.py"].replace("compute_tax_amount", "calculate_tax_amount"),
                    "tests/test_shop.py": _INITIAL_REPO_FILES["tests/test_shop.py"].replace("compute_tax_amount", "calculate_tax_amount"),
                },
            ),
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="cee_02_unused_imports",
                    description="Remove unused imports in shop/checkout.py",
                    target_files=["shop/checkout.py"],
                    test_command=[sys.executable, "-m", "unittest", "tests/test_shop.py", "-v"],
                ),
                category="refactoring",
                difficulty="deterministic",
                expected_files=["shop/checkout.py"],
                reference_edits={
                    "shop/checkout.py": _INITIAL_REPO_FILES["shop/checkout.py"].replace("import os\nimport math\n", ""),
                },
            ),
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="cee_03_pagination",
                    description="Fix paginate in shop/pagination.py so page is 1-based and invalid page or page_size raises ValueError.",
                    target_files=["shop/pagination.py"],
                    test_command=[
                        sys.executable,
                        "-c",
                        (
                            "from shop.pagination import paginate; "
                            "assert paginate([1,2,3,4,5], 1, 2) == [1,2]; "
                            "assert paginate([1,2,3,4,5], 2, 2) == [3,4]; "
                            "assert paginate([], 1, 3) == []; "
                            "ok=False\n"
                            "try:\n paginate([1], 0, 2)\nexcept ValueError:\n ok=True\n"
                            "assert ok"
                        ),
                    ],
                ),
                category="debugging",
                difficulty="easy",
                expected_files=["shop/pagination.py"],
                reference_edits={
                    "shop/pagination.py": '''"""Cursor and page offset pagination helper."""


def paginate(items: list, page: int, page_size: int) -> list:
    """Slice items for 1-based page."""
    if page < 1 or page_size < 1:
        raise ValueError("page and page_size must be >= 1")
    start = (page - 1) * page_size
    return items[start : start + page_size]
'''
                },
            ),
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="cee_04_rate_limiter",
                    description="Fix SlidingWindowLimiter.allow in shop/rate_limiter.py to prune timestamps <= cutoff and enforce max_requests accurately.",
                    target_files=["shop/rate_limiter.py"],
                    test_command=[
                        sys.executable,
                        "-c",
                        (
                            "from shop.rate_limiter import SlidingWindowLimiter; "
                            "lim = SlidingWindowLimiter(2, 10.0); "
                            "assert lim.allow('u1', 1.0) is True; "
                            "assert lim.allow('u1', 2.0) is True; "
                            "assert lim.allow('u1', 3.0) is False; "
                            "assert lim.allow('u1', 11.0) is True"
                        ),
                    ],
                ),
                category="algorithm",
                difficulty="medium",
                expected_files=["shop/rate_limiter.py"],
                reference_edits={
                    "shop/rate_limiter.py": '''"""Sliding-window rate limiter."""


class SlidingWindowLimiter:
    """Allow up to max_requests inside window_sec."""

    def __init__(self, max_requests: int, window_sec: float) -> None:
        self.max_requests = max_requests
        self.window_sec = window_sec
        self._hits: dict[str, list[float]] = {}

    def allow(self, client_id: str, now_ts: float) -> bool:
        """Return True and record hit if client_id stays within max_requests inside window."""
        cutoff = now_ts - self.window_sec
        bucket = [t for t in self._hits.get(client_id, []) if t > cutoff]
        if len(bucket) >= self.max_requests:
            self._hits[client_id] = bucket
            return False
        bucket.append(now_ts)
        self._hits[client_id] = bucket
        return True
'''
                },
            ),
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="cee_05_discounts",
                    description="Fix apply_coupon in shop/discounts.py and verify calculate_checkout_total in shop/checkout.py rejects negative subtotals and clamps/validates coupon_pct in [0, 100].",
                    target_files=["shop/discounts.py"],
                    test_command=[
                        sys.executable,
                        "-c",
                        (
                            "from shop.checkout import calculate_checkout_total; "
                            "from shop.discounts import apply_coupon; "
                            "assert apply_coupon(100.0, 25.0) == 75.0; "
                            "assert calculate_checkout_total(100.0, 0.1, 20.0) == 88.0; "
                            "ok=False\n"
                            "try:\n apply_coupon(100.0, 120.0)\nexcept ValueError:\n ok=True\n"
                            "assert ok"
                        ),
                    ],
                ),
                category="multi_file",
                difficulty="easy",
                expected_files=["shop/discounts.py", "shop/checkout.py"],
                reference_edits={
                    "shop/discounts.py": '''"""Coupon and promotional discount utilities."""


def apply_coupon(subtotal: float, coupon_pct: float) -> float:
    """Apply percentage discount validated in [0, 100] to non-negative subtotal."""
    if subtotal < 0:
        raise ValueError("subtotal must be non-negative")
    if coupon_pct < 0 or coupon_pct > 100:
        raise ValueError("coupon_pct must be between 0 and 100")
    return round(subtotal * (1.0 - coupon_pct / 100.0), 2)
'''
                },
            ),
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="cee_06_lru_cache",
                    description="Fix LRUCache.get in shop/lru_cache.py so accessing an existing key refreshes its LRU recency in O(1).",
                    target_files=["shop/lru_cache.py"],
                    test_command=[
                        sys.executable,
                        "-c",
                        (
                            "from shop.lru_cache import LRUCache; "
                            "c = LRUCache(2); c.put('a', 1); c.put('b', 2); "
                            "assert c.get('a') == 1; c.put('c', 3); "
                            "assert c.get('b') is None and c.get('a') == 1 and c.get('c') == 3"
                        ),
                    ],
                ),
                category="optimization",
                difficulty="medium",
                expected_files=["shop/lru_cache.py"],
                reference_edits={
                    "shop/lru_cache.py": '''"""Bounded LRU cache implementation."""

from collections import OrderedDict


class LRUCache:
    """Fixed-capacity LRU cache using OrderedDict."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._data: OrderedDict[str, object] = OrderedDict()

    def get(self, key: str):
        if key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key: str, value: object) -> None:
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = value
        if len(self._data) > self.capacity:
            self._data.popitem(last=False)
'''
                },
            ),
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="cee_07_sql_guard",
                    description="Harden build_select_query in shop/query_builder.py to validate SQL identifiers and positive integer limit against SQL injection.",
                    target_files=["shop/query_builder.py"],
                    test_command=[
                        sys.executable,
                        "-c",
                        (
                            "from shop.query_builder import build_select_query; "
                            "assert build_select_query('orders', ['id', 'total'], 10) == 'SELECT id, total FROM orders LIMIT 10'; "
                            "ok=False\n"
                            "try:\n build_select_query('orders; DROP TABLE users', ['id'])\nexcept ValueError:\n ok=True\n"
                            "assert ok"
                        ),
                    ],
                ),
                category="security",
                difficulty="medium",
                expected_files=["shop/query_builder.py"],
                reference_edits={
                    "shop/query_builder.py": '''"""SQL query builder for reporting tables."""

import re

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def build_select_query(table: str, columns: list[str], limit: int = 50) -> str:
    """Safely build a SELECT query after strict identifier and limit validation."""
    if not _IDENT_RE.match(table):
        raise ValueError(f"Unsafe table identifier: {table!r}")
    for col in columns:
        if not _IDENT_RE.match(col):
            raise ValueError(f"Unsafe column identifier: {col!r}")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1 or limit > 10000:
        raise ValueError("limit must be an int in [1, 10000]")
    cols = ", ".join(columns) if columns else "*"
    return f"SELECT {cols} FROM {table} LIMIT {limit}"
'''
                },
            ),
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="cee_08_retry_backoff",
                    description="Fix compute_backoff_delays in shop/retry.py to validate inputs and cap each delay at max_delay.",
                    target_files=["shop/retry.py"],
                    test_command=[
                        sys.executable,
                        "-c",
                        (
                            "from shop.retry import compute_backoff_delays; "
                            "assert compute_backoff_delays(0, 1.0, 5.0) == []; "
                            "assert compute_backoff_delays(4, 1.0, 5.0) == [1.0, 2.0, 4.0, 5.0]"
                        ),
                    ],
                ),
                category="algorithm",
                difficulty="easy",
                expected_files=["shop/retry.py"],
                reference_edits={
                    "shop/retry.py": '''"""Exponential backoff calculator."""


def compute_backoff_delays(max_attempts: int, base_delay: float, max_delay: float) -> list[float]:
    """Compute bounded exponential backoff schedule."""
    if max_attempts <= 0:
        return []
    if base_delay < 0 or max_delay < 0:
        raise ValueError("delays must be non-negative")
    return [min(max_delay, base_delay * (2 ** attempt)) for attempt in range(max_attempts)]
'''
                },
            ),
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="cee_09_dag_cycle",
                    description="Fix topological_sort in shop/dag.py to raise ValueError when the dependency graph contains a cycle and preserve deterministic ordering.",
                    target_files=["shop/dag.py"],
                    test_command=[
                        sys.executable,
                        "-c",
                        (
                            "from shop.dag import topological_sort; "
                            "assert topological_sort({'a': ['b'], 'b': ['c'], 'c': []}) == ['a', 'b', 'c']; "
                            "ok=False\n"
                            "try:\n topological_sort({'a': ['b'], 'b': ['a']})\nexcept ValueError:\n ok=True\n"
                            "assert ok"
                        ),
                    ],
                ),
                category="algorithm",
                difficulty="hard",
                expected_files=["shop/dag.py"],
                reference_edits={
                    "shop/dag.py": '''"""Dependency DAG topological sorter."""

import heapq


def topological_sort(graph: dict[str, list[str]]) -> list[str]:
    """Return deterministic topological order or raise ValueError on cycles."""
    in_deg: dict[str, int] = {node: 0 for node in graph}
    for deps in graph.values():
        for d in deps:
            in_deg.setdefault(d, 0)
            in_deg[d] += 1

    heap = [n for n, deg in in_deg.items() if deg == 0]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        cur = heapq.heappop(heap)
        order.append(cur)
        for nxt in graph.get(cur, []):
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                heapq.heappush(heap, nxt)
    if len(order) != len(in_deg):
        raise ValueError("Cycle detected in dependency graph")
    return order
'''
                },
            ),
            BenchmarkTask(
                spec=TaskSpec(
                    task_id="cee_10_atomic_order",
                    description="Fix place_batch_order in shop/order_service.py using InventoryStore in shop/inventory.py so failed reservations leave inventory stock completely unchanged.",
                    target_files=["shop/order_service.py"],
                    test_command=[
                        sys.executable,
                        "-c",
                        (
                            "from shop.inventory import InventoryStore; "
                            "from shop.order_service import place_batch_order; "
                            "s = InventoryStore({'a': 2, 'b': 1}); "
                            "ok=False\n"
                            "try:\n place_batch_order(s, [('a', 2), ('b', 5)])\nexcept ValueError:\n ok=True\n"
                            "assert ok and s.stock == {'a': 2, 'b': 1}; "
                            "assert place_batch_order(s, [('a', 1), ('b', 1)]) == ['a', 'b'] and s.stock == {'a': 1, 'b': 0}"
                        ),
                    ],
                ),
                category="multi_file",
                difficulty="hard",
                expected_files=["shop/order_service.py", "shop/inventory.py"],
                reference_edits={
                    "shop/order_service.py": '''"""Transactional order placement service."""

from shop.inventory import InventoryStore


def place_batch_order(store: InventoryStore, items: list[tuple[str, int]]) -> list[str]:
    """Atomically reserve all items or roll back completely on any failure."""
    snapshot = dict(store.stock)
    reserved: list[str] = []
    try:
        for sku, qty in items:
            store.reserve(sku, qty)
            reserved.append(sku)
    except Exception:
        store.stock = snapshot
        raise
    return reserved
'''
                },
            ),
        ]


def build_calibrated_simulation_registry(tasks: list[BenchmarkTask]) -> TieredModelRegistry:
    """Build a realistic tiered simulation registry for controlled routing ablations.

    Calibrated behavior:
    - small_model: solves easy tasks on attempt 0; makes a syntax or edge-case mistake on
      medium tasks (requiring static-gate / execution-guided repair on attempt 1); fails hard tasks.
    - medium_model: solves easy & medium on attempt 0; solves hard after execution feedback on attempt 1.
    - strong_model: solves easy, medium, and hard on attempt 0 at ~16x higher token pricing.
    """
    task_map = {t.spec.task_id: t for t in tasks}

    def respond_small(req: ModelRequest) -> str:
        bt = task_map[req.task_id]
        if bt.difficulty in ("deterministic", "easy"):
            return _format_edits(bt.reference_edits, "Direct fix by compact 1.5B model")
        if bt.difficulty == "medium":
            if req.attempt == 0:
                # Simulate initial syntax or off-by-one mistake caught by static gate / execution
                broken = _make_broken_variant(bt.reference_edits, syntax_bug=(bt.spec.task_id == "cee_07_sql_guard"))
                return _format_edits(broken, "Initial 1.5B draft before execution feedback")
            return _format_edits(bt.reference_edits, "Repaired using localized traceback & static gate")
        # Hard tasks exceed small model capability even across repair iterations
        broken = _make_broken_variant(bt.reference_edits, syntax_bug=False)
        return _format_edits(broken, "Small model partial attempt on hard multi-step reasoning")

    def respond_medium(req: ModelRequest) -> str:
        bt = task_map[req.task_id]
        if bt.difficulty in ("deterministic", "easy", "medium"):
            return _format_edits(bt.reference_edits, "Direct solution by 7B model")
        if req.attempt == 0:
            broken = _make_broken_variant(bt.reference_edits, syntax_bug=False)
            return _format_edits(broken, "Initial 7B attempt missing edge invariant")
        return _format_edits(bt.reference_edits, "Repaired by 7B model using execution surprise signal")

    def respond_strong(req: ModelRequest) -> str:
        bt = task_map[req.task_id]
        return _format_edits(bt.reference_edits, "Verified first-pass synthesis by 32B flagship tier")

    return TieredModelRegistry(
        {
            StrategyTier.SMALL_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["small_model"], respond_small),
            StrategyTier.MEDIUM_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["medium_model"], respond_medium),
            StrategyTier.STRONG_MODEL: ScriptedModelAdapter(DEFAULT_TIERS["strong_model"], respond_strong),
        }
    )


def _format_edits(edits: dict[str, str], reasoning: str) -> str:
    payload = {
        "reasoning": reasoning,
        "edits": [
            {"path": path, "new_content": content, "rationale": reasoning}
            for path, content in edits.items()
        ],
    }
    return json.dumps(payload)


def _make_broken_variant(edits: dict[str, str], syntax_bug: bool) -> dict[str, str]:
    out: dict[str, str] = {}
    for path, content in edits.items():
        if syntax_bug:
            out[path] = content + "\n    invalid syntax here ???\n"
            continue

        mutated = content.replace("raise ValueError(", "return None  # missed validation; raise ValueError(", 1)
        if mutated == content:
            mutated = content.replace("snapshot = dict(store.stock)", "snapshot = store.stock  # shallow alias bug", 1)
        if mutated == content:
            mutated = content.replace("if t > cutoff", "if t >= cutoff", 1)
        if mutated == content:
            mutated = content.replace("        self._data.move_to_end(key)\n        return self._data[key]", "        return self._data[key]", 1)
        if mutated == content:
            mutated = content.replace("if self.state == \"open\":\n            if self._opened_at is not None", "if False:\n            if self._opened_at is not None", 1)
        if mutated == content:
            mutated = content.replace("elapsed = max(0.0, now_ts - self._last_ts)", "elapsed = now_ts - self._last_ts", 1)
        if mutated == content:
            mutated = content.replace("if not isinstance(role, str):", "if False:", 1)
        if mutated == content:
            mutated = content.replace("prefix = pattern[:-1]", "prefix = pattern[:-2]", 1)
        if mutated == content:
            mutated = content.replace("return None", "return []", 1)
        if mutated == content:
            # Generic fallback: inject a failing return on the first function body
            mutated = content.replace("return ", "return None  # simulated logic error; ", 1)
        out[path] = mutated
    return out
