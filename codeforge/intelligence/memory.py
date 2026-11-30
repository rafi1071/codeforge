"""Three-tier SQLite Verified Experience Memory: Episodic, Procedural, and Structural."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from codeforge.core.state import FailureCategory


@dataclass(frozen=True)
class ProceduralStrategy:
    """Verified reusable repair strategy learned from past executions."""

    strategy_id: int
    intent: str
    failure_category: str
    pattern_keywords: str
    guidance: str
    verified_successes: int


class ExperienceMemory:
    """Persists verified engineering knowledge separately from unverified attempts."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS episodic_memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT NOT NULL,
                intent TEXT NOT NULL,
                strategy_used TEXT NOT NULL,
                failure_category TEXT NOT NULL,
                success INTEGER NOT NULL,
                cost_usd REAL NOT NULL,
                wall_time_sec REAL NOT NULL,
                summary TEXT NOT NULL,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS procedural_memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                intent TEXT NOT NULL,
                failure_category TEXT NOT NULL,
                pattern_keywords TEXT NOT NULL,
                guidance TEXT NOT NULL,
                verified_successes INTEGER NOT NULL DEFAULT 1,
                updated_at REAL NOT NULL,
                UNIQUE(intent, failure_category, pattern_keywords)
            );

            CREATE TABLE IF NOT EXISTS structural_memory (
                fact_key TEXT PRIMARY KEY,
                fact_value TEXT NOT NULL,
                verified INTEGER NOT NULL DEFAULT 1,
                updated_at REAL NOT NULL
            );
            """
        )
        self._conn.commit()

    def record_episode(
        self,
        task_id: str,
        intent: str,
        strategy_used: str,
        failure_category: FailureCategory,
        success: bool,
        cost_usd: float,
        wall_time_sec: float,
        summary: str,
    ) -> None:
        """Record an episode outcome in episodic memory."""
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO episodic_memory
                (task_id, intent, strategy_used, failure_category, success, cost_usd, wall_time_sec, summary, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    intent,
                    strategy_used,
                    failure_category.value,
                    1 if success else 0,
                    cost_usd,
                    wall_time_sec,
                    summary[:500],
                    time.time(),
                ),
            )

    def promote_verified_strategy(
        self,
        intent: str,
        prior_failure: FailureCategory,
        keywords: list[str],
        guidance: str,
    ) -> None:
        """Promote a repair strategy ONLY after verified test passage."""
        kw_key = ",".join(sorted(set(k.lower() for k in keywords[:5])))
        now = time.time()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO procedural_memory (intent, failure_category, pattern_keywords, guidance, verified_successes, updated_at)
                VALUES (?, ?, ?, ?, 1, ?)
                ON CONFLICT(intent, failure_category, pattern_keywords)
                DO UPDATE SET
                    verified_successes = procedural_memory.verified_successes + 1,
                    guidance = excluded.guidance,
                    updated_at = excluded.updated_at
                """,
                (intent, prior_failure.value, kw_key, guidance[:400], now),
            )

    def retrieve_strategies(
        self, intent: str, failure_category: FailureCategory | None = None, limit: int = 3
    ) -> list[ProceduralStrategy]:
        """Fetch top verified procedural repair strategies relevant to the current task/failure."""
        if failure_category and failure_category != FailureCategory.NONE:
            rows = self._conn.execute(
                """
                SELECT id, intent, failure_category, pattern_keywords, guidance, verified_successes
                FROM procedural_memory
                WHERE intent = ? OR failure_category = ?
                ORDER BY (failure_category = ?) DESC, verified_successes DESC, updated_at DESC
                LIMIT ?
                """,
                (intent, failure_category.value, failure_category.value, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT id, intent, failure_category, pattern_keywords, guidance, verified_successes
                FROM procedural_memory
                WHERE intent = ?
                ORDER BY verified_successes DESC, updated_at DESC
                LIMIT ?
                """,
                (intent, limit),
            ).fetchall()

        return [
            ProceduralStrategy(
                strategy_id=int(r["id"]),
                intent=str(r["intent"]),
                failure_category=str(r["failure_category"]),
                pattern_keywords=str(r["pattern_keywords"]),
                guidance=str(r["guidance"]),
                verified_successes=int(r["verified_successes"]),
            )
            for r in rows
        ]

    def set_structural_fact(self, key: str, value: object, verified: bool = True) -> None:
        """Persist a verified repository invariant or metadata fact."""
        encoded = json.dumps(value) if not isinstance(value, str) else value
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO structural_memory (fact_key, fact_value, verified, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(fact_key) DO UPDATE SET
                    fact_value = excluded.fact_value,
                    verified = excluded.verified,
                    updated_at = excluded.updated_at
                """,
                (key, encoded, 1 if verified else 0, time.time()),
            )

    def get_structural_facts(self) -> dict[str, str]:
        """Return verified structural facts about the workspace."""
        rows = self._conn.execute(
            "SELECT fact_key, fact_value FROM structural_memory WHERE verified = 1"
        ).fetchall()
        return {str(r["fact_key"]): str(r["fact_value"]) for r in rows}

    def stats(self) -> dict[str, int]:
        """Return record counts across episodic, procedural, and structural memory."""
        ep = self._conn.execute("SELECT COUNT(*) FROM episodic_memory").fetchone()[0]
        ep_ok = self._conn.execute("SELECT COUNT(*) FROM episodic_memory WHERE success = 1").fetchone()[0]
        pr = self._conn.execute("SELECT COUNT(*) FROM procedural_memory").fetchone()[0]
        st = self._conn.execute("SELECT COUNT(*) FROM structural_memory").fetchone()[0]
        return {
            "episodes": int(ep),
            "successful_episodes": int(ep_ok),
            "procedural_strategies": int(pr),
            "structural_facts": int(st),
        }
