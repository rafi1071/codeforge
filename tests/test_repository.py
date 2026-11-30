"""Tests for repository scanning, AST parsing, SQLite+FTS5 graph store, and A/B/C retrieval."""

import tempfile
import unittest
from pathlib import Path

from codeforge.core.state import TaskSpec
from codeforge.core.task_parser import TaskParser
from codeforge.repository.parser import PythonASTParser
from codeforge.repository.retriever import RepositoryRetriever
from codeforge.repository.store import RepositoryGraphStore


class TestRepositoryEngine(unittest.TestCase):
    def test_ast_parser_and_syntax_fallback(self) -> None:
        parser = PythonASTParser()
        ok_src = (
            "from pkg.utils import helper\n\n"
            "class Service:\n"
            "    def run(self, x: int) -> int:\n"
            "        return helper(x)\n"
        )
        parsed = parser.parse("pkg/service.py", ok_src)
        self.assertTrue(parsed.parse_ok)
        self.assertEqual([s.qualname for s in parsed.symbols], ["Service", "Service.run"])
        self.assertEqual(parsed.imports[0].module, "pkg.utils")

        broken_src = "import json\ndef broken_fn(a, b:\n    return a\n"
        fallback = parser.parse("broken.py", broken_src)
        self.assertFalse(fallback.parse_ok)
        self.assertEqual([s.name for s in fallback.symbols], ["broken_fn"])

    def test_incremental_index_and_three_retrievers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            (root / "app").mkdir(parents=True)
            (root / "tests").mkdir(parents=True)
            (root / "app" / "__init__.py").write_text("", encoding="utf-8")
            (root / "app" / "auth.py").write_text(
                "def authenticate(token: str) -> bool:\n    return token.startswith('ok_')\n",
                encoding="utf-8",
            )
            (root / "app" / "orders.py").write_text(
                "from app.auth import authenticate\n\n"
                "def create_order(token: str) -> str:\n"
                "    if not authenticate(token):\n        raise PermissionError('bad')\n    return 'created'\n",
                encoding="utf-8",
            )
            (root / "app" / "noise.py").write_text(
                "\n".join(f"VAR_{i} = {i}" for i in range(60)),
                encoding="utf-8",
            )
            (root / "tests" / "test_orders.py").write_text(
                "import unittest\nfrom app.orders import create_order\n\n"
                "class TestOrders(unittest.TestCase):\n"
                "    def test_ok(self):\n        self.assertEqual(create_order('ok_1'), 'created')\n",
                encoding="utf-8",
            )

            with RepositoryGraphStore(Path(tmp) / "graph.db") as store:
                stats1 = store.index_workspace(root)
                self.assertEqual(stats1.total_files, 5)
                self.assertEqual(stats1.reindexed_files, 5)
                self.assertGreater(stats1.total_edges, 0)

                # Second pass without modifications should reindex 0 files
                stats2 = store.index_workspace(root)
                self.assertEqual(stats2.reindexed_files, 0)

                parsed = TaskParser().parse(
                    TaskSpec(
                        task_id="t1",
                        description="Fix authenticate check in create_order",
                    )
                )
                retriever = RepositoryRetriever(root, store)
                seq = retriever.retrieve(parsed, strategy="sequential", token_budget=500)
                kw = retriever.retrieve(parsed, strategy="keyword", token_budget=500)
                graph = retriever.retrieve(parsed, strategy="structural_graph", token_budget=500)

                self.assertEqual(seq.strategy, "sequential")
                self.assertEqual(kw.strategy, "keyword")
                self.assertIn("app/orders.py", {s.path for s in graph.slices})
                self.assertIn("app/auth.py", {s.path for s in graph.slices})
                self.assertGreaterEqual(graph.dependency_depth, 1)


if __name__ == "__main__":
    unittest.main()
