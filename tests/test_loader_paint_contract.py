"""Run Node regression tests for the web loader/paint completion contract."""

import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST_MJS = ROOT / "tests" / "test_loader_paint_contract.mjs"


class TestLoaderPaintContract(unittest.TestCase):
    def test_loader_paint_contract_mjs(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        proc = subprocess.run(
            [node, "--test", str(TEST_MJS)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"node --test failed:\n{proc.stdout}\n{proc.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
