"""Keep camera-distance selection testable without a GPU or renderer."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_camera_budget_and_transition():
    node = shutil.which("node")
    if not node or int(subprocess.check_output([node, "-p", "process.versions.node.split('.')[0]"])) < 22:
        pytest.skip("Node 22+ required for the browser tests")
    subprocess.run([node, Path(__file__).with_name("select-detail.mjs")],
                   check=True, timeout=15)
