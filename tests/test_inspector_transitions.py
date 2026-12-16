"""CPU-only coverage of the example's asynchronous tile and UI state."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_inspector_transitions():
    node = shutil.which("node")
    if not node or int(subprocess.check_output([node, "-p", "process.versions.node.split('.')[0]"])) < 22:
        pytest.skip("Node 22+ required for the JS tests")
    script = Path(__file__).with_name("inspector-transitions.mjs")
    subprocess.run([node, "--experimental-vm-modules", str(script)], check=True, timeout=30)
