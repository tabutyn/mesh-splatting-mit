"""Optional isolated WebGL2 test against an installed Three.js distribution."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import shutil
import subprocess
from threading import Thread

import pytest


@pytest.mark.parametrize("script", ["gpu-topology.mjs", "edit-view.mjs"])
def test_gpu_topology(script):
    node = shutil.which("node")
    if not node or int(subprocess.check_output([node, "-p", "process.versions.node.split('.')[0]"])) < 22:
        pytest.skip("Node 22+ required for the JS tests")
    subprocess.run([node, str(Path(__file__).with_name(script))], check=True, timeout=30)


def test_webgl_vertex_pulling(tmp_path):
    chrome = os.environ.get("MESHSPLAT_CHROME")
    three = os.environ.get("MESHSPLAT_THREE")
    if not chrome or not three:
        pytest.skip("Set MESHSPLAT_CHROME and MESHSPLAT_THREE to run real WebGL2 checks")
    web = Path(__file__).resolve().parents[1]/"web"
    files = {
        "/test.mjs": Path(__file__).with_name("gpu-webgl.mjs"),
        "/three.module.js": Path(three)/"three.module.js",
        "/three.core.js": Path(three)/"three.core.js",
    }
    for name in ("multiview-gpu", "multiview-gpu-data", "multiview-lighting", "multiview-refinement-codec",
                 "multiview-transition", "multiview-visibility", "multiview-edit-view",
                 "edge-range", "ancestry", "valence", "multiview-upload"):
        files[f"/{name}.mjs"] = web/f"{name}.mjs"
    page = b'<!doctype html><body>Starting<script type="module" src="/test.mjs"></script>'

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/" and self.path not in files:
                self.send_error(404)
                return
            content = files[self.path].read_bytes() if self.path in files else page
            self.send_response(200)
            self.send_header("Content-Type", "text/html" if self.path == "/" else "text/javascript")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'")
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            result = subprocess.run([
                chrome, "--headless=new", "--no-first-run", "--no-default-browser-check",
                "--disable-background-networking", "--disable-extensions", "--disable-sync",
                "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                "--virtual-time-budget=6000",
                f"--user-data-dir={tmp_path/'profile'}", "--dump-dom",
                f"http://127.0.0.1:{server.server_port}/",
            ], capture_output=True, text=True, errors="replace", timeout=75)
        finally:
            server.shutdown()
            worker.join()
    assert result.returncode == 0 and "WEBGL_PASS" in result.stdout, (
        result.stdout + "\n" + result.stderr[-3000:])
    print(result.stdout.strip())
