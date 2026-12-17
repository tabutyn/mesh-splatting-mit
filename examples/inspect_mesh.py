"""Inspect a local MVM + MVD1 package with the public WebGL2 modules."""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import struct

from meshsplat.webmesh import stream_index

ROOT = Path(__file__).resolve().parents[1]


def resources(base, manifest, three, light=None, edits=None, *, parent_mesh=None, links=None):
    """Expose only selected files, never a project or dataset directory."""
    if manifest.stat().st_size > 32 << 20:
        raise ValueError("Manifest exceeds 32 MiB")
    raw = manifest.read_bytes()
    index = json.loads(raw)
    transfer = stream_index(base)
    if index.get("format") != "MVD1" or index.get("baseSha256") != transfer["sha256"]:
        raise ValueError("Choose the manifest for this exact base")
    config = dict(base=transfer, index=dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)))
    paths = {
        "": ROOT/"examples"/"inspect.html",
        "inspect.mjs": ROOT/"examples"/"inspect.mjs",
        "three.module.js": three/"three.module.js",
        "three.core.js": three/"three.core.js",
        "scene.mvm": base,
        "index.json": raw,
    }
    for path in (ROOT/"web").glob("*.mjs"):
        paths[path.name] = path
    # Only expose explicitly selected files. Never publish a local path
    # merely because an input header references it.
    with base.open("rb") as f:
        header = json.loads(f.read(transfer["segments"][0]["bytes"])[8:])
    if "inheritance" in header or parent_mesh is not None or links is not None:
        if parent_mesh is None or links is None or "inheritance" not in header:
            raise ValueError("A dependent base requires both --parent and --links")
        from meshsplat.ancestry import vertex_basis

        info, _, forest = vertex_basis(header, parent_mesh, links, 512 << 20)
        if info != header["inheritance"]:
            raise ValueError("Choose the parent and links for this exact base")
        n, f, p, t = struct.unpack_from("<IIII", forest, 4)
        config["hierarchy"] = dict(
            child=dict(vertices=n, triangles=f, sha256=transfer["sha256"]),
            parent=dict(vertices=p, triangles=t, sha256=info["parentSha256"]),
            stream=stream_index(parent_mesh),
            links=dict(format="MVH1", childSha256=transfer["sha256"], parentSha256=info["parentSha256"],
                       parentGeometrySha256=forest[24:56].hex(), sha256=info["linksSha256"], bytes=len(forest)))
        paths.update({"parent.mvm": parent_mesh, "ancestry.bin": forest})
    parent = manifest.resolve().parent
    for bundle in index["bundles"]:
        name = bundle["url"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,126}\.bin", name):
            raise ValueError("Expected a local bundle filename")
        path = (parent/name).resolve()
        if path.parent != parent or path.stat().st_size != bundle["bytes"]:
            raise ValueError("Invalid local bundle")
        paths["data/"+name] = path
    if edits is not None:
        from meshsplat.edit_stream import EditReader
        from meshsplat.lod import Reader

        if edits.stat().st_size > 32 << 20:
            raise ValueError("Edit index exceeds 32 MiB")
        data = edits.read_bytes()
        doc = json.loads(data)
        if doc.get("layout") == "pages-v1":
            if (doc.get("format") != "MVD2" or doc.get("baseSha256") != transfer["sha256"]
                    or doc.get("parentSha256") != config["index"]["sha256"]
                    or doc.get("directory", {}).get("url") != "edit-pages.bin"):
                raise ValueError("Choose the paged edits for this exact detail package")
            folder = edits.resolve().parent
            for file in [doc["directory"], *doc["bundles"]]:
                name = file["url"]
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,187}\.bin", name):
                    raise ValueError("Expected a local edit bundle filename")
                path = (folder/name).resolve()
                key = "data/topology/"+name
                if key in paths or path.parent != folder or path.stat().st_size != file["bytes"]:
                    raise ValueError("Invalid local edit bundle")
                paths[key] = path
        else:
            package = EditReader(Reader(base, manifest), edits)
            for file in package.manifest["bundles"]:
                paths["data/topology/"+file["url"]] = package._path(file)
        config["topology"] = dict(format="MVD2", bytes=len(data),
                                  sha256=hashlib.sha256(data).hexdigest())
        paths["edits.json"] = data
    if light is not None:
        spec = json.loads(Path(str(light)+".json").read_bytes())
        if spec["baseSha256"] != transfer["sha256"] or light.stat().st_size != spec["bytes"]:
            raise ValueError("Choose the light field for this exact base")
        config["lighting"] = dict(spec, url="scene.mvl")
        paths["scene.mvl"] = light
    paths["config.json"] = json.dumps(config, allow_nan=False).encode()
    for value in paths.values():
        if isinstance(value, Path) and not value.is_file():
            raise FileNotFoundError(value)
    return paths


class _Request(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.headers.get("Host") != self.server.host or not self.path.startswith(self.server.prefix):
            return self.send_error(404)
        name = self.path[len(self.server.prefix):]
        item = self.server.files.get(name)
        if item is None:
            return self.send_error(404)
        total = len(item) if isinstance(item, bytes) else item.stat().st_size
        lo, hi = 0, total - 1
        partial = name.startswith("data/")
        if partial:
            requested = re.fullmatch(r"bytes=(\d{1,12})-(\d{1,12})", self.headers.get("Range", ""))
            if requested is None:
                return self.send_error(416)
            lo, hi = map(int, requested.groups())
            if lo > hi or hi >= total:
                return self.send_error(416)
        self.send_response(206 if partial else 200)
        if partial:
            self.send_header("Content-Range", f"bytes {lo}-{hi}/{total}")
        kind = {"": "text/html", ".js": "text/javascript", ".mjs": "text/javascript",
                ".json": "application/json"}.get(Path(name).suffix, "application/octet-stream")
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(hi-lo+1))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'unsafe-inline'; img-src 'self' blob: data:; "
                         "frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
        self.end_headers()
        try:
            if isinstance(item, bytes):
                self.wfile.write(item)
                return
            with item.open("rb") as src:
                src.seek(lo)
                while src.tell() <= hi:
                    block = src.read(min(256 << 10, hi-src.tell()+1))
                    if not block:
                        break
                    self.wfile.write(block)
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            pass  # Camera movement can cancel a pending range.


def serve(files, port=0):
    server = ThreadingHTTPServer(("127.0.0.1", port), _Request)
    server.host = f"127.0.0.1:{server.server_port}"
    server.prefix = "/" + secrets.token_urlsafe(18) + "/"
    server.url = "http://" + server.host + server.prefix
    server.files = files
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--light", type=Path, help="Optional .mvl with adjacent .mvl.json")
    parser.add_argument("--edits", type=Path, help="Optional MVD2 manifest or paged index for this MVD1 package")
    parser.add_argument("--parent", type=Path, help="Overview used by the dependent MVM3 base")
    parser.add_argument("--links", type=Path, help="MVH1 links from the overview to the base")
    parser.add_argument("--three", type=Path, required=True, help="Three.js r180 build directory")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    files = resources(args.base, args.manifest, args.three, args.light, args.edits,
                      parent_mesh=args.parent, links=args.links)
    with serve(files, args.port) as server:
        print("Open", server.url, flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
