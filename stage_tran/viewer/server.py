"""Local-only static motion viewer, including binary data and bundled vendors."""

from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, data, vendor, **kwargs):
        self.data_root = data.resolve()
        self.vendor_root = vendor.resolve()
        super().__init__(*args, directory=str(Path(__file__).parent / "web"), **kwargs)

    def translate_path(self, path):
        clean = unquote(urlsplit(path).path)
        for prefix, root in (("/data/", self.data_root), ("/vendor/", self.vendor_root)):
            if clean.startswith(prefix):
                target = (root / clean[len(prefix):]).resolve()
                try:
                    target.relative_to(root)
                except ValueError:
                    return str(Path(__file__).parent / "missing")
                return str(target)
        return super().translate_path(path)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--vendor", type=Path, default=Path(__file__).parent / "web/node_modules")
    parser.add_argument("--port", type=int, default=8773)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()
    if not (args.data / "catalogue.json").is_file():
        parser.error("Export paired motion before starting the viewer")
    if not (args.vendor / "three/build/three.module.js").is_file():
        parser.error("Install the web dependencies or supply --vendor")
    server = ThreadingHTTPServer((args.host, args.port), partial(Handler, data=args.data, vendor=args.vendor))
    print(f"Stage Tran viewer: http://localhost:{server.server_port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
