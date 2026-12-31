"""Local web app for the search engine.

    python server.py            then open http://localhost:8000

Python standard library only. Serves the page in web/ and JSON under /api/.
"""
import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import api

WEB_DIR = Path(__file__).parent / "web"


def _flag(value):
    return value not in ("0", "false", "no", "off", "")


def _int(value):
    return int(value)


# endpoint -> (function, {parameter: converter})
ENDPOINTS = {
    "info": (api.info, {}),
    "search": (api.search, {"q": str, "corpus": str, "rank": str, "stem": _flag,
                            "feedback": _flag, "k": _int}),
    "compare": (api.compare, {"q": str, "corpus": str, "stem": _flag}),
    "term": (api.term, {"word": str, "corpus": str, "stem": _flag}),
    "wildcard": (api.wildcard, {"pattern": str, "corpus": str, "stem": _flag}),
    "spell": (api.spell, {"word": str, "corpus": str, "stem": _flag}),
    "evaluation": (api.evaluation, {}),
    "query_detail": (api.query_detail, {"qid": _int, "rank": str, "stem": _flag}),
    "classify": (api.classify, {"text": str}),
    "cluster": (api.cluster, {"k": _int}),
    "web": (api.web, {}),
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):   # keep the terminal quiet
        pass

    def _send(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, data):
        self._send(status, json.dumps(data).encode("utf-8"), "application/json")

    def do_GET(self):
        url = urlparse(self.path)
        if url.path.startswith("/api/"):
            return self._api(url.path[len("/api/"):], parse_qs(url.query))
        return self._static(unquote(url.path))

    def _api(self, name, query):
        if name not in ENDPOINTS:
            return self._json(404, {"error": f"no endpoint {name!r}"})
        function, params = ENDPOINTS[name]
        try:
            kwargs = {p: convert(query[p][0]) for p, convert in params.items() if p in query}
            return self._json(200, function(**kwargs))
        except (ValueError, KeyError) as error:
            return self._json(400, {"error": str(error)})

    def _static(self, path):
        name = "index.html" if path in ("", "/") else path.lstrip("/")
        file = (WEB_DIR / name).resolve()
        if WEB_DIR.resolve() not in file.parents or not file.is_file():
            return self._send(404, b"Not found", "text/plain")
        kind = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        if kind.startswith("text/") or kind.endswith("javascript"):
            kind += "; charset=utf-8"
        self._send(200, file.read_bytes(), kind)


def make_server(port=8000, host="127.0.0.1"):
    return ThreadingHTTPServer((host, port), Handler)


def main():
    parser = argparse.ArgumentParser(description="Search engine web app")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = make_server(args.port)
    print(f"Search engine running at http://localhost:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
