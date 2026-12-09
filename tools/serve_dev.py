"""Local test server: web/ at /, a model folder at /model/ (with CORS).

    python3 tools/serve_dev.py [--port 8791] [--model .cache/out]
"""
import argparse, functools, http.server, os

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8791)
ap.add_argument("--model", default=".cache/out")
args = ap.parse_args()
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
web, model = os.path.join(root, "web"), os.path.abspath(args.model)


class H(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):
        p = path.split("?", 1)[0]
        if p.startswith("/model/"):
            return os.path.join(model, p[len("/model/"):])
        return os.path.join(web, p.lstrip("/"))

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *a):
        pass


http.server.ThreadingHTTPServer.allow_reuse_address = True
H.extensions_map[".wasm"] = "application/wasm"
H.extensions_map[".js"] = "text/javascript"
print(f"http://127.0.0.1:{args.port}/?base=http://127.0.0.1:{args.port}/model/", flush=True)
http.server.ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()
