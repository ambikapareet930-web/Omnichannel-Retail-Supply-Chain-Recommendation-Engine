"""Web demo using only the standard library.  Run:  python -m src.app"""
import html
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from .config import DATA, OUT, WAREHOUSE
from .generate_data import generate
from .preprocessing import load
from .recommender import Recommender

STYLE = """body{font-family:system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#1c2b36}
table{border-collapse:collapse;width:100%;margin-top:12px}td,th{border:1px solid #ccd6dd;padding:7px;text-align:left}
th{background:#eaf2f8}select,button,input{padding:6px;margin:0 8px 8px 0}button{cursor:pointer}"""


def build():
    if not (DATA / "events.csv").exists():
        generate()
    _, events, products, inventory = load()
    params = {}
    if (OUT / "metrics.json").exists():
        params = json.loads((OUT / "metrics.json").read_text())["best_params"]
    return Recommender(events, products, inventory, **params)


def options(values, chosen):
    return "".join(f'<option{" selected" if v == chosen else ""}>{html.escape(v)}</option>' for v in values)


def page(model, query):
    q = {k: v[0] for k, v in parse_qs(query).items()}
    stores = sorted({s for _, s in model.stock if s != WAREHOUSE})
    cust = q.get("customer", model.customers[0])
    store = q.get("store", stores[0])
    mode = q.get("mode", "pickup")
    recs = model.recommend(cust, store, mode, 8)
    rows = "".join(
        f"<tr><td>{n}</td><td>{html.escape(r['name'])} ({r['product_id']})</td><td>{r['category']}</td>"
        f"<td>Rs {r['price']}</td><td>{r['score']}</td><td>{r['stock']}</td>"
        f"<td><form method='post' action='/sellout'>"
        f"<input type='hidden' name='product' value='{r['product_id']}'>"
        f"<input type='hidden' name='customer' value='{html.escape(cust)}'>"
        f"<input type='hidden' name='store' value='{html.escape(store)}'>"
        f"<input type='hidden' name='mode' value='{html.escape(mode)}'>"
        f"<button>Sell out</button></form></td></tr>"
        for n, r in enumerate(recs, 1))
    return f"""<!doctype html><meta charset="utf-8"><title>Omnichannel Recommender</title><style>{STYLE}</style>
<h1>Omnichannel Retail Recommendation Engine</h1>
<p>Synthetic data. Only products that can be fulfilled are listed.</p>
<form>Customer <select name="customer">{options(model.customers, cust)}</select>
Store <select name="store">{options(stores, store)}</select>
Mode <select name="mode">{options(["pickup", "delivery"], mode)}</select>
<button>Recommend</button></form>
<table><tr><th>#</th><th>Product</th><th>Category</th><th>Price</th><th>Score</th><th>Stock</th><th>Simulate</th></tr>
{rows}</table>"""


def make_handler(model):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path != "/":
                return self.send_error(404)
            body = page(model, url.query).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/sellout":
                return self.send_error(404)
            length = int(self.headers.get("Content-Length", 0))
            q = {k: v[0] for k, v in parse_qs(self.rfile.read(length).decode()).items()}
            for loc in (q["store"], WAREHOUSE) if q["mode"] == "delivery" else (q["store"],):
                model.update_stock(q["product"], loc, -10**9)
            self.send_response(303)
            from urllib.parse import urlencode
            self.send_header("Location", "/?" + urlencode({k: q[k] for k in ("customer", "store", "mode")}))
            self.end_headers()

    return Handler


def main(port=8000):
    server = HTTPServer(("127.0.0.1", port), make_handler(build()))
    print(f"Open http://127.0.0.1:{port}  (Ctrl+C to stop)")
    server.serve_forever()


if __name__ == "__main__":
    main()
