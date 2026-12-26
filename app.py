import csv, json, time
import numpy as np
from flask import Flask, jsonify, request, send_file
from scipy.stats import wilcoxon
import wifi_placement as m

app = Flask(__name__)
BASE = json.load(open("data.json"))
ROWS = list(csv.DictReader(open("results.csv")))

def column(k, name, key):
    return np.array([float(r[key]) for r in ROWS if int(r["routers"]) == k and r["algorithm"] == name])

def benchmark():
    out = {}
    for k in (3, 4, 5):
        algs = {}
        for n in m.ALGS:
            c = column(k, n, "coverage")
            algs[n] = dict(runs=c.tolist(), mean=c.mean(), sd=c.std(ddof=1), median=np.median(c),
                           best=c.max(), worst=c.min(), time=column(k, n, "seconds").mean())
        d = column(k, "PSO", "coverage") - column(k, "GWO", "coverage")
        out[k] = dict(algs=algs, p=float(wilcoxon(d).pvalue), wins=int((d > 0).sum()),
                      ties=int((d == 0).sum()), losses=int((d < 0).sum()))
    return out

BENCH = benchmark()

@app.get("/")
def home():
    return app.send_static_file("index.html")

@app.get("/api/data")
def data():
    return jsonify(walls=BASE["walls"], seats=BASE["seats"], best=BASE["best"], bench=BENCH)

@app.get("/results.csv")
def download():
    return send_file("results.csv", as_attachment=True)

@app.post("/api/optimize")
def optimize():
    try:
        q = request.get_json()
        k, pop = int(q["routers"]), int(q["population"])
        iters, seed = int(q["iterations"]), int(q["seed"])
        assert 1 <= k <= 8 and 5 <= pop <= 60 and 10 <= iters <= 200 and 0 <= seed <= 9999
    except (TypeError, KeyError, ValueError, AssertionError):
        return jsonify(error="Check the settings: one of them is missing or out of range."), 400
    hi = np.tile([m.W, m.H], k)
    start = np.random.default_rng(seed).random((pop, 2 * k)) * hi
    original, results = m.evaluate, {}
    m.ITERS = iters  # safe with gunicorn's default sync worker (one request at a time)
    for name, alg in m.ALGS.items():
        frames, top = [], [-1.0, None]
        def record(X):  # remember the best placement after every iteration
            f = original(X)
            if f.max() > top[0]:
                top[:] = [float(f.max()), X[f.argmax()].round(3).tolist()]
            frames.append(top[1])
            return f
        m.evaluate = record
        try:
            t = time.perf_counter()
            x, hist = alg(start.copy(), hi, np.random.default_rng(1000 + seed))
            results[name] = dict(history=[100 * float(h) for h in hist], frames=frames,
                                 best=x.tolist(), seconds=time.perf_counter() - t)
        finally:
            m.evaluate = original
    return jsonify(results)
