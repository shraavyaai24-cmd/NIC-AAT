"""PSO vs Grey Wolf Optimizer for Wi-Fi router placement.
Run: python wifi_placement.py   (needs numpy, scipy, matplotlib)"""
import time, csv, os, pickle
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

W, H = 40.0, 25.0                       # floor size in metres
POP, ITERS, RUNS = 30, 100, 30
P0, N_EXP, WALL_LOSS, THRESHOLD = -40, 3.0, 6.0, -67   # dBm, -, dB, dBm
# walls as (x1, y1, x2, y2); gaps are doors
WALLS = np.array([(0,10,4,10),(6,10,16,10),(18,10,28,10),(30,10,40,10),
                  (0,15,8,15),(10,15,22,15),(24,15,34,15),(36,15,40,15),
                  (12,0,12,10),(24,0,24,10),(14,15,14,25),(28,15,28,25)], float)
# rooms: name, x1, y1, x2, y2, students
ROOMS = [("Class A",0,0,12,10,60),("Class B",12,0,24,10,60),("Lab 1",24,0,40,10,40),
         ("Lab 2",0,15,14,25,30),("Class C",14,15,28,25,60),("Staff",28,15,40,25,15),
         ("Corridor",0,10,40,15,10)]

def make_seats():
    rng, pts = np.random.default_rng(42), []
    for _, x1, y1, x2, y2, n in ROOMS:
        pts.append(rng.uniform((x1+0.5, y1+0.5), (x2-0.5, y2-0.5), (n, 2)))
    return np.vstack(pts)

SEATS = make_seats()

def cross(a, b): return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]

def signal(routers, points, each=False):
    """Strongest received signal (dBm) at each point."""
    r, p = routers[:, None, None, :], points[None, :, None, :]
    a, b = WALLS[:, :2], WALLS[:, 2:]
    walls = ((cross(p-r, a-r)*cross(p-r, b-r) < 0) &
             (cross(b-a, r-a)*cross(b-a, p-a) < 0)).sum(2)
    d = np.maximum(np.linalg.norm(routers[:, None] - points[None], axis=2), 1)
    s = P0 - 10*N_EXP*np.log10(d) - WALL_LOSS*walls
    return s if each else s.max(0)

def coverage(x):
    return np.mean(signal(x.reshape(-1, 2), SEATS) >= THRESHOLD)

def evaluate(X):   # whole population at once
    s = signal(X.reshape(-1, 2), SEATS, each=True).reshape(len(X), -1, len(SEATS))
    return np.mean(s.max(1) >= THRESHOLD, axis=1)

def pso(X, hi, rng):
    V = np.zeros_like(X); f = evaluate(X); P, pf = X.copy(), f.copy(); hist = [pf.max()]
    for _ in range(ITERS-1):
        g = P[pf.argmax()]
        V = 0.7*V + 1.5*rng.random(X.shape)*(P-X) + 1.5*rng.random(X.shape)*(g-X)
        V = np.clip(V, -0.2*hi, 0.2*hi); X = np.clip(X+V, 0, hi)
        f = evaluate(X); better = f > pf; P[better], pf[better] = X[better], f[better]
        hist.append(pf.max())
    return P[pf.argmax()], hist

def gwo(X, hi, rng):
    lead, lf, hist = np.zeros((3, X.shape[1])), np.full(3, -1.0), []
    for t in range(ITERS):
        f = evaluate(X)
        allx, allf = np.vstack([lead, X]), np.concatenate([lf, f])
        top = np.argsort(-allf, kind="stable")[:3]; lead, lf = allx[top], allf[top]
        hist.append(lf[0])
        if t == ITERS-1: break
        a = 2 - 2*t/(ITERS-1)
        A = a*(2*rng.random((3, *X.shape)) - 1); C = 2*rng.random((3, *X.shape))
        L = lead[:, None, :]
        X = np.clip((L - A*np.abs(C*L - X)).mean(0), 0, hi)
    return lead[0], hist

def random_search(X, hi, rng):
    best, bf, hist = None, -1, []
    for t in range(ITERS):
        if t: X = rng.random(X.shape)*hi
        f = evaluate(X)
        if f.max() > bf: bf, best = f.max(), X[f.argmax()].copy()
        hist.append(bf)
    return best, hist

ALGS = {"PSO": pso, "GWO": gwo, "Random": random_search}

def main():
    rows, curves, best = [], {}, {}
    for k in (3, 4, 5):
        hi = np.tile([W, H], k)
        cache = f"part_{k}.pkl"           # finished router counts are reused
        if not os.path.exists(cache):
            r, c, bb = [], {}, {}
            for run in range(RUNS):
                start = np.random.default_rng(run).random((POP, 2*k))*hi
                for name, alg in ALGS.items():
                    t0 = time.perf_counter()
                    x, hist = alg(start.copy(), hi, np.random.default_rng(1000+run))
                    r.append((k, run, name, 100*hist[-1], time.perf_counter()-t0))
                    c.setdefault((k, name), []).append(hist)
                    if hist[-1] > bb.get((k, name), (-1,))[0]: bb[k, name] = (hist[-1], x)
            with open(cache, "wb") as fh: pickle.dump((r, c, bb), fh)
        with open(cache, "rb") as fh: r, c, bb = pickle.load(fh)
        rows += r; curves.update(c); best.update(bb)
        print("done", k, flush=True)
    with open("results.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["routers","run","algorithm","coverage","seconds"]); w.writerows(rows)

    def col(k, n, i): return np.array([r[i] for r in rows if r[0] == k and r[2] == n])
    for k in (3, 4, 5):
        for n in ALGS:
            c, s = col(k,n,3), col(k,n,4)
            it = np.mean([np.argmax(np.array(h) >= 0.99*h[-1])+1 for h in curves[k,n]])
            print(k, n, f"mean={c.mean():.2f} sd={c.std(ddof=1):.2f} median={np.median(c):.2f} best={c.max():.2f} "
                  f"worst={c.min():.2f} sec={s.mean():.2f} iter99={it:.1f}")
        d = col(k,"PSO",3) - col(k,"GWO",3)
        print(k, "p=", wilcoxon(d).pvalue if d.any() else 1.0, "wins/ties/losses PSO",
              (d > 0).sum(), (d == 0).sum(), (d < 0).sum())
    print("4-router best", {n: best[4,n][1].round(1).tolist() for n in ALGS})

    for n in ALGS: plt.plot(100*np.mean(curves[4,n], axis=0), label=n)
    plt.xlabel("Iteration"); plt.ylabel("Mean best coverage (%)"); plt.title("Convergence, 4 routers")
    plt.legend(); plt.savefig("convergence.png", dpi=180); plt.close()
    for metric, i, label in [("boxplot", 3, "Coverage (%)"), ("runtime", 4, "Runtime (s)")]:
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.8))
        for ax, k in zip(axes, (3, 4, 5)):
            ax.boxplot([col(k,n,i) for n in ALGS]); ax.set_xticks([1,2,3], list(ALGS)); ax.set_title(f"{k} routers")
        axes[0].set_ylabel(label); plt.tight_layout(); plt.savefig(metric+".png", dpi=180); plt.close()
    gx, gy = np.meshgrid(np.linspace(0, W, 200), np.linspace(0, H, 125))
    grid = np.c_[gx.ravel(), gy.ravel()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, n in zip(axes, ("PSO", "GWO")):
        rt = best[4,n][1].reshape(-1, 2)
        im = ax.imshow(signal(rt, grid).reshape(gx.shape), origin="lower", extent=(0,W,0,H), vmin=-90, vmax=-40, cmap="RdYlGn")
        for a in WALLS: ax.plot(a[[0,2]], a[[1,3]], "k")
        ax.scatter(*SEATS.T, s=3, c="k"); ax.scatter(*rt.T, marker="*", s=220, c="blue")
        ax.set_title(f"{n}: best {100*best[4,n][0]:.1f}% coverage"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    fig.colorbar(im, ax=axes, label="Signal (dBm)"); plt.savefig("heatmap.png", dpi=180); plt.close()

if __name__ == "__main__":
    main()
