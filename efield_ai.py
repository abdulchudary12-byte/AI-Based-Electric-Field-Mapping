#!/usr/bin/env python3
"""
AI-Based Real-Time Electric Field Mapping and Optimal Charge Configuration System
=================================================================================
Applied Physics project (software route).

What this script does
---------------------
1. PHYSICS SOLVER (ground truth): solves the 2-D Poisson equation  -laplacian(V) = rho
   (eps0 = 1) inside a grounded conducting box (V = 0 on the boundary) with a
   finite-difference scheme and a cached sparse LU factorisation.
2. DATASET: random configurations of 1-4 line charges (positions + signed values).
3. AI SURROGATE: a dilated residual CNN that maps the charge configuration to the
   potential map V.  The electric field is obtained as E = -grad(V), and the loss
   includes a field-consistency term (physics-informed).  The grounded boundary
   condition is enforced exactly with a mask.
4. EVALUATION: relative L2 errors, error vs. number of charges, and a speed
   benchmark against two classical solvers (Jacobi iteration, sparse direct solve).
5. OPTIMISATION: gradient-based search (through the surrogate) for the charge
   positions/values that produce a uniform target field inside a chosen region,
   verified afterwards with the real solver and compared with random search.

Usage
-----
    python efield_ai.py all                      # train + optimise + figures
    python efield_ai.py train --n-train 5000 --epochs 24
    python efield_ai.py optimize

Outputs go to ./outputs  (model checkpoint, results.json, figures).
"""
import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# Global configuration
# --------------------------------------------------------------------------- #
G = 32                      # grid points per side (unit square domain)
H = 1.0 / (G - 1)           # grid spacing
SIGMA = 0.04                # width of each Gaussian line charge (~1.3 grid cells)
KMAX = 4                    # maximum number of charges per configuration
POS_LO, POS_HI = 0.12, 0.88  # charges are placed away from the grounded walls
OUT_DIR = "outputs"

_xs = np.linspace(0.0, 1.0, G)
_X, _Y = np.meshgrid(_xs, _xs)          # X varies along columns, Y along rows
XT = torch.tensor(_X)                   # float64 grids (cast on use)
YT = torch.tensor(_Y)
RHO_SCALE = 1.0 / (2.0 * np.pi * SIGMA ** 2)   # makes a Gaussian integrate to q


# --------------------------------------------------------------------------- #
# 1. Physics: sources, Poisson solvers, electric field
# --------------------------------------------------------------------------- #
def source_map(pos, q):
    """Unit-peak Gaussian splat of the charges. pos:(B,K,2) q:(B,K) -> (B,G,G).
    Differentiable w.r.t. both positions and charge values."""
    xt, yt = XT.to(pos.dtype), YT.to(pos.dtype)
    dx = xt[None, None] - pos[..., 0][..., None, None]
    dy = yt[None, None] - pos[..., 1][..., None, None]
    g = torch.exp(-(dx ** 2 + dy ** 2) / (2 * SIGMA ** 2))
    return (q[..., None, None] * g).sum(1)


def efield(V):
    """E = -grad(V) with central differences. V:(B,G,G) -> (Ex, Ey)."""
    dVdy, dVdx = torch.gradient(V, spacing=H, dim=(1, 2))
    return -dVdx, -dVdy


class PoissonSolver:
    """-laplacian(V) = rho on the unit square with V = 0 on the boundary."""

    def __init__(self):
        n = G - 2
        T = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n))
        I = sp.identity(n)
        self.n = n
        self.A = (-(sp.kron(I, T) + sp.kron(T, I)) / H ** 2).tocsc()
        self.lu = spla.splu(self.A)

    def solve_direct(self, rho):
        """Sparse LU solve. rho:(B,G,G) numpy float64 -> V:(B,G,G)."""
        rho = np.asarray(rho).reshape(-1, G, G)
        rhs = rho[:, 1:-1, 1:-1].reshape(len(rho), -1).T
        sol = self.lu.solve(rhs)
        V = np.zeros_like(rho)
        V[:, 1:-1, 1:-1] = sol.T.reshape(-1, self.n, self.n)
        return V

    @staticmethod
    def solve_jacobi(rho, tol=1e-3, max_iter=20000):
        """Classical iterative solver (baseline). rho:(G,G) -> (V, iterations)."""
        V = np.zeros((G, G))
        src = H ** 2 * rho
        rho_norm = np.linalg.norm(rho[1:-1, 1:-1]) + 1e-30
        for it in range(1, max_iter + 1):
            V[1:-1, 1:-1] = 0.25 * (V[:-2, 1:-1] + V[2:, 1:-1] + V[1:-1, :-2]
                                    + V[1:-1, 2:] + src[1:-1, 1:-1])
            if it % 50 == 0:
                lap = -(V[:-2, 1:-1] + V[2:, 1:-1] + V[1:-1, :-2] + V[1:-1, 2:]
                        - 4 * V[1:-1, 1:-1]) / H ** 2
                if np.linalg.norm(lap - rho[1:-1, 1:-1]) / rho_norm < tol:
                    break
        return V, it


def solve_config(solver, pos, q):
    """True solver for configurations given as torch tensors (B,K,2), (B,K)."""
    rho = (source_map(pos.double(), q.double()) * RHO_SCALE).numpy()
    return solver.solve_direct(rho)


# --------------------------------------------------------------------------- #
# 2. Dataset
# --------------------------------------------------------------------------- #
def sample_configs(n, rng):
    k = rng.integers(1, KMAX + 1, size=n)
    pos = rng.uniform(POS_LO, POS_HI, (n, KMAX, 2))
    q = rng.uniform(0.3, 1.0, (n, KMAX)) * rng.choice([-1.0, 1.0], (n, KMAX))
    q = q * (np.arange(KMAX)[None] < k[:, None])      # unused slots -> 0
    return torch.tensor(pos), torch.tensor(q), k


def make_dataset(n, solver, rng):
    pos, q, k = sample_configs(n, rng)
    V = solve_config(solver, pos, q)
    return {"pos": pos, "q": q, "k": k, "V": torch.tensor(V)}


# --------------------------------------------------------------------------- #
# 3. AI surrogate
# --------------------------------------------------------------------------- #
class FieldNet(nn.Module):
    """Dilated residual CNN: (source map, x, y) -> potential map V (normalised)."""

    def __init__(self, ch=24, dilations=(1, 2, 4, 8, 16, 1)):
        super().__init__()
        self.stem = nn.Conv2d(3, ch, 3, padding=1)
        self.blocks = nn.ModuleList(
            [nn.Conv2d(ch, ch, 3, padding=d, dilation=d) for d in dilations])
        self.head = nn.Conv2d(ch, 1, 3, padding=1)
        mask = torch.zeros(G, G)
        mask[1:-1, 1:-1] = 1.0           # hard Dirichlet boundary condition V = 0
        self.register_buffer("mask", mask)

    def forward(self, x):
        h = F.gelu(self.stem(x))
        for blk in self.blocks:
            h = h + F.gelu(blk(h))
        return self.head(h)[:, 0] * self.mask


class Surrogate:
    """Wraps the network with normalisation so it maps (pos, q) -> V in physical units."""

    def __init__(self, net, v_scale, e_scale):
        self.net, self.v_scale, self.e_scale = net, float(v_scale), float(e_scale)
        self.xc = (XT.float() * 2 - 1)[None, None]
        self.yc = (YT.float() * 2 - 1)[None, None]

    def inputs(self, pos, q):
        s = source_map(pos.float(), q.float())[:, None]
        n = s.shape[0]
        return torch.cat([s, self.xc.expand(n, -1, -1, -1), self.yc.expand(n, -1, -1, -1)], 1)

    def __call__(self, pos, q):
        return self.net(self.inputs(pos, q)) * self.v_scale


def physics_informed_loss(pred_n, true_n, k_e):
    """MSE on V plus MSE on E = -grad(V) (field consistency)."""
    l_v = F.mse_loss(pred_n, true_n)
    ex_p, ey_p = efield(pred_n)
    ex_t, ey_t = efield(true_n)
    l_e = F.mse_loss(k_e * ex_p, k_e * ex_t) + F.mse_loss(k_e * ey_p, k_e * ey_t)
    return l_v + l_e, l_v, l_e


def rel_errors(V_pred, V_true):
    """Per-sample relative L2 errors of V and of the vector field E (numpy arrays)."""
    vp, vt = torch.as_tensor(V_pred), torch.as_tensor(V_true)
    ex_p, ey_p = efield(vp)
    ex_t, ey_t = efield(vt)
    rv = (vp - vt).flatten(1).norm(dim=1) / vt.flatten(1).norm(dim=1)
    num = ((ex_p - ex_t) ** 2 + (ey_p - ey_t) ** 2).flatten(1).sum(1).sqrt()
    den = (ex_t ** 2 + ey_t ** 2).flatten(1).sum(1).sqrt()
    return rv.numpy(), (num / den).numpy()


@torch.no_grad()
def predict(sur, pos, q, bs=500):
    out = []
    for i in range(0, len(pos), bs):
        out.append(sur(pos[i:i + bs], q[i:i + bs]))
    return torch.cat(out)


def train_model(args, solver, rng):
    t0 = time.time()
    print(f"Generating data ({args.n_train} train / {args.n_val} val / {args.n_test} test) ...")
    train = make_dataset(args.n_train, solver, rng)
    val = make_dataset(args.n_val, solver, rng)
    test = make_dataset(args.n_test, solver, rng)
    print(f"  data ready in {time.time() - t0:.1f} s")

    v_scale = train["V"].std().item()
    ex, ey = efield(train["V"])
    e_scale = torch.cat([ex.flatten(), ey.flatten()]).std().item()
    net = FieldNet(ch=args.channels)
    sur = Surrogate(net, v_scale, e_scale)
    k_e = v_scale / e_scale
    n_params = sum(p.numel() for p in net.parameters())
    print(f"Model parameters: {n_params:,}")

    x_train = sur.inputs(train["pos"], train["q"])
    y_train = (train["V"] / v_scale).float()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-5)
    steps = args.epochs * int(np.ceil(args.n_train / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)

    history = {"epoch": [], "train_loss": [], "val_rel_V": []}
    for ep in range(1, args.epochs + 1):
        net.train()
        perm = torch.randperm(args.n_train)
        total = 0.0
        for i in range(0, args.n_train, args.batch):
            idx = perm[i:i + args.batch]
            loss, _, _ = physics_informed_loss(net(x_train[idx]), y_train[idx], k_e)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        net.eval()
        vp = predict(sur, val["pos"], val["q"])
        rv, _ = rel_errors(vp, val["V"])
        history["epoch"].append(ep)
        history["train_loss"].append(total / args.n_train)
        history["val_rel_V"].append(float(rv.mean()))
        print(f"epoch {ep:3d}/{args.epochs}  loss {total / args.n_train:.5f}  "
              f"val relErr(V) {rv.mean() * 100:.2f}%  [{time.time() - t0:.0f}s]")

    torch.save({"state_dict": net.state_dict(), "v_scale": v_scale, "e_scale": e_scale,
                "channels": args.channels}, os.path.join(OUT_DIR, "efield_model.pt"))
    return sur, test, history, n_params, time.time() - t0


def load_surrogate(path=None):
    path = path or os.path.join(OUT_DIR, "efield_model.pt")
    ck = torch.load(path, map_location="cpu")
    net = FieldNet(ch=ck["channels"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return Surrogate(net, ck["v_scale"], ck["e_scale"])


# --------------------------------------------------------------------------- #
# 4. Evaluation + speed benchmark
# --------------------------------------------------------------------------- #
def evaluate(sur, test):
    vp = predict(sur, test["pos"], test["q"])
    rv, re = rel_errors(vp, test["V"])
    res = {"rel_V_mean": float(rv.mean()), "rel_V_median": float(np.median(rv)),
           "rel_E_mean": float(re.mean()), "rel_E_median": float(np.median(re)),
           "by_k": {}}
    for k in range(1, KMAX + 1):
        m = test["k"] == k
        res["by_k"][str(k)] = {"rel_V": float(rv[m].mean()), "rel_E": float(re[m].mean()),
                               "n": int(m.sum())}
    return res, vp


@torch.no_grad()
def benchmark_speed(sur, solver, test, n_jac=20, n_rep=5):
    """Milliseconds per configuration for each method (single CPU run)."""
    pos, q = test["pos"], test["q"]
    rho = (source_map(pos.double(), q.double()) * RHO_SCALE).numpy()
    out = {}

    t = time.perf_counter()
    iters = [solver.solve_jacobi(rho[i])[1] for i in range(n_jac)]
    out["jacobi_ms"] = (time.perf_counter() - t) / n_jac * 1e3
    out["jacobi_iters"] = float(np.mean(iters))

    t = time.perf_counter()
    for _ in range(n_rep):
        solver.solve_direct(rho[:200])
    out["direct_batch_ms"] = (time.perf_counter() - t) / (n_rep * 200) * 1e3
    t = time.perf_counter()
    for i in range(50):
        solver.solve_direct(rho[i:i + 1])
    out["direct_single_ms"] = (time.perf_counter() - t) / 50 * 1e3

    sur(pos[:8], q[:8])                                     # warm-up
    t = time.perf_counter()
    for i in range(50):
        sur(pos[i:i + 1], q[i:i + 1])
    out["nn_single_ms"] = (time.perf_counter() - t) / 50 * 1e3
    t = time.perf_counter()
    for _ in range(n_rep):
        sur(pos[:200], q[:200])
    out["nn_batch_ms"] = (time.perf_counter() - t) / (n_rep * 200) * 1e3
    return out


# --------------------------------------------------------------------------- #
# 5. Optimal charge configuration
# --------------------------------------------------------------------------- #
REGION = (0.60, 0.85, 0.35, 0.65)   # target region x0,x1,y0,y1 (unit-square coordinates)
KEEP_OUT = 0.06                     # charges must stay this far outside the region
E_TARGET = 0.5                      # desired uniform field  (Ex = 0.5, Ey = 0)


def region_mask():
    x0, x1, y0, y1 = REGION
    return torch.tensor((_X >= x0) & (_X <= x1) & (_Y >= y0) & (_Y <= y1)).float()


def target_error(ex, ey, mask):
    """Mean squared deviation from the target field inside the region, per config."""
    return (((ex - E_TARGET) ** 2 + ey ** 2) * mask).sum((1, 2)) / mask.sum()


def keep_out_depth(pos):
    """>0 when a charge is inside the (expanded) target region; used as a penalty."""
    x0, x1, y0, y1 = REGION
    m = KEEP_OUT
    d = torch.stack([pos[..., 0] - (x0 - m), (x1 + m) - pos[..., 0],
                     pos[..., 1] - (y0 - m), (y1 + m) - pos[..., 1]], -1)
    return F.relu(d.min(-1).values)


def optimise_configuration(sur, solver, k=4, restarts=32, steps=500, seed=1):
    torch.manual_seed(seed)
    mask = region_mask()
    a = (torch.randn(restarts, k, 2) * 0.9).requires_grad_()
    b = (torch.randn(restarts, k) * 0.9).requires_grad_()
    opt = torch.optim.Adam([a, b], lr=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    def params():
        return POS_LO + (POS_HI - POS_LO) * torch.sigmoid(a), torch.tanh(b)

    with torch.no_grad():                       # configuration before optimisation
        pos0, q0 = params()
        pos0, q0 = pos0.clone(), q0.clone()
    for _ in range(steps):
        pos, q = params()
        ex, ey = efield(sur(pos, q))
        loss = (target_error(ex, ey, mask) + 5.0 * (keep_out_depth(pos) ** 2).sum(1)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        pos, q = params()
        ex, ey = efield(sur(pos, q))
        valid = (keep_out_depth(pos) <= 1e-6).all(1)       # respects the keep-out zone
        sur_err = target_error(ex, ey, mask)
        sur_err[~valid] = float("inf")
        best = int(sur_err.argmin())
        pos_b, q_b = pos[best:best + 1], q[best:best + 1]
        V_true = torch.tensor(solve_config(solver, pos_b, q_b))
        ex_t, ey_t = efield(V_true)
        true_err = target_error(ex_t, ey_t, mask).item()
        # random-search baseline evaluated with the TRUE solver
        rng = np.random.default_rng(seed)
        pr, qr, _ = sample_configs(5000, rng)
        qr = qr * (torch.arange(KMAX)[None] < k).to(qr.dtype)    # same number of charges
        ok = (keep_out_depth(pr.float()) <= 1e-6).all(1)
        pr, qr = pr[ok], qr[ok]
        Vr = torch.tensor(solve_config(solver, pr, qr))
        exr, eyr = efield(Vr)
        errs = target_error(exr, eyr, mask)
        rb = int(errs.argmin())
        sel = mask.bool()
        reg_ex = ex_t[0][sel]
        reg_ey = ey_t[0][sel]
        res = {
            "target": E_TARGET, "region": list(REGION), "k": k, "restarts": restarts,
            "steps": steps,
            "optimised_surrogate_mse": float(sur_err[best]),
            "optimised_true_mse": true_err,
            "optimised_true_rms_rel": float(np.sqrt(true_err) / E_TARGET),
            "optimised_mean_Ex": float(reg_ex.mean()), "optimised_std_Ex": float(reg_ex.std()),
            "optimised_mean_abs_Ey": float(reg_ey.abs().mean()),
            "random_best_true_mse": float(errs[rb]),
            "random_best_true_rms_rel": float(np.sqrt(float(errs[rb])) / E_TARGET),
            "random_median_true_rms_rel": float(np.sqrt(float(errs.median())) / E_TARGET),
            "n_random": int(len(pr)),
            "improvement_vs_random_best": float(errs[rb] / max(true_err, 1e-12)),
            "config_pos": pos_b[0].tolist(), "config_q": q_b[0].tolist(),
        }
    extra = {"pos_opt": pos_b, "q_opt": q_b, "V_opt": V_true,
             "pos_rand": pr[rb:rb + 1], "q_rand": qr[rb:rb + 1], "V_rand": Vr[rb:rb + 1]}
    return res, extra


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _plot_field(ax, V, pos, q, title, vlim, cmap="RdBu_r"):
    import matplotlib.pyplot as plt  # noqa: F401
    ex, ey = efield(V[None])
    im = ax.imshow(V, origin="lower", extent=[0, 1, 0, 1], cmap=cmap,
                   vmin=-vlim, vmax=vlim, interpolation="bilinear")
    ax.streamplot(_xs, _xs, ex[0].numpy(), ey[0].numpy(), color="k", density=1.0,
                  linewidth=0.5, arrowsize=0.6)
    for (px, py), qq in zip(pos, q):
        if abs(qq) > 1e-9:
            ax.plot(px, py, "o", ms=9, mfc="#F5A524" if qq > 0 else "#1FB5C4", mec="k", mew=1)
            ax.text(px, py, "+" if qq > 0 else "−", ha="center", va="center",
                    fontsize=8, fontweight="bold")
    ax.set_title(title, fontsize=11)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    return im


def make_figures(sur, test, vp, opt_res=None, opt_extra=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if vp is not None:
        picks = [int(np.where(test["k"] == 2)[0][0]), int(np.where(test["k"] == 4)[0][0])]
        fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.8))
        for r, i in enumerate(picks):
            vt, vpi = test["V"][i], vp[i]
            vlim = float(vt.abs().max()) * 0.8
            pos, q = test["pos"][i].numpy(), test["q"][i].numpy()
            _plot_field(axes[r, 0], vt, pos, q, f"Solver (truth) — {int(test['k'][i])} charges", vlim)
            _plot_field(axes[r, 1], vpi, pos, q, "AI prediction", vlim)
            err = (vpi - vt).abs()
            im = axes[r, 2].imshow(err, origin="lower", extent=[0, 1, 0, 1], cmap="magma",
                                   vmin=0, vmax=float(vt.abs().max()) * 0.05)
            axes[r, 2].set_title(f"|error| (colour max = 5% of peak V)", fontsize=11)
            axes[r, 2].set_xticks([]); axes[r, 2].set_yticks([])
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "fig_field_comparison.png"), dpi=160)
        plt.close(fig)

    if opt_res is not None:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
        x0, x1, y0, y1 = REGION
        for ax, key, title in [(axes[0], "rand", f"Best of {opt_res['n_random']} random configs "
                                f"(RMS error {opt_res['random_best_true_rms_rel'] * 100:.0f}%)"),
                               (axes[1], "opt", f"AI-optimised "
                                f"(RMS error {opt_res['optimised_true_rms_rel'] * 100:.0f}%)")]:
            V = opt_extra[f"V_{key}"][0]
            pos, q = opt_extra[f"pos_{key}"][0].numpy(), opt_extra[f"q_{key}"][0].numpy()
            _plot_field(ax, V, pos, q, title, float(V.abs().max()) * 0.7)
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#E4572E",
                                   lw=2.2, ls="--"))
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "fig_optimisation.png"), dpi=160)
        plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["train", "optimize", "all"])
    ap.add_argument("--n-train", type=int, default=5000)
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--channels", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    solver = PoissonSolver()
    res_path = os.path.join(OUT_DIR, "results.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}

    test = vp = None
    if args.mode in ("train", "all"):
        sur, test, history, n_params, secs = train_model(args, solver, rng)
        ev, vp = evaluate(sur, test)
        speed = benchmark_speed(sur, solver, test)
        results.update({"config": {"grid": G, "sigma": SIGMA, "kmax": KMAX, "n_train": args.n_train,
                                   "n_val": args.n_val, "n_test": args.n_test,
                                   "epochs": args.epochs, "channels": args.channels,
                                   "params": n_params, "train_seconds": secs},
                        "history": history, "eval": ev, "speed": speed})
        print(json.dumps({"eval": ev, "speed": speed}, indent=2))
    else:
        sur = load_surrogate()

    opt_res = opt_extra = None
    if args.mode in ("optimize", "all"):
        opt_res, opt_extra = optimise_configuration(sur, solver)
        results["optimisation"] = opt_res
        print(json.dumps(opt_res, indent=2))

    json.dump(results, open(res_path, "w"), indent=2)
    if test is None:                                   # optimise-only: rebuild a small test set
        test = make_dataset(50, solver, np.random.default_rng(123))
        vp = predict(sur, test["pos"], test["q"])
        make_figures(sur, test, vp, opt_res, opt_extra)
    else:
        make_figures(sur, test, vp, opt_res, opt_extra)
    print(f"Done. Results, model and figures are in ./{OUT_DIR}/")


if __name__ == "__main__":
    main()