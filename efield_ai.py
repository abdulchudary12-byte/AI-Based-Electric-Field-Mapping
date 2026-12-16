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
import argparse  # reads options typed in the terminal
import json  # save and load result files
import os  # folders and file paths
import time  # timing

import numpy as np  # maths with arrays
import scipy.sparse as sp  # sparse matrices (mostly zeros, saves memory)
import scipy.sparse.linalg as spla  # fast solver for sparse equations
import torch  # PyTorch, the AI library
import torch.nn as nn  # neural network layers
import torch.nn.functional as F  # ready-made functions (activation, loss)

# --------------------------------------------------------------------------- #
# Global configuration
# --------------------------------------------------------------------------- #
# SETTINGS. The box is a square from 0 to 1, cut into a 32 x 32 grid of points.
G = 32                      # grid points per side (unit square domain)  # points along each side
H = 1.0 / (G - 1)           # grid spacing  # distance between two neighbouring points
SIGMA = 0.04                # width of each Gaussian line charge (~1.3 grid cells)  # how "wide" each charge is drawn
KMAX = 4                    # maximum number of charges per configuration  # the AI is trained with at most 4 charges
POS_LO, POS_HI = 0.12, 0.88  # charges are placed away from the grounded walls  # keep charges away from the walls
OUT_DIR = "outputs"  # folder for saved results

_xs = np.linspace(0.0, 1.0, G)  # 32 equally spaced positions from 0 to 1
_X, _Y = np.meshgrid(_xs, _xs)          # X varies along columns, Y along rows  # x and y position of every grid point
XT = torch.tensor(_X)                   # float64 grids (cast on use)  # x grid as a PyTorch tensor
YT = torch.tensor(_Y)  # y grid as a PyTorch tensor
RHO_SCALE = 1.0 / (2.0 * np.pi * SIGMA ** 2)   # makes a Gaussian integrate to q  # scale so each charge's total equals q


# --------------------------------------------------------------------------- #
# 1. Physics: sources, Poisson solvers, electric field
# --------------------------------------------------------------------------- #
# A computer grid cannot hold an infinitely small charge, so each charge is drawn
# as a small smooth hill (Gaussian). B = number of cases, K = charges per case.
def source_map(pos, q):  # turns charge positions and values into a grid picture
    """Unit-peak Gaussian splat of the charges. pos:(B,K,2) q:(B,K) -> (B,G,G).
    Differentiable w.r.t. both positions and charge values."""
    xt, yt = XT.to(pos.dtype), YT.to(pos.dtype)  # grids in the same number type
    dx = xt[None, None] - pos[..., 0][..., None, None]  # x distance from each grid point to each charge
    dy = yt[None, None] - pos[..., 1][..., None, None]  # y distance
    g = torch.exp(-(dx ** 2 + dy ** 2) / (2 * SIGMA ** 2))  # hill shape: 1 at the charge, fading away
    return (q[..., None, None] * g).sum(1)  # multiply by charge value and add all charges


def efield(V):  # electric field from potential
    """E = -grad(V) with central differences. V:(B,G,G) -> (Ex, Ey)."""
    dVdy, dVdx = torch.gradient(V, spacing=H, dim=(1, 2))  # slope of V in y and x directions
    return -dVdx, -dVdy  # field points "downhill", so put a minus sign


# THE PHYSICS SOLVER (the correct answer). Poisson's equation says how the charges
# shape the potential V. On a grid, each point is linked to its 4 neighbours, which
# gives 900 linear equations (30 x 30 inner points). We solve them together as A V = rho.
class PoissonSolver:  # the exact solver
    """-laplacian(V) = rho on the unit square with V = 0 on the boundary."""

    def __init__(self):  # prepare once when the solver is created
        n = G - 2  # inner points per side (walls are already known: 0)
        T = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n))  # 1-D "neighbour difference" matrix
        I = sp.identity(n)  # identity matrix
        self.n = n  # remember the size
        self.A = (-(sp.kron(I, T) + sp.kron(T, I)) / H ** 2).tocsc()  # build the 2-D equation matrix
        self.lu = spla.splu(self.A)  # factorise once so later solves are very fast

    def solve_direct(self, rho):  # fast method
        """Sparse LU solve. rho:(B,G,G) numpy float64 -> V:(B,G,G)."""
        rho = np.asarray(rho).reshape(-1, G, G)  # make sure the input is a stack of grids
        rhs = rho[:, 1:-1, 1:-1].reshape(len(rho), -1).T  # take inner points and line them up as columns
        sol = self.lu.solve(rhs)  # solve all cases at once
        V = np.zeros_like(rho)  # empty potential grids (walls stay 0)
        V[:, 1:-1, 1:-1] = sol.T.reshape(-1, self.n, self.n)  # put the answers back inside the walls
        return V  # give back the potential

    @staticmethod
    # A slower, simpler method, used only for speed comparison. It repeats
    # "new value = average of 4 neighbours + charge" until the error is small.
    def solve_jacobi(rho, tol=1e-3, max_iter=20000):  # iterative method
        """Classical iterative solver (baseline). rho:(G,G) -> (V, iterations)."""
        V = np.zeros((G, G))  # start with zero everywhere
        src = H ** 2 * rho  # charge term used in each update
        rho_norm = np.linalg.norm(rho[1:-1, 1:-1]) + 1e-30  # size of the charge, to judge the error
        for it in range(1, max_iter + 1):  # repeat many times
            V[1:-1, 1:-1] = 0.25 * (V[:-2, 1:-1] + V[2:, 1:-1] + V[1:-1, :-2]  # update every inner point from its neighbours
                                    + V[1:-1, 2:] + src[1:-1, 1:-1])  # plus the charge at that point
            if it % 50 == 0:  # check only every 50 steps (saves time)
                lap = -(V[:-2, 1:-1] + V[2:, 1:-1] + V[1:-1, :-2] + V[1:-1, 2:]  # apply the equation to the current answer
                        - 4 * V[1:-1, 1:-1]) / H ** 2  # (continued)
                if np.linalg.norm(lap - rho[1:-1, 1:-1]) / rho_norm < tol:  # is it close enough to the real charges?
                    break  # yes: stop
        return V, it  # answer and number of steps used


def solve_config(solver, pos, q):  # shortcut: charges in, true potential out
    """True solver for configurations given as torch tensors (B,K,2), (B,K)."""
    rho = (source_map(pos.double(), q.double()) * RHO_SCALE).numpy()  # draw the charges as a grid
    return solver.solve_direct(rho)  # solve it


# --------------------------------------------------------------------------- #
# 2. Dataset
# --------------------------------------------------------------------------- #
def sample_configs(n, rng):  # invents random charge setups
    k = rng.integers(1, KMAX + 1, size=n)  # each gets 1 to 4 charges
    pos = rng.uniform(POS_LO, POS_HI, (n, KMAX, 2))  # random positions
    q = rng.uniform(0.3, 1.0, (n, KMAX)) * rng.choice([-1.0, 1.0], (n, KMAX))  # random strength and random sign
    q = q * (np.arange(KMAX)[None] < k[:, None])      # unused slots -> 0  # switch off the unused charge slots
    return torch.tensor(pos), torch.tensor(q), k  # return positions, values and counts


def make_dataset(n, solver, rng):  # builds examples for the AI to learn from
    pos, q, k = sample_configs(n, rng)  # random setups
    V = solve_config(solver, pos, q)  # correct answers from the solver
    return {"pos": pos, "q": q, "k": k, "V": torch.tensor(V)}  # keep them together


# --------------------------------------------------------------------------- #
# 3. AI surrogate
# --------------------------------------------------------------------------- #
# THE AI MODEL. A convolutional neural network (CNN) looks at the charge picture and
# draws the potential picture. "Dilated" means a filter skips pixels so it can see far
# away, which matters because every charge affects the whole box.
class FieldNet(nn.Module):  # the network
    """Dilated residual CNN: (source map, x, y) -> potential map V (normalised)."""

    def __init__(self, ch=24, dilations=(1, 2, 4, 8, 16, 1)):  # 24 feature channels; six layers with growing view distance
        super().__init__()  # set up the parent class
        self.stem = nn.Conv2d(3, ch, 3, padding=1)  # first layer: 3 input pictures (charges, x, y)
        self.blocks = nn.ModuleList(  # the middle layers
            [nn.Conv2d(ch, ch, 3, padding=d, dilation=d) for d in dilations])  # one layer for each view distance
        self.head = nn.Conv2d(ch, 1, 3, padding=1)  # last layer: one output picture (V)
        mask = torch.zeros(G, G)  # start with all zeros
        mask[1:-1, 1:-1] = 1.0           # hard Dirichlet boundary condition V = 0  # 1 inside, 0 on the walls, so walls are always V = 0
        self.register_buffer("mask", mask)  # store the mask with the model

    def forward(self, x):  # how data flows through the network
        h = F.gelu(self.stem(x))  # first layer plus activation
        for blk in self.blocks:  # each middle layer
            h = h + F.gelu(blk(h))  # add its output to the old value (easier to learn)
        return self.head(h)[:, 0] * self.mask  # make the output and force walls to zero


class Surrogate:  # wrapper that makes the network easy to use
    """Wraps the network with normalisation so it maps (pos, q) -> V in physical units."""

    def __init__(self, net, v_scale, e_scale):  # needs the network and two scaling numbers
        self.net, self.v_scale, self.e_scale = net, float(v_scale), float(e_scale)  # store them
        self.xc = (XT.float() * 2 - 1)[None, None]  # x position picture, from -1 to 1
        self.yc = (YT.float() * 2 - 1)[None, None]  # y position picture, from -1 to 1

    def inputs(self, pos, q):  # prepares the network input
        s = source_map(pos.float(), q.float())[:, None]  # charge picture
        n = s.shape[0]  # number of cases
        return torch.cat([s, self.xc.expand(n, -1, -1, -1), self.yc.expand(n, -1, -1, -1)], 1)  # stack charge, x and y pictures

    def __call__(self, pos, q):  # positions and charges in, potential out
        return self.net(self.inputs(pos, q)) * self.v_scale  # predict, then return to real units


# HOW MISTAKES ARE MEASURED. We compare both the potential V and the field E with the
# solver's answer. Note: the name says "physics-informed", but it does not test
# Poisson's equation directly. It only compares with solver data.
def physics_informed_loss(pred_n, true_n, k_e):  # training error (loss)
    """MSE on V plus MSE on E = -grad(V) (field consistency)."""
    l_v = F.mse_loss(pred_n, true_n)  # error in potential
    ex_p, ey_p = efield(pred_n)  # predicted field
    ex_t, ey_t = efield(true_n)  # true field
    l_e = F.mse_loss(k_e * ex_p, k_e * ex_t) + F.mse_loss(k_e * ey_p, k_e * ey_t)  # error in field
    return l_v + l_e, l_v, l_e  # total error and its two parts


def rel_errors(V_pred, V_true):  # percentage-style errors for testing
    """Per-sample relative L2 errors of V and of the vector field E (numpy arrays)."""
    vp, vt = torch.as_tensor(V_pred), torch.as_tensor(V_true)  # make sure both are tensors
    ex_p, ey_p = efield(vp)  # predicted field
    ex_t, ey_t = efield(vt)  # true field
    rv = (vp - vt).flatten(1).norm(dim=1) / vt.flatten(1).norm(dim=1)  # size of V mistake divided by size of true V
    num = ((ex_p - ex_t) ** 2 + (ey_p - ey_t) ** 2).flatten(1).sum(1).sqrt()  # size of field mistake
    den = (ex_t ** 2 + ey_t ** 2).flatten(1).sum(1).sqrt()  # size of true field
    return rv.numpy(), (num / den).numpy()  # one error per case for V and E


@torch.no_grad()  # no learning here
def predict(sur, pos, q, bs=500):  # predicts many cases in small groups
    out = []  # list for results
    for i in range(0, len(pos), bs):  # go group by group
        out.append(sur(pos[i:i + bs], q[i:i + bs]))  # predict this group
    return torch.cat(out)  # join the results


# TRAINING. The AI sees many solved examples, guesses, measures its mistake and
# adjusts itself. One full pass over all examples is called an epoch.
def train_model(args, solver, rng):  # trains the model
    t0 = time.time()  # start the clock
    print(f"Generating data ({args.n_train} train / {args.n_val} val / {args.n_test} test) ...")  # progress message
    train = make_dataset(args.n_train, solver, rng)  # examples to learn from
    val = make_dataset(args.n_val, solver, rng)  # examples to check progress
    test = make_dataset(args.n_test, solver, rng)  # examples kept for the final test
    print(f"  data ready in {time.time() - t0:.1f} s")  # time taken

    v_scale = train["V"].std().item()  # typical size of V, used to scale numbers
    ex, ey = efield(train["V"])  # field of the training examples
    e_scale = torch.cat([ex.flatten(), ey.flatten()]).std().item()  # typical size of E
    net = FieldNet(ch=args.channels)  # new, untrained network
    sur = Surrogate(net, v_scale, e_scale)  # wrap it
    k_e = v_scale / e_scale  # balances V and E errors
    n_params = sum(p.numel() for p in net.parameters())  # count the learnable numbers
    print(f"Model parameters: {n_params:,}")  # show the count

    x_train = sur.inputs(train["pos"], train["q"])  # training inputs
    y_train = (train["V"] / v_scale).float()  # correct answers, scaled
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-5)  # optimiser: adjusts the network's numbers
    steps = args.epochs * int(np.ceil(args.n_train / args.batch))  # total number of updates
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)  # learning speed rises, then falls

    history = {"epoch": [], "train_loss": [], "val_rel_V": []}  # record of progress
    for ep in range(1, args.epochs + 1):  # for each epoch
        net.train()  # learning mode
        perm = torch.randperm(args.n_train)  # shuffle the examples
        total = 0.0  # running error
        for i in range(0, args.n_train, args.batch):  # take 64 examples at a time
            idx = perm[i:i + args.batch]  # which examples
            loss, _, _ = physics_informed_loss(net(x_train[idx]), y_train[idx], k_e)  # guess and measure the mistake
            opt.zero_grad()  # clear old directions
            loss.backward()  # find which way to change each number
            opt.step()  # make the change
            sched.step()  # update the learning speed
            total += loss.item() * len(idx)  # add to the running error
        net.eval()  # testing mode
        vp = predict(sur, val["pos"], val["q"])  # predict the check examples
        rv, _ = rel_errors(vp, val["V"])  # measure their error
        history["epoch"].append(ep)  # save epoch number
        history["train_loss"].append(total / args.n_train)  # save average training error
        history["val_rel_V"].append(float(rv.mean()))  # save check error
        print(f"epoch {ep:3d}/{args.epochs}  loss {total / args.n_train:.5f}  "  # print progress
              f"val relErr(V) {rv.mean() * 100:.2f}%  [{time.time() - t0:.0f}s]")  # (continued)

    torch.save({"state_dict": net.state_dict(), "v_scale": v_scale, "e_scale": e_scale,  # save the trained model
                "channels": args.channels}, os.path.join(OUT_DIR, "efield_model.pt"))  # (continued)
    return sur, test, history, n_params, time.time() - t0  # return model, test data and statistics


def load_surrogate(path=None):  # loads a saved model
    path = path or os.path.join(OUT_DIR, "efield_model.pt")  # default file location
    ck = torch.load(path, map_location="cpu")  # read the file
    net = FieldNet(ch=ck["channels"])  # build an empty network of the same size
    net.load_state_dict(ck["state_dict"])  # fill in the trained numbers
    net.eval()  # testing mode
    return Surrogate(net, ck["v_scale"], ck["e_scale"])  # ready to use


# --------------------------------------------------------------------------- #
# 4. Evaluation + speed benchmark
# --------------------------------------------------------------------------- #
def evaluate(sur, test):  # final accuracy test on unseen cases
    vp = predict(sur, test["pos"], test["q"])  # AI predictions
    rv, re = rel_errors(vp, test["V"])  # errors
    res = {"rel_V_mean": float(rv.mean()), "rel_V_median": float(np.median(rv)),  # average and middle (median) errors
           "rel_E_mean": float(re.mean()), "rel_E_median": float(np.median(re)),  # same for the field
           "by_k": {}}  # results by number of charges
    for k in range(1, KMAX + 1):  # 1, 2, 3 and 4 charges
        m = test["k"] == k  # pick cases with k charges
        res["by_k"][str(k)] = {"rel_V": float(rv[m].mean()), "rel_E": float(re[m].mean()),  # their average errors
                               "n": int(m.sum())}  # how many cases
    return res, vp  # results and predictions


@torch.no_grad()
# SPEED TEST: time per case for the three methods. On this small grid the direct
# solver is usually faster than the AI, so do not claim the AI is the fastest.
def benchmark_speed(sur, solver, test, n_jac=20, n_rep=5):  # timing function
    """Milliseconds per configuration for each method (single CPU run)."""
    pos, q = test["pos"], test["q"]  # test charges
    rho = (source_map(pos.double(), q.double()) * RHO_SCALE).numpy()  # charge grids for the solvers
    out = {}  # empty results

    t = time.perf_counter()  # start clock
    iters = [solver.solve_jacobi(rho[i])[1] for i in range(n_jac)]  # run the slow method a few times
    out["jacobi_ms"] = (time.perf_counter() - t) / n_jac * 1e3  # milliseconds per case
    out["jacobi_iters"] = float(np.mean(iters))  # average number of steps

    t = time.perf_counter()  # start clock
    for _ in range(n_rep):  # repeat for a steadier result
        solver.solve_direct(rho[:200])  # direct solver on 200 cases together
    out["direct_batch_ms"] = (time.perf_counter() - t) / (n_rep * 200) * 1e3  # time per case
    t = time.perf_counter()  # start clock
    for i in range(50):  # 50 times
        solver.solve_direct(rho[i:i + 1])  # one case at a time
    out["direct_single_ms"] = (time.perf_counter() - t) / 50 * 1e3  # time per case

    sur(pos[:8], q[:8])                                     # warm-up  # first run is slow, so do it before timing
    t = time.perf_counter()  # start clock
    for i in range(50):  # 50 times
        sur(pos[i:i + 1], q[i:i + 1])  # AI on one case
    out["nn_single_ms"] = (time.perf_counter() - t) / 50 * 1e3  # time per case
    t = time.perf_counter()  # start clock
    for _ in range(n_rep):  # repeat
        sur(pos[:200], q[:200])  # AI on 200 cases together
    out["nn_batch_ms"] = (time.perf_counter() - t) / (n_rep * 200) * 1e3  # time per case
    return out  # all timings


# --------------------------------------------------------------------------- #
# 5. Optimal charge configuration
# --------------------------------------------------------------------------- #
# OPTIMISATION: the reverse question. "Where should I put charges to get a chosen
# field?" Goal: an even field of 0.5 pointing right inside a small rectangle.
REGION = (0.60, 0.85, 0.35, 0.65)   # target region x0,x1,y0,y1 (unit-square coordinates)  # the target rectangle
KEEP_OUT = 0.06                     # charges must stay this far outside the region  # safety gap around it
E_TARGET = 0.5                      # desired uniform field  (Ex = 0.5, Ey = 0)  # wanted field strength


def region_mask():  # marks which grid points are in the rectangle
    x0, x1, y0, y1 = REGION  # its edges
    return torch.tensor((_X >= x0) & (_X <= x1) & (_Y >= y0) & (_Y <= y1)).float()  # 1 inside, 0 outside


def target_error(ex, ey, mask):  # how far the field is from the goal
    """Mean squared deviation from the target field inside the region, per config."""
    return (((ex - E_TARGET) ** 2 + ey ** 2) * mask).sum((1, 2)) / mask.sum()  # average squared mistake inside the rectangle


def keep_out_depth(pos):  # detects charges that are too close
    """>0 when a charge is inside the (expanded) target region; used as a penalty."""
    x0, x1, y0, y1 = REGION  # rectangle edges
    m = KEEP_OUT  # the gap
    d = torch.stack([pos[..., 0] - (x0 - m), (x1 + m) - pos[..., 0],  # distance inside each of the four sides
                     pos[..., 1] - (y0 - m), (y1 + m) - pos[..., 1]], -1)  # (continued)
    return F.relu(d.min(-1).values)  # zero if outside, positive if inside


# It starts with 32 random layouts and nudges all of them 500 times. Each nudge
# moves charges in the direction that lowers the error. The AI is used because we
# can ask it for that direction.
def optimise_configuration(sur, solver, k=4, restarts=32, steps=500, seed=1):  # the optimiser
    torch.manual_seed(seed)  # same random numbers every run
    mask = region_mask()  # target area
    a = (torch.randn(restarts, k, 2) * 0.9).requires_grad_()  # free numbers for positions
    b = (torch.randn(restarts, k) * 0.9).requires_grad_()  # free numbers for charge values
    opt = torch.optim.Adam([a, b], lr=0.05)  # optimiser for these numbers
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)  # steps get smaller over time

    def params():  # turns free numbers into allowed values
        return POS_LO + (POS_HI - POS_LO) * torch.sigmoid(a), torch.tanh(b)  # positions inside the box, charges between -1 and 1

    with torch.no_grad():                       # configuration before optimisation  # just looking, no learning
        pos0, q0 = params()  # starting layouts
        pos0, q0 = pos0.clone(), q0.clone()  # keep a copy
    for _ in range(steps):  # 500 improvement steps
        pos, q = params()  # current layouts
        ex, ey = efield(sur(pos, q))  # field predicted by the AI
        loss = (target_error(ex, ey, mask) + 5.0 * (keep_out_depth(pos) ** 2).sum(1)).sum()  # error plus a penalty for breaking the gap rule
        opt.zero_grad()  # clear old directions
        loss.backward()  # find the direction of improvement
        opt.step()  # move the charges
        sched.step()  # shrink the step size

    with torch.no_grad():  # now just check the results
        pos, q = params()  # final layouts
        ex, ey = efield(sur(pos, q))  # their fields
        valid = (keep_out_depth(pos) <= 1e-6).all(1)       # respects the keep-out zone  # which ones obey the gap rule
        sur_err = target_error(ex, ey, mask)  # their errors
        sur_err[~valid] = float("inf")  # reject rule-breakers
        best = int(sur_err.argmin())  # pick the best
        pos_b, q_b = pos[best:best + 1], q[best:best + 1]  # its positions and charges
        V_true = torch.tensor(solve_config(solver, pos_b, q_b))  # check it with the true solver
        ex_t, ey_t = efield(V_true)  # true field
        true_err = target_error(ex_t, ey_t, mask).item()  # true error
        # random-search baseline evaluated with the TRUE solver
        rng = np.random.default_rng(seed)  # random numbers
        pr, qr, _ = sample_configs(5000, rng)  # 5000 random layouts to compare against
        qr = qr * (torch.arange(KMAX)[None] < k).to(qr.dtype)    # same number of charges  # limit to k slots (note: these still have 1 to 4 charges)
        ok = (keep_out_depth(pr.float()) <= 1e-6).all(1)  # which obey the gap rule
        pr, qr = pr[ok], qr[ok]  # keep only those
        Vr = torch.tensor(solve_config(solver, pr, qr))  # solve them truly
        exr, eyr = efield(Vr)  # their fields
        errs = target_error(exr, eyr, mask)  # their errors
        rb = int(errs.argmin())  # best random one
        sel = mask.bool()  # points inside the rectangle
        reg_ex = ex_t[0][sel]  # Ex there
        reg_ey = ey_t[0][sel]  # Ey there
        res = {  # collect all results
            "target": E_TARGET, "region": list(REGION), "k": k, "restarts": restarts,  # settings used
            "steps": steps,  # (continued)
            "optimised_surrogate_mse": float(sur_err[best]),  # error the AI expected
            "optimised_true_mse": true_err,  # error the solver measured
            "optimised_true_rms_rel": float(np.sqrt(true_err) / E_TARGET),  # same as a fraction of the target
            "optimised_mean_Ex": float(reg_ex.mean()), "optimised_std_Ex": float(reg_ex.std()),  # average and spread of Ex
            "optimised_mean_abs_Ey": float(reg_ey.abs().mean()),  # leftover sideways field
            "random_best_true_mse": float(errs[rb]),  # best random error
            "random_best_true_rms_rel": float(np.sqrt(float(errs[rb])) / E_TARGET),  # as a fraction
            "random_median_true_rms_rel": float(np.sqrt(float(errs.median())) / E_TARGET),  # typical random error
            "n_random": int(len(pr)),  # how many random layouts were valid
            "improvement_vs_random_best": float(errs[rb] / max(true_err, 1e-12)),  # ratio of squared errors (random / optimised)
            "config_pos": pos_b[0].tolist(), "config_q": q_b[0].tolist(),  # the winning layout
        }
    extra = {"pos_opt": pos_b, "q_opt": q_b, "V_opt": V_true,  # data needed to draw pictures
             "pos_rand": pr[rb:rb + 1], "q_rand": qr[rb:rb + 1], "V_rand": Vr[rb:rb + 1]}  # (continued)
    return res, extra  # return numbers and data


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _plot_field(ax, V, pos, q, title, vlim, cmap="RdBu_r"):  # draws one field picture
    import matplotlib.pyplot as plt  # noqa: F401  # plotting library
    ex, ey = efield(V[None])  # field from V
    im = ax.imshow(V, origin="lower", extent=[0, 1, 0, 1], cmap=cmap,  # coloured potential map
                   vmin=-vlim, vmax=vlim, interpolation="bilinear")  # colour limits
    ax.streamplot(_xs, _xs, ex[0].numpy(), ey[0].numpy(), color="k", density=1.0,  # field lines
                  linewidth=0.5, arrowsize=0.6)  # line style
    for (px, py), qq in zip(pos, q):  # for each charge
        if abs(qq) > 1e-9:  # skip empty slots
            ax.plot(px, py, "o", ms=9, mfc="#F5A524" if qq > 0 else "#1FB5C4", mec="k", mew=1)  # coloured dot
            ax.text(px, py, "+" if qq > 0 else "−", ha="center", va="center",  # plus or minus sign
                    fontsize=8, fontweight="bold")  # (continued)
    ax.set_title(title, fontsize=11)  # picture title
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(0, 1); ax.set_ylim(0, 1)  # hide axis numbers
    return im  # return the colour image


def make_figures(sur, test, vp, opt_res=None, opt_extra=None):  # creates the report pictures
    import matplotlib  # plotting library
    matplotlib.use("Agg")  # draw to files, no window
    import matplotlib.pyplot as plt  # plot tools
    from matplotlib.patches import Rectangle  # for the dashed rectangle

    if vp is not None:  # picture 1: solver against AI
        picks = [int(np.where(test["k"] == 2)[0][0]), int(np.where(test["k"] == 4)[0][0])]  # one case with 2 charges and one with 4
        fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.8))  # 2 rows, 3 columns
        for r, i in enumerate(picks):  # for each case
            vt, vpi = test["V"][i], vp[i]  # true and predicted V
            vlim = float(vt.abs().max()) * 0.8  # colour limit
            pos, q = test["pos"][i].numpy(), test["q"][i].numpy()  # its charges
            _plot_field(axes[r, 0], vt, pos, q, f"Solver (truth) — {int(test['k'][i])} charges", vlim)  # left: solver
            _plot_field(axes[r, 1], vpi, pos, q, "AI prediction", vlim)  # middle: AI
            err = (vpi - vt).abs()  # difference between them
            im = axes[r, 2].imshow(err, origin="lower", extent=[0, 1, 0, 1], cmap="magma",  # right: error map
                                   vmin=0, vmax=float(vt.abs().max()) * 0.05)  # (continued)
            axes[r, 2].set_title(f"|error| (colour max = 5% of peak V)", fontsize=11)  # title
            axes[r, 2].set_xticks([]); axes[r, 2].set_yticks([])  # hide axis numbers
        fig.tight_layout()  # tidy the layout
        fig.savefig(os.path.join(OUT_DIR, "fig_field_comparison.png"), dpi=160)  # save the picture
        plt.close(fig)  # free memory

    if opt_res is not None:  # picture 2: random against optimised
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))  # two side by side
        x0, x1, y0, y1 = REGION  # rectangle edges
        for ax, key, title in [(axes[0], "rand", f"Best of {opt_res['n_random']} random configs "  # left: best random
                                f"(RMS error {opt_res['random_best_true_rms_rel'] * 100:.0f}%)"),  # (title text)
                               (axes[1], "opt", f"AI-optimised "  # right: optimised
                                f"(RMS error {opt_res['optimised_true_rms_rel'] * 100:.0f}%)")]:  # (title text)
            V = opt_extra[f"V_{key}"][0]  # potential to draw
            pos, q = opt_extra[f"pos_{key}"][0].numpy(), opt_extra[f"q_{key}"][0].numpy()  # charges to draw
            _plot_field(ax, V, pos, q, title, float(V.abs().max()) * 0.7)  # draw it
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#E4572E",  # dashed target rectangle
                                   lw=2.2, ls="--"))  # (continued)
        fig.tight_layout()  # tidy
        fig.savefig(os.path.join(OUT_DIR, "fig_optimisation.png"), dpi=160)  # save
        plt.close(fig)  # close


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():  # the program starts here
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # reads terminal commands
    ap.add_argument("mode", choices=["train", "optimize", "all"])  # what to do: train, optimize or all
    ap.add_argument("--n-train", type=int, default=5000)  # number of training examples
    ap.add_argument("--n-val", type=int, default=500)  # number of check examples
    ap.add_argument("--n-test", type=int, default=500)  # number of test examples
    ap.add_argument("--epochs", type=int, default=24)  # passes over the data
    ap.add_argument("--batch", type=int, default=64)  # examples per step
    ap.add_argument("--channels", type=int, default=24)  # network size
    ap.add_argument("--lr", type=float, default=2e-3)  # learning speed
    ap.add_argument("--seed", type=int, default=0)  # random seed
    args = ap.parse_args()  # read the choices

    os.makedirs(OUT_DIR, exist_ok=True)  # create the output folder
    torch.manual_seed(args.seed)  # same results each run
    rng = np.random.default_rng(args.seed)  # random generator
    solver = PoissonSolver()  # create the solver
    res_path = os.path.join(OUT_DIR, "results.json")  # results file
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}  # load old results if any

    test = vp = None  # nothing yet
    if args.mode in ("train", "all"):  # if training was asked for
        sur, test, history, n_params, secs = train_model(args, solver, rng)  # train
        ev, vp = evaluate(sur, test)  # test accuracy
        speed = benchmark_speed(sur, solver, test)  # test speed
        results.update({"config": {"grid": G, "sigma": SIGMA, "kmax": KMAX, "n_train": args.n_train,  # store settings and results
                                   "n_val": args.n_val, "n_test": args.n_test,  # (continued)
                                   "epochs": args.epochs, "channels": args.channels,  # (continued)
                                   "params": n_params, "train_seconds": secs},  # (continued)
                        "history": history, "eval": ev, "speed": speed})  # (continued)
        print(json.dumps({"eval": ev, "speed": speed}, indent=2))  # show them
    else:  # otherwise
        sur = load_surrogate()  # use the saved model

    opt_res = opt_extra = None  # nothing yet
    if args.mode in ("optimize", "all"):  # if optimising was asked for
        opt_res, opt_extra = optimise_configuration(sur, solver)  # run it
        results["optimisation"] = opt_res  # store results
        print(json.dumps(opt_res, indent=2))  # show them

    json.dump(results, open(res_path, "w"), indent=2)  # write the results file
    if test is None:                                   # optimise-only: rebuild a small test set  # if we did not train
        test = make_dataset(50, solver, np.random.default_rng(123))  # make a few test cases
        vp = predict(sur, test["pos"], test["q"])  # predict them
        make_figures(sur, test, vp, opt_res, opt_extra)  # draw pictures
    else:  # otherwise
        make_figures(sur, test, vp, opt_res, opt_extra)  # draw pictures
    print(f"Done. Results, model and figures are in ./{OUT_DIR}/")  # finished


if __name__ == "__main__":  # run main() only when this file is run directly,
    main()  # not when app.py imports it