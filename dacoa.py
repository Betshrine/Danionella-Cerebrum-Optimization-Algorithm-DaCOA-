"""Shared R2 optimizer from the supplied convergence implementation."""

import numpy as np


def clip(x, L, U):
    return np.clip(x, L, U)


def DCOA(f, L, U, dim, MaxFEs, N=30,
         p_scan=0.50, p_escape=0.20,
         scan_radius_scale=0.10, jump_scale_scale=0.30,
         micro_step=0.01, k=5, seed=0,
         use_scan=True, use_escape=True, use_school=True):
    if not 1 <= N <= MaxFEs:
        raise ValueError("Population must fit within the evaluation budget.")
    rng = np.random.RandomState(seed)
    scale = U - L
    scan_radius = scan_radius_scale * scale
    jump_scale  = jump_scale_scale  * scale
    p_s = p_scan if use_scan else 0.0
    p_e = p_escape if use_escape else 0.0
    if not use_school and p_s + p_e <= 0.0:
        raise ValueError("At least one operator must be enabled.")
    if not use_school:
        tot = p_s + p_e
        p_s, p_e = p_s/tot, p_e/tot

    X = rng.uniform(L, U, size=(N, dim))
    fvals = np.array([f(x) for x in X], dtype=float)
    nfe = N
    best_idx = int(np.argmin(fvals))
    Xbest = X[best_idx].copy()
    fbest = float(fvals[best_idx])
    curve = [(nfe, fbest)]

    while nfe < MaxFEs:
        worst_idx = int(np.argmax(fvals))
        Xworst = X[worst_idx].copy()
        for i in range(N):
            if nfe >= MaxFEs: break
            u = rng.rand()
            if u < p_s:
                n_take = min(k, MaxFEs - nfe)
                if n_take <= 0: break
                probes = clip(X[i] + scan_radius*rng.randn(n_take, dim), L, U)
                fp = np.array([f(p) for p in probes], dtype=float)
                nfe += n_take
                jb = int(np.argmin(fp))
                X_new, f_new = probes[jb], float(fp[jb])
            elif u < p_s + p_e:
                direction = X[i] - Xworst
                jump = jump_scale*(rng.rand(dim) - 0.5)
                X_new = clip(X[i] + direction - jump, L, U)
                if nfe >= MaxFEs: break
                f_new = float(f(X_new)); nfe += 1
            else:
                if N >= 3:
                    r1, r2 = rng.choice(N, 2, replace=False)
                else:
                    r1 = r2 = 0
                centroid = (X[r1] + X[r2] + Xbest) / 3.0
                X_new = clip(centroid + micro_step*rng.randn(dim), L, U)
                if nfe >= MaxFEs: break
                f_new = float(f(X_new)); nfe += 1
            if f_new < fvals[i]:
                X[i] = X_new; fvals[i] = f_new
                if f_new < fbest:
                    Xbest = X_new.copy(); fbest = f_new
        curve.append((nfe, fbest))
    return {"best": fbest, "x_best": Xbest.copy(), "nfe": nfe, "curve": curve}
