"""Run R2 benchmarks and save run-level results for analyze_results.py.

Example: python run_benchmarks.py --dimension 30 --output benchmark_30d.json
Use --functions F1 F2 for a short experiment or --suite proxy for the six
synthetic CEC-style cases. Optional --sensitivity and --ablation run the
original R2 study designs.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from dcoa import DCOA, clip


def F1_sphere(x):        return float(np.sum(x**2))
def F2_schwefel222(x):   return float(np.sum(np.abs(x)) + np.prod(np.abs(x)))
def F3_schwefel12(x):    return float(np.sum([np.sum(x[:i+1])**2 for i in range(len(x))]))
def F4_schwefel221(x):   return float(np.max(np.abs(x)))
def F5_rosenbrock(x):
    return float(np.sum(100.0*(x[1:]-x[:-1]**2)**2 + (x[:-1]-1.0)**2))
def F6_step(x):          return float(np.sum(np.floor(x + 0.5)**2))
def F7_quartic(x):
    i = np.arange(1, len(x)+1, dtype=float)
    return float(np.sum(i * x**4))

def F8_schwefel(x):
    return float(418.9829 * len(x) - np.sum(x * np.sin(np.sqrt(np.abs(x)))))
def F9_rastrigin(x):
    return float(np.sum(x**2 - 10.0*np.cos(2*np.pi*x) + 10.0))
def F10_ackley(x):
    a, b, c = 20.0, 0.2, 2.0*np.pi
    d = len(x)
    return float(-a*np.exp(-b*np.sqrt(np.sum(x**2)/d))
                 - np.exp(np.sum(np.cos(c*x))/d) + a + np.e)
def F11_griewank(x):
    return float(np.sum(x**2)/4000.0
                 - np.prod(np.cos(x/np.sqrt(np.arange(1, len(x)+1)))) + 1.0)
def F12_penalized1(x):
    a = 10.0
    y = 1.0 + (x + 1.0)/4.0
    t1 = (np.pi/len(x)) * (10.0*np.sin(np.pi*y[0])**2
         + np.sum((y[:-1]-1.0)**2 * (1.0 + 10.0*np.sin(np.pi*y[1:])**2))
         + (y[-1]-1.0)**2)
    t2 = np.sum(a * np.maximum(0.0, np.abs(x)-10.0)**2)
    return float(t1 + t2)
def F13_penalized2(x):
    a = 10.0
    t1 = np.sum((x[:-1]-1.0)**2 * (1.0 + np.sin(3.0*np.pi*x[1:])**2))
    t2 = (x[-1]-1.0)**2 * (1.0 + np.sin(2.0*np.pi*x[-1])**2)
    t3 = np.sum(a * np.maximum(0.0, np.abs(x)-5.0)**2)
    return float(0.1*(np.sin(3.0*np.pi*x[0])**2 + t1 + t2) + t3)

def F14_foxholes(x):
    A = np.array([
        [-32,-16, 0,16,32,-32,-16, 0,16,32,-32,-16, 0,16,32,-32,-16, 0,16,32,-32,-16, 0,16,32],
        [-32,-32,-32,-32,-32,-16,-16,-16,-16,-16, 0, 0, 0, 0, 0,16,16,16,16,16,32,32,32,32,32]
    ], dtype=float)
    s = 0.0
    for k in range(25):
        s += 1.0/(k + 1.0 + np.sum((x - A[:, k])**6))
    return float(1.0/(0.002 + s))

def F15_kowalik(x):
    a = np.array([[0.1957,0.1947,0.1735,0.16,0.0844,0.0627,0.0456,0.0342,0.0323,0.0235,0.0246],
                  [0.25,0.5,1.0,2.0,4.0,6.0,8.0,10.0,12.0,14.0,16.0]], dtype=float)
    b = 1.0/a[1]
    return float(np.sum((a[0] - (x[0]*(b**2 + x[1]*b))/(b**2 + x[2]*b + x[3]))**2))

def F16_sixhump(x):
    return float(4.0*x[0]**2 - 2.1*x[0]**4 + x[0]**6/3.0
                 + x[0]*x[1] - 4.0*x[1]**2 + 4.0*x[1]**4)

def F17_branin(x):
    return float((x[1] - 5.1/(2*np.pi**2)*x[0]**2 + 5/np.pi*x[0] - 6.0)**2
                 + 10.0*(1.0 - 1.0/(8*np.pi))*np.cos(x[0]) + 10.0)

def F18_goldstein(x):
    a = 1.0 + (x[0]+x[1]+1.0)**2 * (19.0 - 14.0*x[0] + 3.0*x[0]**2
                                    - 14.0*x[1] + 6.0*x[0]*x[1] + 3.0*x[1]**2)
    b = 30.0 + (2.0*x[0]-3.0*x[1])**2 * (18.0 - 32.0*x[0] + 12.0*x[0]**2
                                         + 48.0*x[1] - 36.0*x[0]*x[1] + 27.0*x[1]**2)
    return float(a*b)

_H3_A = np.array([[3,10,30],[0.1,10,35],[3,10,30],[0.1,10,35]], dtype=float)
_H3_C = np.array([1.0,1.2,3.0,3.2])
_H3_P = np.array([[0.3689,0.1170,0.2673],[0.4699,0.4387,0.7470],
                  [0.1091,0.8732,0.5547],[0.0381,0.5743,0.8828]])
def F19_hartman3(x):
    return float(-np.sum([_H3_C[i]*np.exp(-np.sum(_H3_A[i]*(x - _H3_P[i])**2)) for i in range(4)]))

_H6_A = np.array([[10,3,17,3.5,1.7,8],[0.05,10,17,0.1,8,14],
                  [3,3.5,1.7,10,17,8],[17,8,0.05,10,0.1,14]], dtype=float)
_H6_C = np.array([1.0,1.2,3.0,3.2])
_H6_P = np.array([[0.1312,0.1696,0.5569,0.0124,0.8283,0.5886],
                  [0.2329,0.4135,0.8307,0.3736,0.1004,0.9991],
                  [0.2348,0.1451,0.3522,0.2883,0.3047,0.6650],
                  [0.4047,0.8828,0.8732,0.5743,0.1091,0.0381]])
def F20_hartman6(x):
    return float(-np.sum([_H6_C[i]*np.exp(-np.sum(_H6_A[i]*(x - _H6_P[i])**2)) for i in range(4)]))

_SHK1_A = np.array([[4,4,4,4],[1,1,1,1],[8,8,8,8],[6,6,6,6],[3,7,3,7],
                    [2,9,2,9],[5,5,3,3],[8,1,8,1],[6,2,6,2],[7,3.6,7,3.6]], dtype=float)
_SHK1_C = np.array([0.1,0.2,0.2,0.4,0.4,0.6,0.3,0.7,0.5,0.5])
def F21_shekel1(x):
    return float(-np.sum([1.0/(_SHK1_C[i] + np.sum((x - _SHK1_A[i])**2)) for i in range(10)]))

_SHK2_A = np.array([[4,4,4,4],[1,1,1,1],[8,8,8,8],[6,6,6,6],[3,7,3,7],
                    [2,9,2,9],[5,5,3,3]], dtype=float)
_SHK2_C = np.array([0.1,0.2,0.2,0.4,0.4,0.6,0.3])
def F22_shekel2(x):
    return float(-np.sum([1.0/(_SHK2_C[i] + np.sum((x - _SHK2_A[i])**2)) for i in range(7)]))

_SHK3_A = np.array([[4,4,4,4],[1,1,1,1],[8,8,8,8],[6,6,6,6],[3,7,3,7]], dtype=float)
_SHK3_C = np.array([0.1,0.2,0.2,0.4,0.4])
def F23_shekel3(x):
    return float(-np.sum([1.0/(_SHK3_C[i] + np.sum((x - _SHK3_A[i])**2)) for i in range(5)]))


# =============================================================================
# 2. CEC2017 — official via opfunu, or CEC2017-style proxy
# =============================================================================
def rotation_matrix(dim, seed):
    rng = np.random.RandomState(seed)
    Q, R = np.linalg.qr(rng.randn(dim, dim))
    return Q * np.sign(np.diag(R))[None, :]

def make_shift(dim, seed, scale=1.0):
    rng = np.random.RandomState(seed)
    return rng.uniform(-100.0, 100.0, dim) * scale

def _sphere(x):  return float(np.sum(x**2))
def _ellipsoid(x):
    n = len(x); i = np.arange(1, n+1, dtype=float)
    return float(np.sum((10.0**((i-1)/(n-1))) * x**2))
def _rastrigin(x): return float(np.sum(x**2 - 10.0*np.cos(2*np.pi*x) + 10.0))
def _ackley(x):
    d = len(x)
    return float(-20.0*np.exp(-0.2*np.sqrt(np.sum(x**2)/d))
                 - np.exp(np.sum(np.cos(2*np.pi*x))/d) + 20.0 + np.e)

class CECFunc:
    def __init__(self, base, shift, Q):
        self.base = base; self.shift = shift; self.Q = Q
    def __call__(self, x):
        return self.base(self.Q @ (x - self.shift))

class HybridFunc:
    def __init__(self, bases, splits):
        self.bases = bases; self.splits = splits
    def __call__(self, x):
        s = 0.0; lo = 0
        for f, n in zip(self.bases, self.splits):
            s += f(x[lo:lo+n]); lo += n
        return float(s)

class CompositionFunc:
    def __init__(self, bases, weights, sigmas):
        self.bases = bases
        self.weights = np.array(weights, dtype=float)
        self.sigmas  = np.array(sigmas, dtype=float)
    def __call__(self, x):
        vals = np.array([f(x) for f in self.bases], dtype=float)
        w = np.exp(-np.abs(vals) / self.sigmas)
        w = np.maximum(w, 1e-12); w = w / w.sum()
        return float(np.sum(w * (self.weights * vals + self.weights)))

def build_cec2017_style(dim, base_seed=1717):
    fns = {}
    fns["C17-F1"] = CECFunc(_ellipsoid, make_shift(dim, base_seed+1), rotation_matrix(dim, base_seed+2))
    fns["C17-F3"] = CECFunc(_sphere,    make_shift(dim, base_seed+3), rotation_matrix(dim, base_seed+4))
    fns["C17-F4"] = CECFunc(_rastrigin, make_shift(dim, base_seed+5), rotation_matrix(dim, base_seed+6))
    fns["C17-F8"] = CECFunc(_ackley,    make_shift(dim, base_seed+7), rotation_matrix(dim, base_seed+8))
    split = dim // 3
    splits = [split, split, dim - 2*split]
    f_a = CECFunc(_sphere,    make_shift(split, base_seed+11), rotation_matrix(split, base_seed+12))
    f_b = CECFunc(_ellipsoid, make_shift(split, base_seed+13), rotation_matrix(split, base_seed+14))
    f_c = CECFunc(_rastrigin, make_shift(dim-2*split, base_seed+15), rotation_matrix(dim-2*split, base_seed+16))
    fns["C17-Hyb"] = HybridFunc([f_a, f_b, f_c], splits)
    comp = [
        CECFunc(_rastrigin, make_shift(dim, base_seed+21), rotation_matrix(dim, base_seed+22)),
        CECFunc(_ackley,    make_shift(dim, base_seed+23), rotation_matrix(dim, base_seed+24)),
        CECFunc(_ellipsoid, make_shift(dim, base_seed+25), rotation_matrix(dim, base_seed+26)),
    ]
    fns["C17-Comp"] = CompositionFunc(comp, weights=[1.0, 1.0, 2.0], sigmas=[1.0, 1.0, 1.0])
    return [(name, fn, -100.0, 100.0, dim) for name, fn in fns.items()]


def build_official_suite(dim):
    from opfunu.cec_based import cec2017

    functions = []
    for fid in (1, *range(3, 31)):
        function = getattr(cec2017, f"F{fid}2017")(ndim=dim)
        functions.append((f"CEC2017-F{fid}", function.evaluate, -100.0, 100.0, dim))
    return functions


def DE_rand_1_bin(f, L, U, dim, MaxFEs, N=30, F=0.5, CR=0.9, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.uniform(L, U, (N, dim))
    fvals = np.array([f(x) for x in X], dtype=float); nfe = N
    fbest = float(np.min(fvals)); curve = [(nfe, fbest)]
    while nfe < MaxFEs:
        for i in range(N):
            if nfe >= MaxFEs: break
            idxs = list(range(N)); idxs.remove(i)
            a, b, c = rng.choice(idxs, 3, replace=False)
            mutant = clip(X[a] + F*(X[b]-X[c]), L, U)
            jr = rng.randint(dim)
            trial = np.where(rng.rand(dim) < CR, mutant, X[i])
            trial[jr] = mutant[jr]
            ft = float(f(trial)); nfe += 1
            if ft < fvals[i]:
                X[i] = trial; fvals[i] = ft
                if ft < fbest: fbest = ft
        curve.append((nfe, fbest))
    return {"best": fbest, "nfe": nfe, "curve": curve}


def jDE(f, L, U, dim, MaxFEs, N=30, seed=0, F0=0.5, CR0=0.9, tau_F=0.1, tau_CR=0.1):
    rng = np.random.RandomState(seed)
    X = rng.uniform(L, U, (N, dim))
    F = np.full(N, F0); CR = np.full(N, CR0)
    fvals = np.array([f(x) for x in X], dtype=float); nfe = N
    fbest = float(np.min(fvals)); curve = [(nfe, fbest)]
    while nfe < MaxFEs:
        for i in range(N):
            if nfe >= MaxFEs: break
            Fi = 0.1 + 0.9*rng.rand() if rng.rand() < tau_F else F[i]
            CRi = rng.rand() if rng.rand() < tau_CR else CR[i]
            idxs = list(range(N)); idxs.remove(i)
            a, b, c = rng.choice(idxs, 3, replace=False)
            mutant = clip(X[a] + Fi*(X[b]-X[c]), L, U)
            jr = rng.randint(dim)
            trial = np.where(rng.rand(dim) < CRi, mutant, X[i])
            trial[jr] = mutant[jr]
            ft = float(f(trial)); nfe += 1
            if ft < fvals[i]:
                X[i] = trial; fvals[i] = ft; F[i] = Fi; CR[i] = CRi
                if ft < fbest: fbest = ft
        curve.append((nfe, fbest))
    return {"best": fbest, "nfe": nfe, "curve": curve}


def jSO(f, L, U, dim, MaxFEs, N=30, seed=0,
        F0=0.3, CR0=0.9, tau_F=0.1, tau_CR=0.1, F_cap=0.7, p_best=0.25):
    rng = np.random.RandomState(seed)
    X = rng.uniform(L, U, (N, dim))
    F = np.full(N, F0); CR = np.full(N, CR0)
    fvals = np.array([f(x) for x in X], dtype=float); nfe = N
    fbest = float(np.min(fvals)); curve = [(nfe, fbest)]
    while nfe < MaxFEs:
        order = np.argsort(fvals)
        p = max(2, int(p_best*N))
        pool_best = order[:p]
        for i in range(N):
            if nfe >= MaxFEs: break
            Fi  = 0.1 + 0.9*rng.rand() if rng.rand() < tau_F else F[i]
            CRi = rng.rand()              if rng.rand() < tau_CR else CR[i]
            pb = X[pool_best[rng.randint(len(pool_best))]]
            idxs = list(range(N)); idxs.remove(i)
            r1 = rng.choice(idxs)
            vr2 = X[rng.randint(N)]
            mutant = clip(X[i] + Fi*(pb - X[i]) + Fi*(X[r1] - vr2), L, U)
            jr = rng.randint(dim)
            trial = np.where(rng.rand(dim) < CRi, mutant, X[i])
            trial[jr] = mutant[jr]
            ft = float(f(trial)); nfe += 1
            if ft < fvals[i]:
                F[i]  = min(Fi, F_cap)
                CR[i] = CRi
                X[i] = trial; fvals[i] = ft
                if ft < fbest: fbest = ft
        curve.append((nfe, fbest))
    return {"best": fbest, "nfe": nfe, "curve": curve}


def SHADE(f, L, U, dim, MaxFEs, N=30, seed=0, H=5, p_best=0.11):
    rng = np.random.RandomState(seed)
    X = rng.uniform(L, U, (N, dim))
    fvals = np.array([f(x) for x in X], dtype=float); nfe = N
    fbest = float(np.min(fvals)); curve = [(nfe, fbest)]
    M_F = np.full(H, 0.5); M_CR = np.full(H, 0.5); k_mem = 0
    archive = []
    while nfe < MaxFEs:
        S_F, S_CR, dF = [], [], []
        order = np.argsort(fvals)
        p = max(2, int(p_best*N))
        pool_best = order[:p]
        for i in range(N):
            if nfe >= MaxFEs: break
            ri = rng.randint(H)
            F_i = M_F[ri] + 0.1*rng.standard_cauchy()
            while F_i <= 0: F_i = M_F[ri] + 0.1*rng.standard_cauchy()
            F_i = min(F_i, 1.0)
            CR_i = float(np.clip(M_CR[ri] + 0.1*rng.randn(), 0.0, 1.0))
            pb = X[pool_best[rng.randint(len(pool_best))]]
            idxs = list(range(N)); idxs.remove(i)
            r1 = rng.choice(idxs)
            pool = [X[r1]] + archive
            vr2 = pool[rng.randint(len(pool))]
            mutant = clip(X[i] + F_i*(pb - X[i]) + F_i*(X[r1] - vr2), L, U)
            jr = rng.randint(dim)
            trial = np.where(rng.rand(dim) < CR_i, mutant, X[i])
            trial[jr] = mutant[jr]
            ft = float(f(trial)); nfe += 1
            if ft < fvals[i]:
                archive.append(X[i].copy())
                if len(archive) > N: archive.pop(rng.randint(len(archive)))
                S_F.append(F_i); S_CR.append(CR_i); dF.append(fvals[i] - ft)
                X[i] = trial; fvals[i] = ft
                if ft < fbest: fbest = ft
        if S_F:
            w = np.array(dF, dtype=float); w = w / (w.sum() + 1e-12)
            M_F[k_mem]  = float(np.sum(w * np.array(S_F)**2) / (np.sum(w * np.array(S_F)) + 1e-12))
            M_CR[k_mem] = float(np.sum(w * np.array(S_CR)))
            k_mem = (k_mem + 1) % H
        curve.append((nfe, fbest))
    return {"best": fbest, "nfe": nfe, "curve": curve}


def L_SHADE(f, L, U, dim, MaxFEs, N_init=30, seed=0, H=5, p_best=0.11, N_min=4):
    rng = np.random.RandomState(seed)
    X = rng.uniform(L, U, (N_init, dim))
    fvals = np.array([f(x) for x in X], dtype=float); nfe = N_init
    fbest = float(np.min(fvals)); curve = [(nfe, fbest)]
    M_F = np.full(H, 0.5); M_CR = np.full(H, 0.5); k_mem = 0
    archive = []
    while nfe < MaxFEs:
        N_cur = len(X)
        N_target = max(N_min, int(round(N_init * (1 - nfe/MaxFEs))) + N_min)
        N_target = min(N_target, N_cur)
        order = np.argsort(fvals)
        if N_target < N_cur:
            X = X[order][:N_target].copy(); fvals = fvals[order][:N_target].copy()
            N_cur = N_target
        S_F, S_CR, dF = [], [], []
        p = max(2, int(p_best*N_cur))
        pool_best = np.argsort(fvals)[:p]
        for i in range(N_cur):
            if nfe >= MaxFEs: break
            ri = rng.randint(H)
            F_i = M_F[ri] + 0.1*rng.randn()
            while F_i <= 0: F_i = M_F[ri] + 0.1*rng.randn()
            F_i = min(F_i, 1.0)
            CR_i = float(np.clip(M_CR[ri] + 0.1*rng.randn(), 0.0, 1.0))
            pb = X[pool_best[rng.randint(len(pool_best))]]
            idxs = list(range(N_cur)); idxs.remove(i)
            r1 = rng.choice(idxs)
            pool = [X[r1]] + archive
            vr2 = pool[rng.randint(len(pool))]
            mutant = clip(X[i] + F_i*(pb - X[i]) + F_i*(X[r1] - vr2), L, U)
            jr = rng.randint(dim)
            trial = np.where(rng.rand(dim) < CR_i, mutant, X[i])
            trial[jr] = mutant[jr]
            ft = float(f(trial)); nfe += 1
            if ft < fvals[i]:
                archive.append(X[i].copy())
                if len(archive) > N_init: archive.pop(rng.randint(len(archive)))
                S_F.append(F_i); S_CR.append(CR_i); dF.append(fvals[i] - ft)
                X[i] = trial; fvals[i] = ft
                if ft < fbest: fbest = ft
        if S_F:
            w = np.array(dF, dtype=float); w = w / (w.sum() + 1e-12)
            M_F[k_mem]  = float(np.sum(w * np.array(S_F)**2) / (np.sum(w * np.array(S_F)) + 1e-12))
            M_CR[k_mem] = float(np.sum(w * np.array(S_CR)))
            k_mem = (k_mem + 1) % H
        curve.append((nfe, fbest))
    return {"best": fbest, "nfe": nfe, "curve": curve}


def CMA_ES(f, L, U, dim, MaxFEs, lam=None, seed=0):
    rng = np.random.RandomState(seed)
    if lam is None: lam = 4 + int(3*math.log(dim))
    mu = lam // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu+1))
    weights = weights / weights.sum()
    mueff = 1.0 / np.sum(weights**2)
    cc = (4 + mueff/dim) / (dim + 4 + 2*mueff/dim)
    cs = (mueff + 2) / (dim + mueff + 5)
    c1 = 2.0 / ((dim + 1.3)**2 + mueff)
    cmu = min(1 - c1, 2*(mueff - 2 + 1/mueff) / ((dim + 2)**2 + mueff))
    damps = 1 + 2*max(0, math.sqrt((mueff - 1)/(dim + 1)) - 1) + cs
    chiN = math.sqrt(dim) * (1 - 1/(4*dim) + 1/(21*dim*dim))
    pc = np.zeros(dim); ps = np.zeros(dim); B = np.eye(dim)
    D = np.ones(dim); C = np.eye(dim); invsqrtC = np.eye(dim)
    sigma = 0.5 * (U - L) / 3.0
    xmean = rng.uniform(L, U, dim)
    nfe = 0; fbest = float("inf"); curve = []
    gen = 0
    while nfe < MaxFEs:
        batch_size = min(lam, MaxFEs - nfe)
        arz = rng.randn(batch_size, dim)
        ary = arz @ (B * D).T
        arx = clip(xmean + sigma * ary, L, U)
        arf = np.array([f(x) for x in arx], dtype=float)
        nfe += batch_size
        if batch_size < lam:
            fbest = min(fbest, float(arf.min()))
            curve.append((nfe, fbest))
            break
        idx = np.argsort(arf)
        xold = xmean.copy()
        xmean = np.dot(weights, arx[idx[:mu]])
        ymean = (xmean - xold) / max(sigma, 1e-12)
        ps = (1 - cs)*ps + math.sqrt(cs*(2 - cs)*mueff) * (invsqrtC @ ymean)
        hsig = np.linalg.norm(ps) / math.sqrt(1 - (1 - cs)**(2*(gen+1))) / chiN < 1.4 + 2/(dim+1)
        pc = (1 - cc)*pc + hsig * math.sqrt(cc*(2 - cc)*mueff) * ymean
        artmp = (arx[idx[:mu]] - xold) / max(sigma, 1e-12)
        C = ((1 - c1 - cmu)*C
             + c1 * (np.outer(pc, pc) + (1 - hsig)*cc*(2 - cc)*C)
             + cmu * (artmp.T @ np.diag(weights) @ artmp))
        sigma *= math.exp((cs/damps) * (np.linalg.norm(ps)/chiN - 1))
        sigma = float(np.clip(sigma, 1e-12, (U-L)))
        C = (C + C.T) / 2
        try:
            D2, B = np.linalg.eigh(C)
        except np.linalg.LinAlgError:
            B = np.eye(dim); D2 = np.ones(dim)
        D2 = np.maximum(D2, 1e-30)
        D = np.sqrt(D2)
        invsqrtC = B @ np.diag(1.0/D) @ B.T
        gen += 1
        if arf[idx[0]] < fbest: fbest = float(arf[idx[0]])
        curve.append((nfe, fbest))
    return {"best": fbest, "nfe": nfe, "curve": curve}


def ES_1p1_CMA_like(f, L, U, dim, MaxFEs, N=1, seed=0):
    rng = np.random.RandomState(seed)
    x = rng.uniform(L, U, size=dim)
    fx = float(f(x)); nfe = 1
    sigma = 0.2*(U - L); best_f = fx; curve = [(nfe, best_f)]
    success = 0; window = 20
    while nfe < MaxFEs:
        cand = clip(x + sigma*rng.randn(dim), L, U)
        fc = float(f(cand)); nfe += 1
        if fc < fx:
            x, fx = cand, fc
            success += 1
            if fc < best_f: best_f = fc
        if nfe % window == 0:
            rate = success/window
            sigma *= 1.22 if rate > 0.2 else (0.82 if rate < 0.2 else 1.0)
            sigma = float(np.clip(sigma, 1e-8, (U-L)))
            success = 0
        if nfe % 50 == 0: curve.append((nfe, best_f))
    curve.append((nfe, best_f))
    return {"best": best_f, "nfe": nfe, "curve": curve}


def MFO(f, L, U, dim, MaxFEs, N=30, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.uniform(L, U, (N, dim))
    fvals = np.array([f(x) for x in X], dtype=float); nfe = N
    fbest = float(np.min(fvals)); curve = [(nfe, fbest)]
    t = 0; T_est = max(1, MaxFEs // N)
    while nfe < MaxFEs:
        order = np.argsort(fvals); flames = X[order]
        fc = max(1, int(N - t*(N-1)/T_est))
        for i in range(N):
            if nfe >= MaxFEs: break
            fi = flames[min(i, fc-1)]
            dist = np.abs(fi - X[i]); tp = t/T_est
            X[i] = clip(dist*np.exp(-tp)*np.cos(2*np.pi*tp) + fi, L, U)
            fvals[i] = float(f(X[i])); nfe += 1
            if fvals[i] < fbest: fbest = float(fvals[i])
        t += 1
        curve.append((nfe, fbest))
    return {"best": fbest, "nfe": nfe, "curve": curve}


def MVO(f, L, U, dim, MaxFEs, N=30, seed=0):
    rng = np.random.RandomState(seed)
    pop = rng.uniform(L, U, (N, dim))
    fitness = np.array([f(x) for x in pop], dtype=float); nfe = N
    fbest = float(np.min(fitness)); curve = [(nfe, fbest)]
    t = 0; T_est = max(1, MaxFEs // N)
    while nfe < MaxFEs:
        WEP = 1 - t/T_est; TDR = 1 - (t/T_est)**(1/6)
        for i in range(N):
            if nfe >= MaxFEs: break
            if rng.rand() < WEP:
                for j in range(dim):
                    if rng.rand() < TDR:
                        pop[i, j] = pop[rng.randint(N), j]
            else:
                pop[i] = rng.uniform(L, U, dim)
            pop[i] = clip(pop[i], L, U)
            fitness[i] = float(f(pop[i])); nfe += 1
            if fitness[i] < fbest: fbest = float(fitness[i])
        t += 1
        curve.append((nfe, fbest))
    return {"best": fbest, "nfe": nfe, "curve": curve}


def CS(f, L, U, dim, MaxFEs, N=30, pa=0.25, seed=0):
    rng = np.random.RandomState(seed)
    nests = rng.uniform(L, U, (N, dim))
    fit = np.array([f(x) for x in nests], dtype=float); nfe = N
    fbest = float(np.min(fit)); curve = [(nfe, fbest)]
    def levy(d, rr):
        beta = 1.5
        sig = (math.gamma(1+beta)*math.sin(np.pi*beta/2) /
               (math.gamma((1+beta)/2)*beta*2**((beta-1)/2)))**(1/beta)
        u = rr.randn(d)*sig; v = rr.randn(d)
        return u/np.abs(v)**(1/beta)
    while nfe < MaxFEs:
        for i in range(N):
            if nfe >= MaxFEs: break
            step = levy(dim, rng)
            cuckoo = clip(nests[i] + step, L, U)
            fc = float(f(cuckoo)); nfe += 1
            j = rng.randint(N)
            if fc < fit[j]:
                nests[j] = cuckoo; fit[j] = fc
                if fc < fbest: fbest = fc
        if nfe < MaxFEs:
            ab = rng.rand(N) < pa
            if np.any(ab):
                idxs = np.where(ab)[0][:MaxFEs-nfe]
                for jj in idxs:
                    nests[jj] = rng.uniform(L, U, dim)
                    fit[jj] = float(f(nests[jj]))
                nfe += len(idxs)
                fbest = min(fbest, float(np.min(fit)))
        curve.append((nfe, fbest))
    return {"best": fbest, "nfe": nfe, "curve": curve}


def Firefly(f, L, U, dim, MaxFEs, N=30, alpha=0.5, beta0=1.0, gamma=1.0, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.uniform(L, U, (N, dim))
    fit = np.array([f(x) for x in X], dtype=float); nfe = N
    fbest = float(np.min(fit)); curve = [(nfe, fbest)]
    while nfe < MaxFEs:
        for i in range(N):
            if nfe >= MaxFEs: break
            for j in range(N):
                if fit[j] < fit[i]:
                    r = np.linalg.norm(X[i] - X[j])
                    beta = beta0*np.exp(-gamma*r*r)
                    X[i] = clip(X[i] + beta*(X[j]-X[i]) + alpha*rng.randn(dim), L, U)
                    fit[i] = float(f(X[i])); nfe += 1
                    if fit[i] < fbest: fbest = float(fit[i])
                    if nfe >= MaxFEs: break
        curve.append((nfe, fbest))
    return {"best": fbest, "nfe": nfe, "curve": curve}


def BFO(f, L, U, dim, MaxFEs, N=30, Ns=4, Nd=2, seed=0):
    rng = np.random.RandomState(seed)
    pop = rng.uniform(L, U, (N, dim))
    fit = np.array([f(x) for x in pop], dtype=float); nfe = N
    fbest = float(np.min(fit)); curve = [(nfe, fbest)]
    while nfe < MaxFEs:
        for i in range(N):
            if nfe >= MaxFEs: break
            for _ in range(Ns):
                if nfe >= MaxFEs: break
                step = rng.uniform(-1, 1, dim)
                new = clip(pop[i] + step, L, U)
                fn = float(f(new)); nfe += 1
                if fn < fit[i]:
                    fit[i] = fn; pop[i] = new
                    if fn < fbest: fbest = fn
        for _ in range(Nd):
            if nfe >= MaxFEs: break
            if rng.rand() < 0.5:
                w = int(np.argmax(fit))
                pop[w] = rng.uniform(L, U, dim)
                fn = float(f(pop[w])); nfe += 1; fit[w] = fn
                if fn < fbest: fbest = fn
        curve.append((nfe, fbest))
    return {"best": fbest, "nfe": nfe, "curve": curve}


def AVOA(f, L, U, dim, MaxFEs, N=30, seed=0,
         p1=0.6, p2=0.4, p3=0.6, L1=0.8, L2=0.2, w=2.5):
    rng = np.random.RandomState(seed)
    X = rng.uniform(L, U, (N, dim))
    fvals = np.array([f(x) for x in X], dtype=float); nfe = N
    order = np.argsort(fvals)
    best1 = X[order[0]].copy()
    best2 = X[order[1]].copy() if N > 1 else best1.copy()
    fbest = float(fvals[order[0]])
    curve = [(nfe, fbest)]
    while nfe < MaxFEs:
        t_frac = nfe / MaxFEs
        F = (2.0*rng.rand() + 1.0)*(1.0 - t_frac) + w
        order = np.argsort(fvals)
        best1 = X[order[0]].copy()
        best2 = X[order[1]].copy() if N > 1 else best1.copy()
        for i in range(N):
            if nfe >= MaxFEs: break
            if rng.rand() < L1: leader = best1
            elif rng.rand() < L1 + L2: leader = best2
            else: leader = X[rng.randint(N)]
            r = rng.rand()
            if F >= 1.0:
                if r < p1:
                    X_new = leader - np.abs(leader - X[i])*(2.0*rng.rand() - 1.0)*(1.0 - t_frac)
                else:
                    a = rng.randint(N); b = rng.randint(N)
                    X_new = (leader - np.abs(leader - X[i])*rng.rand()
                             - np.abs(X[a] - X[b])*(2.0*rng.rand() - 1.0))
            else:
                if r < p2:
                    A = 2.0*rng.rand() - 1.0
                    X_new = (np.abs(leader - X[i])*np.exp(rng.rand())
                             * np.cos(2.0*np.pi*rng.rand()) + leader) * (1.0 - A*0.5)
                elif r < p3:
                    A = 2.0*rng.rand() - 1.0
                    X_new = (leader - np.abs(leader - X[i])*A
                             * rng.rand() * np.sin(2.0*np.pi*rng.rand()))
                else:
                    X_new = (best1 + best2 + X[i]) / 3.0
            X_new = clip(X_new, L, U)
            fn = float(f(X_new)); nfe += 1
            if fn < fvals[i]:
                X[i] = X_new; fvals[i] = fn
                if fn < fbest: fbest = fn
        curve.append((nfe, fbest))
    return {"best": fbest, "nfe": nfe, "curve": curve}


def GTO(f, L, U, dim, MaxFEs, N=30, seed=0, p_migration=0.03, W_thresh=0.8):
    rng = np.random.RandomState(seed)
    X = rng.uniform(L, U, (N, dim))
    fvals = np.array([f(x) for x in X], dtype=float); nfe = N
    fbest = float(np.min(fvals)); curve = [(nfe, fbest)]
    while nfe < MaxFEs:
        si = int(np.argmin(fvals)); silver = X[si].copy()
        for i in range(N):
            if nfe >= MaxFEs: break
            if rng.rand() < p_migration:
                x_new = X[rng.randint(N)].copy()
            else:
                x_new = silver + (silver - X[i])*(1.0 - 2.0*rng.rand())*(1.0 - nfe/MaxFEs)
            x_new = clip(x_new, L, U)
            fn = float(f(x_new)); nfe += 1
            if fn < fvals[i]:
                X[i] = x_new; fvals[i] = fn
                if fn < fbest: fbest = fn
            if nfe >= MaxFEs: break
            W = rng.rand()
            if W >= W_thresh:
                g = 2.0**(1.0 - nfe/MaxFEs)
                Lr = rng.rand(dim)
                x_new = (Lr*(np.abs(silver) + np.abs(X[i])) + g*(silver - X[i])*rng.rand())
            else:
                if rng.rand() < 0.5:
                    H = rng.randn(dim)
                    x_new = silver - (silver*rng.rand() - X[i]*rng.rand()) + H*(silver - X[i])
                else:
                    i1, i2 = rng.randint(N, size=2)
                    x_new = silver - silver*rng.rand() + X[i1]*rng.rand() - X[i2]*rng.rand()
            x_new = clip(x_new, L, U)
            fn = float(f(x_new)); nfe += 1
            if fn < fvals[i]:
                X[i] = x_new; fvals[i] = fn
                if fn < fbest: fbest = fn
        curve.append((nfe, fbest))
    return {"best": fbest, "nfe": nfe, "curve": curve}


def MGO(f, L, U, dim, MaxFEs, N=30, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.uniform(L, U, (N, dim))
    fvals = np.array([f(x) for x in X], dtype=float); nfe = N
    fbest = float(np.min(fvals)); curve = [(nfe, fbest)]
    top_k = max(2, int(round(N * (1.0 - 1.0/math.e)))); top_k = min(top_k, N)
    while nfe < MaxFEs:
        order = np.argsort(fvals)
        best_male = X[order[0]].copy()
        M_strong = X[order[:top_k]].mean(axis=0)
        for i in range(N):
            if nfe >= MaxFEs: break
            a = rng.randint(N); b = rng.randint(N)
            r1 = rng.rand(); r2 = rng.rand()
            A = (2.0*rng.rand() - 1.0)*(1.0 - nfe/MaxFEs)
            c1 = (r1**2)*rng.randn(dim)
            c2 = (r2**2)*rng.randn(dim)
            if rng.rand() < 0.5:
                X_new = best_male + A*np.abs(best_male - X[i]) + c1*(best_male - X[i])
            else:
                X_new = M_strong + A*np.abs(M_strong - X[i]) + c2*(X[a] - X[b])
            X_new = clip(X_new, L, U)
            fn = float(f(X_new)); nfe += 1
            if fn < fvals[i]:
                X[i] = X_new; fvals[i] = fn
                if fn < fbest: fbest = fn
        curve.append((nfe, fbest))
    return {"best": fbest, "nfe": nfe, "curve": curve}


def PO(f, L, U, dim, MaxFEs, N=30, seed=0,
       alpha=0.5, beta=0.5, T1=0.3, T2=0.5, T3=0.7):
    rng = np.random.RandomState(seed)
    X = rng.uniform(L, U, (N, dim))
    fvals = np.array([f(x) for x in X], dtype=float); nfe = N
    fbest = float(np.min(fvals)); curve = [(nfe, fbest)]
    x_mem = X[np.argmin(fvals)].copy()
    while nfe < MaxFEs:
        order = np.argsort(fvals); best = X[order[0]].copy()
        mu = X.mean(axis=0); sig = X.std(axis=0) + 1e-12
        for i in range(N):
            if nfe >= MaxFEs: break
            r = rng.rand(); age = rng.rand()
            if r < alpha:
                X_new = best + rng.randn(dim)*sig
            elif r < alpha + beta:
                bl = 1.5
                sl = (math.gamma(1+bl)*math.sin(np.pi*bl/2) /
                      (math.gamma((1+bl)/2)*bl*2**((bl-1)/2)))**(1/bl)
                u = rng.randn(dim)*sl; v = rng.randn(dim)
                levy = u/np.abs(v)**(1/bl)
                X_new = best + levy*(mu - X[i])
            else:
                if age < T1:
                    X_new = X[i] + rng.rand()*(x_mem - X[i])
                elif age < T2:
                    X_new = best + rng.rand()*(x_mem - X[i])
                elif age < T3:
                    X_new = (x_mem + best)/2.0 + rng.randn(dim)*0.1*sig
                else:
                    X_new = best + rng.randn(dim)*0.05*sig
            X_new = clip(X_new, L, U)
            fn = float(f(X_new)); nfe += 1
            if fn < fvals[i]:
                X[i] = X_new; fvals[i] = fn
                if fn < fbest:
                    fbest = fn; x_mem = X_new.copy()
        curve.append((nfe, fbest))
    return {"best": fbest, "nfe": nfe, "curve": curve}


def FFA(f, L, U, dim, MaxFEs, N=30, seed=0,
        k_sections=4, n_global_mem=0.2, m_local_mem=0.1, alpha=0.2):
    rng = np.random.RandomState(seed)
    X = rng.uniform(L, U, (N, dim))
    fvals = np.array([f(x) for x in X], dtype=float); nfe = N
    fbest = float(np.min(fvals)); curve = [(nfe, fbest)]
    k = max(1, k_sections)
    n_glob = max(1, int(round(n_global_mem*N)))
    m_loc  = max(1, int(round(m_local_mem*N)))
    sec_size = max(1, N // k)
    while nfe < MaxFEs:
        order = np.argsort(fvals); sortedX = X[order]
        global_mem = sortedX[:n_glob]
        for s in range(k):
            lo = s*sec_size; hi = min(N, (s+1)*sec_size)
            if hi - lo < 1: continue
            local_mem = sortedX[lo:hi][:m_loc]
            for idx in range(lo, hi):
                if nfe >= MaxFEs: break
                i = order[idx]
                g = global_mem[rng.randint(len(global_mem))]
                l = local_mem[rng.randint(len(local_mem))]
                w1, w2, w3 = rng.rand(3); sw = w1 + w2 + w3 + 1e-12
                w1, w2, w3 = w1/sw, w2/sw, w3/sw
                X_new = w1*g + w2*l + w3*X[i] + alpha*rng.randn(dim)*(U - L)
                X_new = clip(X_new, L, U)
                fn = float(f(X_new)); nfe += 1
                if fn < fvals[i]:
                    X[i] = X_new; fvals[i] = fn
                    if fn < fbest: fbest = fn
        curve.append((nfe, fbest))
    return {"best": fbest, "nfe": nfe, "curve": curve}


def CHOA(f, L, U, dim, MaxFEs, N=30, seed=0,
         n_clusters=10, P_comp=0.5, P_comb=0.5):
    rng = np.random.RandomState(seed)
    X = rng.uniform(L, U, (N, dim))
    fvals = np.array([f(x) for x in X], dtype=float); nfe = N
    fbest = float(np.min(fvals)); curve = [(nfe, fbest)]
    k = max(2, min(n_clusters, N))
    while nfe < MaxFEs:
        order = np.argsort(fvals)
        leaders = X[order[:k]].copy()
        for i in range(N):
            if nfe >= MaxFEs: break
            r = rng.rand()
            if r < P_comp:
                c = rng.randint(k)
                X_new = X[i] + rng.rand()*(leaders[c] - X[i]) + 0.1*rng.randn(dim)*(U - L)
            elif r < P_comp + P_comb:
                c1, c2 = rng.randint(k, size=2)
                X_new = 0.5*(leaders[c1] + leaders[c2]) + 0.1*rng.randn(dim)*(U - L)
            else:
                c = rng.randint(k)
                X_new = X[i] + 0.5*(leaders[c] - X[i]) + 0.2*rng.randn(dim)*(U - L)
            X_new = clip(X_new, L, U)
            fn = float(f(X_new)); nfe += 1
            if fn < fvals[i]:
                X[i] = X_new; fvals[i] = fn
                if fn < fbest: fbest = fn
        curve.append((nfe, fbest))
    return {"best": fbest, "nfe": nfe, "curve": curve}


def RandomSearch(f, L, U, dim, MaxFEs, N=30, seed=0):
    rng = np.random.RandomState(seed)
    fbest = float("inf"); nfe = 0; curve = []
    for _ in range(min(N, MaxFEs)):
        x = rng.uniform(L, U, dim)
        fx = float(f(x)); nfe += 1
        if fx < fbest: fbest = fx
    curve.append((nfe, fbest))
    while nfe < MaxFEs:
        x = rng.uniform(L, U, dim)
        fx = float(f(x)); nfe += 1
        if fx < fbest: fbest = fx
        if nfe % 50 == 0: curve.append((nfe, fbest))
    curve.append((nfe, fbest))
    return {"best": fbest, "nfe": nfe, "curve": curve}


def SA(f, L, U, dim, MaxFEs, N=30, T0=1000.0, alpha=0.99, seed=0):
    rng = np.random.RandomState(seed)
    x = rng.uniform(L, U, dim); fx = float(f(x)); nfe = 1; best_f = fx; T = T0
    curve = [(nfe, best_f)]; step_scale = 0.1*(U-L)
    while nfe < MaxFEs:
        cand = clip(x + step_scale*rng.randn(dim), L, U)
        fc = float(f(cand)); nfe += 1
        if fc < fx or rng.rand() < np.exp((fx - fc)/max(T, 1e-12)):
            x, fx = cand, fc
            if fc < best_f: best_f = fc
        T *= alpha
        if nfe % 50 == 0: curve.append((nfe, best_f))
    curve.append((nfe, best_f))
    return {"best": best_f, "nfe": nfe, "curve": curve}


# =============================================================================
# 4. Experiment driver
# =============================================================================


def classical_suite(DIM):
    FIXED_DIM = {"F14":2,"F15":4,"F16":2,"F17":2,"F18":2,
                 "F19":3,"F20":6,"F21":4,"F22":4,"F23":4}
    raw = [
        ("F1",  F1_sphere,      -100.0, 100.0),
        ("F2",  F2_schwefel222, -10.0,   10.0),
        ("F3",  F3_schwefel12,  -100.0, 100.0),
        ("F4",  F4_schwefel221, -100.0, 100.0),
        ("F5",  F5_rosenbrock,  -30.0,   30.0),
        ("F6",  F6_step,        -100.0, 100.0),
        ("F7",  F7_quartic,     -1.28,   1.28),
        ("F8",  F8_schwefel,    -500.0, 500.0),
        ("F9",  F9_rastrigin,   -5.12,   5.12),
        ("F10", F10_ackley,     -32.0,   32.0),
        ("F11", F11_griewank,   -600.0, 600.0),
        ("F12", F12_penalized1, -50.0,   50.0),
        ("F13", F13_penalized2, -50.0,   50.0),
        ("F14", F14_foxholes,   -65.536, 65.536),
        ("F15", F15_kowalik,    -5.0,    5.0),
        ("F16", F16_sixhump,    -5.0,    5.0),
        ("F17", F17_branin,     -5.0,   10.0),
        ("F18", F18_goldstein,  -2.0,    2.0),
        ("F19", F19_hartman3,    0.0,    1.0),
        ("F20", F20_hartman6,    0.0,    1.0),
        ("F21", F21_shekel1,     0.0,   10.0),
        ("F22", F22_shekel2,     0.0,   10.0),
        ("F23", F23_shekel3,     0.0,   10.0),
    ]
    classical = []
    for name, fun, L, U in raw:
        if name in FIXED_DIM:
            d = FIXED_DIM[name]
            classical.append((name, (lambda x, fun=fun, d=d: fun(x[:d])), L, U, d))
        else:
            classical.append((name, fun, L, U, DIM))
    return classical


def benchmark_algorithms(N_POP):
    algorithms = {
        "DCOA":          lambda f, L, U, d, M, seed=0: DCOA(f, L, U, d, M, N=N_POP, seed=seed),
        "DE/rand/1/bin": lambda f, L, U, d, M, seed=0: DE_rand_1_bin(f, L, U, d, M, N=N_POP, seed=seed),
        "jDE":           lambda f, L, U, d, M, seed=0: jDE(f, L, U, d, M, N=N_POP, seed=seed),
        "jSO":           lambda f, L, U, d, M, seed=0: jSO(f, L, U, d, M, N=N_POP, seed=seed),
        "SHADE":         lambda f, L, U, d, M, seed=0: SHADE(f, L, U, d, M, N=N_POP, seed=seed),
        "L-SHADE":       lambda f, L, U, d, M, seed=0: L_SHADE(f, L, U, d, M, N_init=N_POP, seed=seed),
        "CMA-ES":        lambda f, L, U, d, M, seed=0: CMA_ES(f, L, U, d, M, seed=seed),
        "(1+1)-ES":      lambda f, L, U, d, M, seed=0: ES_1p1_CMA_like(f, L, U, d, M, seed=seed),
        "MFO":           lambda f, L, U, d, M, seed=0: MFO(f, L, U, d, M, N=N_POP, seed=seed),
        "MVO":           lambda f, L, U, d, M, seed=0: MVO(f, L, U, d, M, N=N_POP, seed=seed),
        "CS":            lambda f, L, U, d, M, seed=0: CS(f, L, U, d, M, N=N_POP, seed=seed),
        "Firefly":       lambda f, L, U, d, M, seed=0: Firefly(f, L, U, d, M, N=N_POP, seed=seed),
        "BFO":           lambda f, L, U, d, M, seed=0: BFO(f, L, U, d, M, N=N_POP, seed=seed),
        "AVOA":          lambda f, L, U, d, M, seed=0: AVOA(f, L, U, d, M, N=N_POP, seed=seed),
        "GTO":           lambda f, L, U, d, M, seed=0: GTO(f, L, U, d, M, N=N_POP, seed=seed),
        "MGO":           lambda f, L, U, d, M, seed=0: MGO(f, L, U, d, M, N=N_POP, seed=seed),
        "PO":            lambda f, L, U, d, M, seed=0: PO(f, L, U, d, M, N=N_POP, seed=seed),
        "FFA":           lambda f, L, U, d, M, seed=0: FFA(f, L, U, d, M, N=N_POP, seed=seed),
        "CHOA":          lambda f, L, U, d, M, seed=0: CHOA(f, L, U, d, M, N=N_POP, seed=seed),
        "RandomSearch":  lambda f, L, U, d, M, seed=0: RandomSearch(f, L, U, d, M, N=N_POP, seed=seed),
        "SA":            lambda f, L, U, d, M, seed=0: SA(f, L, U, d, M, N=N_POP, seed=seed),
    }
    return algorithms

def run_suite(functions, algorithms, runs, budget):
    results = {}
    for name, objective, lower, upper, dim in functions:
        results[name] = {}
        for algorithm, solve in algorithms.items():
            records = []
            for seed in range(runs):
                calls = 0

                def counted_objective(x):
                    nonlocal calls
                    if calls >= budget:
                        raise RuntimeError(f"{name}/{algorithm} exceeded its budget.")
                    calls += 1
                    return objective(x)

                result = solve(counted_objective, lower, upper, dim, budget, seed=seed)
                if result["nfe"] != calls or calls != budget:
                    raise RuntimeError(
                        f"{name}/{algorithm}: counted {calls}, "
                        f"reported {result['nfe']}, expected {budget}."
                    )
                records.append({
                    "seed": seed, "nfe": calls, "best": result["best"],
                    "curve": result["curve"],
                })
            results[name][algorithm] = records
        print(f"Completed {name} ({dim}D)")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, default=30)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--max-fes", type=int, default=15_000)
    parser.add_argument("--population", type=int, default=30)
    parser.add_argument("--suite", choices=["classical", "proxy", "official"], default="classical")
    parser.add_argument("--functions", nargs="+")
    parser.add_argument("--algorithms", nargs="+")
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--sensitivity", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("benchmark_runs.json"))
    args = parser.parse_args()
    if args.dimension < 3 or args.runs < 1 or not 5 <= args.population <= args.max_fes:
        parser.error("Use dimension >= 3, runs >= 1, and 5 <= population <= max-fes.")

    classical = classical_suite(args.dimension)
    functions = classical
    if args.suite == "proxy":
        functions = build_cec2017_style(args.dimension)
    elif args.suite == "official":
        functions = build_official_suite(args.dimension)
    algorithms = benchmark_algorithms(args.population)
    if args.functions:
        unknown = set(args.functions) - {fn[0] for fn in functions}
        if unknown:
            parser.error(f"Unknown functions: {sorted(unknown)}")
        functions = [fn for fn in functions if fn[0] in args.functions]
    if args.algorithms:
        unknown = set(args.algorithms) - algorithms.keys()
        if unknown:
            parser.error(f"Unknown algorithms: {sorted(unknown)}")
        algorithms = {name: algorithms[name] for name in args.algorithms}

    data = {
        "suite": args.suite, "dimension": args.dimension, "max_fes": args.max_fes,
        "population": args.population,
        "functions": {name: {"lower": lo, "upper": hi, "dimension": dim}
                      for name, _, lo, hi, dim in functions},
        "runs": run_suite(functions, algorithms, args.runs, args.max_fes),
    }
    N_POP = args.population
    if args.ablation:
        abl_algs = {
            "DCOA_full":        lambda f, L, U, d, M, seed=0: DCOA(f, L, U, d, M, N=N_POP, seed=seed,
                                                                   use_scan=True,  use_escape=True,  use_school=True),
            "DCOA_no_scan":     lambda f, L, U, d, M, seed=0: DCOA(f, L, U, d, M, N=N_POP, seed=seed,
                                                                   use_scan=False, use_escape=True,  use_school=True),
            "DCOA_no_escape":   lambda f, L, U, d, M, seed=0: DCOA(f, L, U, d, M, N=N_POP, seed=seed,
                                                                   use_scan=True,  use_escape=False, use_school=True),
            "DCOA_no_school":   lambda f, L, U, d, M, seed=0: DCOA(f, L, U, d, M, N=N_POP, seed=seed,
                                                                   use_scan=True,  use_escape=True,  use_school=False),
            "DCOA_only_scan":   lambda f, L, U, d, M, seed=0: DCOA(f, L, U, d, M, N=N_POP, seed=seed,
                                                                   use_scan=True,  use_escape=False, use_school=False),
            "DCOA_only_escape": lambda f, L, U, d, M, seed=0: DCOA(f, L, U, d, M, N=N_POP, seed=seed,
                                                                   use_scan=False, use_escape=True,  use_school=False),
            "DCOA_only_school": lambda f, L, U, d, M, seed=0: DCOA(f, L, U, d, M, N=N_POP, seed=seed,
                                                                   use_scan=False, use_escape=False, use_school=True),
        }
        targets = [fn for fn in classical if 8 <= int(fn[0][1:]) <= 13]
        data["ablation"] = run_suite(targets, abl_algs, args.runs, args.max_fes)
    if args.sensitivity:
        sweep = [("p_scan",            [0.3, 0.4, 0.5, 0.6, 0.7]),
                 ("p_escape",          [0.1, 0.2, 0.3, 0.4]),
                 ("scan_radius_scale", [0.05, 0.10, 0.15, 0.20]),
                 ("jump_scale_scale",  [0.1, 0.2, 0.3, 0.4, 0.5]),
                 ("micro_step",        [0.001, 0.01, 0.05, 0.1]),
                 ("k",                 [3, 5, 7, 10])]
        targets = [fn for fn in classical if fn[0] in {"F3", "F9", "F14"}]
        if args.suite != "classical":
            targets.extend(fn for fn in functions if fn[0] in {"C17-F8", "CEC2017-F8"})
        variants = {
            f"{parameter}={value}": (
                lambda f, lo, hi, dim, budget, seed, parameter=parameter, value=value:
                DCOA(f, lo, hi, dim, budget, N=N_POP, seed=seed, **{parameter: value})
            )
            for parameter, values in sweep for value in values
        }
        data["sensitivity"] = run_suite(targets, variants, args.runs, args.max_fes)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(data, file, allow_nan=False)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
