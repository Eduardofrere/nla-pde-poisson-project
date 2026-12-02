"""
Experiments for the final report: Poisson equation  -Laplace(u) = 1  on (0,1)^2, u = 0 on the boundary.
Run:  python3 experiments.py
It prints all numbers used in the report and saves the figures (png) in the folder figures/.
Only needs numpy, scipy, matplotlib.
"""
import os, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as sla
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
PI = np.pi
TOL = 1e-8
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK = "#333333"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.grid": True, "grid.color": "#dddddd",
                     "grid.linewidth": 0.6, "figure.dpi": 100})


# ---------------------------------------------------------------- matrix and grid
def build_A(m):
    """5-point matrix of -Laplace on an m x m interior grid, h = 1/(m+1)."""
    h = 1.0 / (m + 1)
    T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m, m))
    I = sp.identity(m)
    return (sp.kron(I, T) + sp.kron(T, I)).tocsc() / h**2


def grid(m):
    h = 1.0 / (m + 1)
    return h, h * np.arange(1, m + 1)


# ---------------------------------------------------------------- series reference
def series_grid(m, P):
    """u(x_i,y_j) from the double sine series, odd p,q <= P.  Returns m x m array (row=y, col=x)."""
    h, x = grid(m)
    p = np.arange(1, P + 1, 2)
    Sx = np.sin(np.outer(x, p) * PI)                    # m x (#terms)
    C = 16.0 / (PI**4) / (np.outer(p, p) * (p[:, None]**2 + p[None, :]**2))
    return Sx @ C @ Sx.T


def series_1d(m, P):
    """Same solution, summed exactly in y (independent check):
       u = sum_{p odd} 4/(p^3 pi^3) sin(p pi x) [1 - cosh(p pi (y-1/2))/cosh(p pi/2)]."""
    h, x = grid(m)
    p = np.arange(1, P + 1, 2)
    Y = x[:, None, None]; X = x[None, :, None]
    # use exponent form to avoid overflow
    a = p[None, None, :] * PI
    ratio = (np.exp(a * (Y - 1.0)) + np.exp(-a * Y)) / (1.0 + np.exp(-a))   # cosh(a(y-1/2))/cosh(a/2)
    return np.sum(4.0 / (p**3 * PI**3) * np.sin(a * X) * (1.0 - ratio), axis=2)


# ---------------------------------------------------------------- solvers (all written by us, except LU / Cholesky)
def rel_res(A, U, S):
    return np.linalg.norm(S - A @ U) / np.linalg.norm(S)


def solve_lu(A, S):
    return spla.spsolve(A, S)


def solve_chol_band(A, S, m):
    """Cholesky for the banded matrix (bandwidth m) with LAPACK band storage."""
    N = A.shape[0]
    ab = np.zeros((m + 1, N))
    for k in range(m + 1):
        ab[m - k, k:] = A.diagonal(k)
    c = sla.cholesky_banded(ab, lower=False)
    return sla.cho_solve_banded((c, False), S)


def stationary(A, S, M_solve, maxit=400000, store=False):
    """x_{k+1} = x_k + M^{-1}(S - A x_k).  M = D (Jacobi) or D+L (Gauss-Seidel)."""
    x = np.zeros_like(S); nS = np.linalg.norm(S); hist = []
    for k in range(maxit):
        r = S - A @ x
        rho = np.linalg.norm(r) / nS
        if store: hist.append(rho)
        if rho < TOL: return x, k, hist
        x += M_solve(r)
    return x, maxit, hist


def jacobi(A, S, store=False):
    d = A.diagonal()
    return stationary(A, S, lambda r: r / d, store=store)


def gauss_seidel(A, S, store=False):
    DL = sp.tril(A, 0).tocsc()
    lu = spla.splu(DL, permc_spec="NATURAL", diag_pivot_thresh=0.0)   # triangular: no fill-in
    return stationary(A, S, lu.solve, store=store)


def cg(A, S, Msolve=None, maxit=20000, store=False):
    """(Preconditioned) conjugate gradient, x0 = 0."""
    x = np.zeros_like(S); r = S.copy(); nS = np.linalg.norm(S); hist = []
    z = r if Msolve is None else Msolve(r)
    pdir = z.copy(); rz = r @ z
    for k in range(maxit):
        rho = np.linalg.norm(r) / nS
        if store: hist.append(rho)
        if rho < TOL: return x, k, hist
        Ap = A @ pdir
        alpha = rz / (pdir @ Ap)
        x += alpha * pdir
        r -= alpha * Ap
        z = r if Msolve is None else Msolve(r)
        rz_new = r @ z
        pdir = z + (rz_new / rz) * pdir
        rz = rz_new
    return x, maxit, hist


def ic0(A):
    """Incomplete Cholesky IC(0): L has the same sparsity pattern as the lower part of A."""
    Al = sp.tril(A, 0).tocsr()
    N = A.shape[0]
    indptr, indices = Al.indptr, Al.indices
    data = Al.data.copy()
    rows = [dict(zip(indices[indptr[i]:indptr[i+1]], range(indptr[i], indptr[i+1]))) for i in range(N)]
    for i in range(N):
        ri = rows[i]
        cols = sorted(ri.keys())
        for j in cols:
            if j < i:
                # l_ij = (a_ij - sum_{k<j} l_ik l_jk) / l_jj  (only k in the pattern of both rows)
                s = data[ri[j]]
                rj = rows[j]
                for k in cols:
                    if k >= j: break
                    if k in rj:
                        s -= data[ri[k]] * data[rj[k]]
                data[ri[j]] = s / data[rj[j]]
            else:   # j == i
                s = data[ri[i]]
                for k in cols:
                    if k >= i: break
                    s -= data[ri[k]] ** 2
                data[ri[i]] = np.sqrt(s)
    return sp.csr_matrix((data, indices, indptr), shape=(N, N))


def make_ic_solver(A):
    L = ic0(A)
    lu1 = spla.splu(L.tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0.0)
    lu2 = spla.splu(L.T.tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0.0)
    return lambda r: lu2.solve(lu1.solve(r)), L


def timed(f, *a, **k):
    t = time.perf_counter(); out = f(*a, **k); return out, time.perf_counter() - t


out = open("results.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.write(s + "\n"); out.flush()


# ================================================================== 1. series truncation
P("=== 1. SERIES: centre value u(0.5,0.5) and truncation")
p = np.arange(1, 4001, 2)
a = p * PI
centre_ref = np.sum(4.0 / (p**3 * PI**3) * np.sin(a * 0.5) * (1 - 2 * np.exp(-a * 0.5) / (1 + np.exp(-a))))
P("centre value (1D-form, 2000 terms): %.12f" % centre_ref)
# series_grid uses grid points; for the centre use m=1 -> x = 0.5
for Pmax in [1, 3, 5, 11, 21, 51, 101, 201, 401, 1001, 2001]:
    v = series_grid(1, Pmax)[0, 0]
    nterms = ((Pmax + 1) // 2) ** 2
    P("P=%5d terms=%8d  u_P=%.10f  error=%.2e" % (Pmax, nterms, v, abs(v - centre_ref)))

P("\nTruncation on a grid (max over grid points), m=79:")
m = 79
ref = series_1d(m, 4001)
for Pmax in [101, 201, 401, 801, 1601, 2001, 4001]:
    d = np.max(np.abs(series_grid(m, Pmax) - ref))
    P("P=%5d  max |double series - 1D-form| = %.2e" % (Pmax, d))

# ================================================================== 2. verification problem
P("\n=== 2. VERIFICATION  u*=sin(pi x) sin(pi y),  f*=2 pi^2 sin sin")
ms = [9, 19, 39, 79, 159]
ver = []
for m in ms:
    h, x = grid(m)
    X, Y = np.meshgrid(x, x)
    ustar = np.sin(PI * X) * np.sin(PI * Y)
    f = 2 * PI**2 * ustar
    U = solve_lu(build_A(m), f.ravel()).reshape(m, m)
    emax = np.max(np.abs(U - ustar)); el2 = h * np.linalg.norm(U - ustar)
    ver.append((m, h, emax, el2))
for i, (m, h, emax, el2) in enumerate(ver):
    if i == 0:
        P("m=%4d h=1/%d  max=%.3e  L2=%.3e" % (m, m + 1, emax, el2))
    else:
        P("m=%4d h=1/%d  max=%.3e (order %.2f)  L2=%.3e (order %.2f)" % (
            m, m + 1, emax, np.log2(ver[i-1][2] / emax), el2, np.log2(ver[i-1][3] / el2)))

# ================================================================== 3. discretisation error of the real problem
P("\n=== 3. POISSON f=1: error against the series reference (P=4001)")
PS = 4001
res = []
for m in ms:
    h, x = grid(m)
    A = build_A(m); S = np.ones(m * m)
    U = solve_lu(A, S).reshape(m, m)
    ur = series_grid(m, PS)
    ur1 = series_1d(m, 4001)
    chk = np.max(np.abs(ur - ur1))
    e = U - ur
    emax = np.max(np.abs(e)); el2 = h * np.linalg.norm(e)
    c = (m - 1) // 2
    e2rel = np.linalg.norm(e) / np.linalg.norm(ur)
    res.append(dict(m=m, h=h, N=m * m, emax=emax, el2=el2, e2rel=e2rel, Uc=U[c, c], uc=ur[c, c], chk=chk))
for i, r in enumerate(res):
    ordm = "" if i == 0 else " order max %.2f L2 %.2f" % (np.log2(res[i-1]["emax"] / r["emax"]), np.log2(res[i-1]["el2"] / r["el2"]))
    P("m=%4d N=%6d h=1/%d  U_c=%.8f  u_c=%.8f  |diff|=%.3e  max=%.3e  L2=%.3e  e_max/h^2=%.4f  series-vs-1D=%.1e%s" % (
        r["m"], r["N"], r["m"] + 1, r["Uc"], r["uc"], abs(r["Uc"] - r["uc"]), r["emax"], r["el2"], r["emax"] / r["h"]**2, r["chk"], ordm))

P("\nTruncation check on every grid: max |series(P=2001) - series(P=4001)|")
trunc_check = {}
for m_ in [9, 19, 39, 79, 99, 159]:
    d_ = float(np.max(np.abs(series_grid(m_, 2001) - series_grid(m_, 4001))))
    trunc_check[m_] = d_
    P("m=%d  %.2e" % (m_, d_))
P("relative discrete 2-norm discretisation error ||U-u||/||u||: " + ", ".join("m=%d: %.3e" % (r["m"], r["e2rel"]) for r in res))
P("\n--- small examples")
for m_ in [2, 3]:
    h_, x_ = grid(m_)
    U_ = solve_lu(build_A(m_), np.ones(m_ * m_)).reshape(m_, m_)
    u_ = series_grid(m_, PS)
    P("m=%d h=1/%d:" % (m_, m_ + 1))
    P(" FD:", np.array2string(U_, precision=8)); P(" series:", np.array2string(u_, precision=8))
    P(" max |U-u| = %.3e" % np.max(np.abs(U_ - u_)))

# ================================================================== 4. conditioning and sensitivity
P("\n=== 4. CONDITIONING")
rng = np.random.default_rng(1)
for m in [9, 19, 39]:
    h = 1.0 / (m + 1)
    A = build_A(m).toarray()
    ev = np.linalg.eigvalsh(A)
    kap = ev[-1] / ev[0]
    kform = 1 / np.tan(PI * h / 2)**2
    P("m=%3d  lambda_min=%.4f (pi^2*2=%.4f)  lambda_max=%.2f  kappa=%.3f  cot^2(pi h/2)=%.3f  4/(pi^2 h^2)=%.3f" % (
        m, ev[0], 2 * PI**2, ev[-1], kap, kform, 4 / (PI**2 * h**2)))
P("kappa formula for the other grids: " + ", ".join("m=%d: %.1f" % (m, 1 / np.tan(PI / (m + 1) / 2)**2) for m in [79, 159]))
P("sensitivity test (m=39): perturb S by relative size delta in random direction")
m = 39; A = build_A(m); S = np.ones(m * m); U0 = solve_lu(A, S)
kap = 1 / np.tan(PI / (m + 1) / 2)**2
for delta in [1e-2, 1e-4, 1e-6]:
    ratios = []
    for _ in range(20):
        d = rng.standard_normal(m * m); d *= delta * np.linalg.norm(S) / np.linalg.norm(d)
        U1 = solve_lu(A, S + d)
        ratios.append(np.linalg.norm(U1 - U0) / np.linalg.norm(U0))
    P("delta=%.0e  worst relative change of U (20 random tries)=%.2e   bound kappa*delta=%.2e   ratio change/delta=%.2f" % (
        delta, max(ratios), kap * delta, max(ratios) / delta))
# worst case: S = eigenvector of the LARGEST eigenvalue, perturbation = eigenvector of the SMALLEST one
m = 19; A = build_A(m); ev, V = np.linalg.eigh(A.toarray())
S_w = V[:, -1]; d_w = 1e-6 * V[:, 0]
U0 = np.linalg.solve(A.toarray(), S_w); U1 = np.linalg.solve(A.toarray(), S_w + d_w)
P("worst case m=19: delta=1e-6, relative change of U = %.3e, kappa*delta = %.3e" % (
    np.linalg.norm(U1 - U0) / np.linalg.norm(U0), ev[-1] / ev[0] * 1e-6))
# relation between the residual and the error of the iterative solvers (checked in section 5)

# ================================================================== 5. solvers
P("\n=== 5. SOLVER COMPARISON (tol %.0e on relative residual, start x0=0)" % TOL)
P("Timing rule: median of several repetitions. Included: factorisation / IC(0) set-up, building the band storage or")
P("triangular factors, and the solve. NOT included: assembling A_h and S, and computing the residual afterwards.")
solver_ms = [19, 39, 79, 99, 159]
table = {}

def med(f, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); out_ = f(); ts.append(time.perf_counter() - t0)
    return out_, float(np.median(ts))

def dense_chol(A, S):
    c = sla.cho_factor(A.toarray()); return sla.cho_solve(c, S)

for m in solver_ms:
    A = build_A(m); S = np.ones(m * m); N = m * m
    fast = 7 if m < 159 else 5
    slow = 3 if m < 159 else 1
    P("--- m=%d  N=%d  (repetitions: fast methods %d, Jacobi/GS %d)" % (m, N, fast, slow))
    Uref, t_lu = med(lambda: solve_lu(A, S), fast)
    nref = np.linalg.norm(Uref)
    rows = {}
    rows["Sparse LU"] = (None, rel_res(A, Uref, S), 0.0, t_lu)
    if m <= 79:
        Ud, t = med(lambda: dense_chol(A, S), 3)
        rows["Dense Cholesky"] = (None, rel_res(A, Ud, S), np.linalg.norm(Ud - Uref) / nref, t)
    Uc, t = med(lambda: solve_chol_band(A, S, m), fast)
    rows["Banded Cholesky"] = (None, rel_res(A, Uc, S), np.linalg.norm(Uc - Uref) / nref, t)
    for name, f, reps in [("Jacobi", jacobi, slow), ("Gauss-Seidel", gauss_seidel, slow), ("CG", cg, fast)]:
        r, t = med(lambda: f(A, S), reps)
        U, it, _ = r
        rows[name] = (it, rel_res(A, U, S), np.linalg.norm(U - Uref) / nref, t)
    Msolve_L, t_setup = med(lambda: make_ic_solver(A), fast)
    Msolve, L = Msolve_L
    r, t_it = med(lambda: cg(A, S, Msolve), fast)
    U, it, _ = r
    rows["IC(0)-CG"] = (it, rel_res(A, U, S), np.linalg.norm(U - Uref) / nref, t_setup + t_it, t_setup, t_it)
    table[m] = rows
    for k, v in rows.items():
        P("%-16s it=%-7s rho=%.2e  rel.err vs LU=%.2e  time=%.4f s" % (k, v[0], v[1], v[2], v[3]) + ("   (set-up %.4f + iterations %.4f)" % (v[4], v[5]) if len(v) > 4 else ""))
    kap = 1 / np.tan(PI / (m + 1) / 2)**2
    P("kappa=%.1f ; bound rel.error <= kappa*rho for CG: %.2e (actual %.2e); for Jacobi: %.2e (actual %.2e)" % (
        kap, kap * rows["CG"][1], rows["CG"][2], kap * rows["Jacobi"][1], rows["Jacobi"][2]))
    P("storage: nnz(A)=%d, nnz(IC0 L)=%d (same pattern as lower part of A), banded Cholesky (m+1)N=%d numbers, dense N^2=%d" % (
        A.nnz, L.nnz, (m + 1) * N, N * N))

P("\nTheory for iterations: Jacobi ~ ln(1/tol)/ -ln(cos(pi h)),  GS ~ half of that, CG ~ (sqrt(kappa)/2) ln(2/tol)")
theory = {}
for m in solver_ms:
    h = 1 / (m + 1); kap = 1 / np.tan(PI * h / 2)**2
    th = (np.log(1 / TOL) / -np.log(np.cos(PI * h)), np.log(1 / TOL) / -np.log(np.cos(PI * h)**2), 0.5 * np.sqrt(kap) * np.log(2 / TOL))
    theory[m] = th
    P("m=%d  Jacobi %.0f  GS %.0f  CG estimate %.0f" % (m, *th))

# ================================================================== 6. figures
# ---- fig 1: three maps, m = 39
m = 39; h, x = grid(m)
A = build_A(m); U = solve_lu(A, np.ones(m * m)).reshape(m, m); ur = series_grid(m, PS)
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
for a_, Z, t, cm in [(ax[0], U, "Finite differences", "viridis"), (ax[1], ur, "Series reference", "viridis"),
                     (ax[2], (U - ur) * 1e5, "FD $-$ series ($\\times10^{-5}$)", "magma")]:
    im = a_.imshow(Z, origin="lower", extent=[h, 1 - h, h, 1 - h], cmap=cm)
    a_.set_title(t, fontsize=9); a_.set_xlabel("$x$"); a_.grid(False)
    plt.colorbar(im, ax=a_, fraction=0.046, pad=0.04)
ax[0].set_ylabel("$y$")
plt.tight_layout(); plt.savefig("figures/fig_maps.png", dpi=300); plt.close()

# ---- fig 2: profile along x=0.5 and error convergence
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.45))
yy = np.linspace(0, 1, 401)
pp = np.arange(1, 2002, 2)
aa = pp * PI
prof = np.sum(4.0 / (pp**3 * PI**3)[None, :] * np.sin(aa * 0.5)[None, :] *
              (1 - (np.exp(aa[None, :] * (yy[:, None] - 1.0)) + np.exp(-aa[None, :] * yy[:, None])) / (1 + np.exp(-aa))[None, :]), axis=1)
ax[0].plot(yy, prof, color=INK, lw=1.4, label="series reference")
for mm, c, mk in [(5, ORANGE, "s"), (19, BLUE, "o")]:
    hh, xx = grid(mm)
    Um = solve_lu(build_A(mm), np.ones(mm * mm)).reshape(mm, mm)
    col = (mm - 1) // 2
    ax[0].plot(np.r_[0, xx, 1], np.r_[0, Um[:, col], 0], mk, color=c, ms=4, label="FD, $h=1/%d$" % (mm + 1), mfc="none" if mk == "s" else c)
ax[0].set_xlabel("$y$"); ax[0].set_ylabel("$u(0.5,\\,y)$"); ax[0].legend(frameon=False, fontsize=8)
ax[0].set_title("Profile through the centre", fontsize=9)
hs = np.array([r["h"] for r in res])
ax[1].loglog(hs, [r["emax"] for r in res], "o-", color=BLUE, label="max error ($f=1$)")
ax[1].loglog(hs, [r["el2"] for r in res], "s--", color=ORANGE, label="$L^2$ error ($f=1$)", mfc="none")
ax[1].loglog(hs, [v[2] for v in ver], "^-", color=AQUA, label="max error (verification)")
ax[1].loglog(hs, 0.06 * hs**2, ":", color=INK, label="slope 2")
ax[1].set_ylim(1e-6, 3e0); ax[1].set_xlabel("$h$"); ax[1].set_ylabel("error"); ax[1].legend(frameon=False, fontsize=7.5, loc="upper left")
ax[1].set_title("Convergence of the error", fontsize=9)
plt.tight_layout(); plt.savefig("figures/fig_error.png", dpi=300); plt.close()

# ---- fig 3: residual history (m=39) and iterations versus m
m = 39; A = build_A(m); S = np.ones(m * m)
hj = jacobi(A, S, store=True)[2]; hg = gauss_seidel(A, S, store=True)[2]; hc = cg(A, S, store=True)[2]
Ms, _ = make_ic_solver(A); hp = cg(A, S, Ms, store=True)[2]
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.5))
for hist, lab, c, ls in [(hj, "Jacobi", BLUE, "-"), (hg, "Gauss–Seidel", ORANGE, "--"), (hc, "CG", AQUA, "-"), (hp, "IC(0)-CG", VIOLET, "--")]:
    ax[0].semilogy(np.arange(len(hist)), hist, ls, color=c, label=lab, lw=1.4)
ax[0].set_xscale("log"); ax[0].set_xlabel("iteration"); ax[0].set_ylabel("relative residual")
ax[0].set_title("Residual history, $m=39$", fontsize=9); ax[0].legend(frameon=False, fontsize=8)
Nn = np.array([m_ * m_ for m_ in solver_ms]); hh_ = np.array([1 / (m_ + 1) for m_ in solver_ms])
for name, lab, c, mk, ls in [("Jacobi", "Jacobi", BLUE, "o", "-"), ("Gauss-Seidel", "Gauss–Seidel", ORANGE, "s", "--"),
                             ("CG", "CG", AQUA, "^", "-"), ("IC(0)-CG", "IC(0)-CG", VIOLET, "d", "--")]:
    ax[1].loglog(1 / hh_, [table[m_][name][0] for m_ in solver_ms], mk + ls, color=c, label=lab, ms=4)
ax[1].loglog(1 / hh_, 0.9 * (1 / hh_)**2 * 1.0, ":", color=INK, lw=1)
ax[1].loglog(1 / hh_, 1.0 * (1 / hh_)**1, ":", color=INK, lw=1)
ax[1].text(95, 3500, "slope 2", fontsize=7.5, color=INK)
ax[1].text(95, 38, "slope 1", fontsize=7.5, color=INK)
ax[1].set_xlabel("$1/h$"); ax[1].set_ylabel("iterations"); ax[1].set_title("Iterations to reach $10^{-8}$", fontsize=9)
ax[1].set_xticks([20, 40, 80, 160]); ax[1].set_xticklabels(["20", "40", "80", "160"]); ax[1].minorticks_off()
ax[1].set_ylim(8, 3e5); ax[1].set_xlim(17, 320)
for name, lab in [("Jacobi", "Jacobi"), ("Gauss-Seidel", "Gauss–Seidel"), ("CG", "CG"), ("IC(0)-CG", "IC(0)-CG")]:
    ax[1].text(172, table[solver_ms[-1]][name][0] * (1.25 if name != "IC(0)-CG" else 0.62), lab, fontsize=7.5, color=INK, va="center")
plt.tight_layout(); plt.savefig("figures/fig_solvers.png", dpi=300); plt.close()

# ---- fig 4: sparsity of A and of its Cholesky factor (m=7)
m = 7; A = build_A(m).toarray(); L = np.linalg.cholesky(A)
fig, ax = plt.subplots(1, 2, figsize=(5.4, 2.7))
ax[0].spy(A, markersize=3, color=BLUE); ax[0].set_title("$A_h$: %d non-zeros" % np.count_nonzero(A), fontsize=9)
ax[1].spy(L, precision=1e-12, markersize=3, color=ORANGE); ax[1].set_title("Cholesky factor $L$: %d non-zeros" % np.count_nonzero(np.abs(L) > 1e-12), fontsize=9)
for a_ in ax: a_.grid(False)
plt.tight_layout(); plt.savefig("figures/fig_spy.png", dpi=300); plt.close()
P("\nspy m=7 (N=49): nnz(A)=%d, nnz(L)=%d, lower triangle of A=%d" % (np.count_nonzero(A), np.count_nonzero(np.abs(L) > 1e-12), np.count_nonzero(np.tril(A))))

# ================================================================== 7. save everything for the LaTeX builder
import json
dump = dict(res=res, ver=[dict(m=v[0], h=v[1], emax=v[2], el2=v[3]) for v in ver],
            table={str(m_): {k: list(v) for k, v in table[m_].items()} for m_ in solver_ms},
            theory={str(k): list(v) for k, v in theory.items()}, centre_ref=float(centre_ref), trunc_check={str(k): v for k, v in trunc_check.items()})
json.dump(dump, open("results.json", "w"), indent=1)
P("done")
