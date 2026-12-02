# Steady-state temperature of a plate: the Poisson equation

Numerical Linear Algebra and PDEs, group project NLA-PDE-1 (IE University, Bachelor in Applied Mathematics, Group 5).

We solve the Poisson problem on the unit square

$$-\Delta u = 1 \ \text{ in } (0,1)^2, \qquad u = 0 \ \text{ on the boundary},$$

which models the steady temperature rise of a square plate that is heated uniformly and kept at a fixed temperature on its edges.

## What is in here

| File | Content |
|---|---|
| `experiments.py` | All the code. Prints every number used in the report and saves the figures. |
| `results.txt`, `results.json` | Output of `experiments.py` (numbers quoted in the report). |
| `figures/` | Figures produced by `experiments.py`. |
| `report/main.tex` | Final report (short version). Needs the course template class `bam-project.cls`. |
| `report/main_long_version.tex` | Longer draft (not the submitted version). |

## Methods compared

1. **Exact reference: double sine series.** With $\varphi_{pq}=\sin(p\pi x)\sin(q\pi y)$ we have $-\Delta\varphi_{pq}=\pi^2(p^2+q^2)\varphi_{pq}$, so

$$u(x,y)=\sum_{p,q\ \text{odd}}\frac{16}{\pi^4\,pq\,(p^2+q^2)}\,\sin(p\pi x)\sin(q\pi y).$$

   Truncated at $p,q\le 4001$, checked against a second independent formula (agreement about $10^{-10}$).
2. **Finite differences.** The five-point stencil on an $m\times m$ grid of interior points gives a sparse symmetric positive definite system $A_hU=S$ with $N=m^2$ unknowns.
3. **Linear solvers** for that system: sparse LU, banded Cholesky, Jacobi, Gauss-Seidel, conjugate gradients (CG) and CG with incomplete Cholesky IC(0).

## Key results ($m=159$)

- Centre value $u(\tfrac12,\tfrac12)=0.0736713533$.
- Discretisation error $2.3\times10^{-6}$ (max), second order in $h$.
- Iterations to residual $10^{-8}$: Jacobi 94,497; Gauss-Seidel 47,250; CG 296; IC(0)-CG 123.
- Condition number $\kappa_2=\cot^2(\pi h/2)\approx 4/(\pi^2h^2)\approx 10^4$.

Timings were measured on a 2-core Linux sandbox and will differ on other machines.

## Run it

```bash
pip install -r requirements.txt
python3 experiments.py      # about 3 minutes; writes results.txt, results.json, figures/*.png
```

Tested with Python 3.13, NumPy 2.5, SciPy 1.18, Matplotlib 3.11.
