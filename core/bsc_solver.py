"""
BSc Curriculum Solver — MathVision AI
========================================
Live solvers for the additional BSc-curriculum topics covered in the
33,000+ example bsc_math_dataset.jsonl (AM-GM, Cauchy-Schwarz, sequence
limits, Vieta's formulas, De Moivre's roots, ring theory, metric spaces,
PDE classification, group theory, distributions, etc.) — extracting real
numbers from the user's actual question text, then computing the exact
answer the same way the dataset's generator did (never guessed).

This is deliberately a SEPARATE module from advanced_solver.py (which
already covers matrices/numerical methods/number theory/complex analysis/
ODEs) so the two can be maintained independently; math_solver.py checks
both.
"""

from __future__ import annotations

import re
import math
from dataclasses import dataclass

import sympy
from sympy import symbols, Rational, gcdex, expand, Poly, simplify

x, a_sym = symbols("x a")


@dataclass
class MathResult:
    problem_type: str
    steps: list[str]
    final_answer: str
    error: str | None = None


def nums(text: str):
    cleaned = text.replace(",", "")
    return [float(n) if "." in n else int(n) for n in re.findall(r"-?\d+\.?\d*", cleaned)]


def find_list(text: str):
    """Find a bracketed list like [3, 72, 45] in the question."""
    m = re.search(r"\[([^\[\]]+)\]", text)
    if not m:
        return None
    return [float(v) if "." in v else int(v) for v in re.split(r"[,\s]+", m.group(1).strip()) if v]


def find_pairs(text: str):
    """Find coordinate pairs like (-14, 4) in the question."""
    return [(float(a) if "." in a else int(a), float(b) if "." in b else int(b))
            for a, b in re.findall(r"\(\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\)", text)]


# ---------------------------------------------------------------------
# Algebra: AM-GM, Cauchy-Schwarz, Vieta's formulas, De Moivre's roots
# ---------------------------------------------------------------------
def solve_am_gm(q: str) -> MathResult:
    values = find_list(q)
    if not values:
        return MathResult("am_gm", [], "", error="Give the numbers as a list, e.g. [3, 72, 45].")
    am = sum(values) / len(values)
    gm = math.prod(values) ** (1 / len(values))
    steps = [f"AM = ({'+'.join(map(str, values))})/{len(values)} = {round(am,4)}",
             f"GM = ({'×'.join(map(str, values))})^(1/{len(values)}) = {round(gm,4)}"]
    return MathResult("am_gm", steps, f"AM = {round(am,4)} ≥ GM = {round(gm,4)}, confirming AM-GM.")


def solve_cauchy_schwarz(q: str) -> MathResult:
    lists = re.findall(r"\[([^\[\]]+)\]", q)
    if len(lists) < 2:
        return MathResult("cauchy_schwarz", [], "", error="Give two vectors as lists, e.g. u=[1,2,3], v=[4,5,6].")
    u = [float(v) if "." in v else int(v) for v in re.split(r"[,\s]+", lists[0].strip()) if v]
    v = [float(val) if "." in val else int(val) for val in re.split(r"[,\s]+", lists[1].strip()) if val]
    dot = sum(p*r for p, r in zip(u, v))
    norm_u = math.sqrt(sum(p*p for p in u))
    norm_v = math.sqrt(sum(r*r for r in v))
    steps = [f"u·v = {dot}", f"||u|| = {round(norm_u,4)}, ||v|| = {round(norm_v,4)}"]
    return MathResult("cauchy_schwarz", steps,
                       f"|{dot}| = {abs(dot)} ≤ {round(norm_u*norm_v,4)} = ||u||×||v||, confirming Cauchy-Schwarz.")


def solve_vieta(q: str) -> MathResult:
    n = nums(q)
    if len(n) < 3:
        return MathResult("vieta", [], "", error="Give the cubic's coefficients, e.g. 'a^3+2a^2-5a+3=0'.")
    b_c, c_c, d_c = n[0], n[1], n[2]
    steps = [f"Sum of roots = -({b_c}) = {-b_c}", f"Sum of pairwise products = {c_c}",
             f"Product of roots = -({d_c}) = {-d_c}"]
    return MathResult("vieta", steps, f"Sum = {-b_c}, sum of pairwise products = {c_c}, product = {-d_c}")


def solve_de_moivre(q: str) -> MathResult:
    n = nums(q)
    modulus_m = re.search(r"z\s*=\s*(\d+\.?\d*)", q)
    n_root_m = re.search(r"(\d+)\s*(?:th|rd|nd|st)\s*roots?", q, re.IGNORECASE)
    angle_m = re.search(r"(-?\d+\.?\d*)\s*°", q)
    if not (modulus_m and n_root_m and angle_m):
        return MathResult("de_moivre", [], "",
                           error="Try: 'Find all 5th roots of z = 32(cos 60° + i sin 60°)'.")
    modulus = float(modulus_m.group(1))
    n_root = int(n_root_m.group(1))
    angle_deg = float(angle_m.group(1))
    r = modulus ** (1 / n_root)
    roots = []
    for k in range(n_root):
        theta = math.radians(angle_deg) / n_root + 2 * math.pi * k / n_root
        re_p, im_p = round(r * math.cos(theta), 4), round(r * math.sin(theta), 4)
        roots.append(f"{re_p}{'+' if im_p >= 0 else ''}{im_p}i")
    steps = [f"r^(1/{n_root}) = {modulus}^(1/{n_root}) = {round(r,4)}",
             f"Angles: ({angle_deg}°+360°k)/{n_root} for k=0..{n_root-1}"]
    return MathResult("de_moivre", steps, f"The {n_root} roots are: {', '.join(roots)}")


# ---------------------------------------------------------------------
# Real Analysis: sequence limits
# ---------------------------------------------------------------------
def solve_sequence_limit(q: str) -> MathResult:
    n = nums(q)
    if len(n) < 4:
        return MathResult("sequence_limit", [], "",
                           error="Try: 'Find lim(n->oo) (3n^2+2n)/(5n^2-1)'.")
    a_c, b_c, c_c, d_c = n[0], n[1], n[2], n[3]
    if c_c == 0:
        return MathResult("sequence_limit", [], "", error="Leading denominator coefficient can't be 0.")
    limit_val = Rational(int(a_c), int(c_c)) if float(a_c).is_integer() and float(c_c).is_integer() else a_c/c_c
    steps = [f"Divide numerator and denominator by the highest power of n",
             "All 1/n terms → 0 as n→∞"]
    return MathResult("sequence_limit", steps, f"limit = {a_c}/{c_c} = {limit_val}")


# ---------------------------------------------------------------------
# Number Theory: linear Diophantine equations
# ---------------------------------------------------------------------
def solve_diophantine(q: str) -> MathResult:
    n = nums(q)
    if len(n) < 3:
        return MathResult("diophantine", [], "", error="Try: 'Solve 17x + 13y = 5'.")
    a_c, b_c, c_val = int(n[0]), int(n[1]), int(n[2])
    g = math.gcd(a_c, b_c)
    if c_val % g != 0:
        return MathResult("diophantine", [f"gcd({a_c},{b_c})={g}"], "",
                           error=f"No integer solutions exist since gcd({a_c},{b_c})={g} does not divide {c_val}.")
    xg, yg, gg = gcdex(a_c, b_c)
    x0 = xg * (c_val // g)
    y0 = yg * (c_val // g)
    steps = [f"gcd({a_c},{b_c}) = {g}, which divides {c_val}", f"Particular solution: x0={x0}, y0={y0}"]
    return MathResult("diophantine", steps,
                       f"General solution: x = {x0} + {b_c//g}t, y = {y0} - {a_c//g}t, for integer t.")


# ---------------------------------------------------------------------
# Ring Theory: ideals, units/zero-divisors, quotient rings of Z_n
# ---------------------------------------------------------------------
def solve_ring_ideals(q: str) -> MathResult:
    n = nums(q)
    if not n:
        return MathResult("ring_ideals", [], "", error="Try: 'Find all ideals of Z_12'.")
    n_val = int(n[0])
    divisors = sorted(sympy.divisors(n_val))
    ideals = [f"⟨{d}⟩ (order {n_val//d})" for d in divisors]
    steps = [f"Divisors of {n_val}: {divisors}"]
    return MathResult("ring_ideals", steps, f"The ideals of Z_{n_val} are: {'; '.join(ideals)}")


def solve_ring_units(q: str) -> MathResult:
    n = nums(q)
    if not n:
        return MathResult("ring_units", [], "", error="Try: 'Find all units and zero divisors in Z_12'.")
    n_val = int(n[0])
    units = [k for k in range(1, n_val) if math.gcd(k, n_val) == 1]
    zero_divisors = [k for k in range(1, n_val) if math.gcd(k, n_val) != 1]
    steps = [f"Check gcd(k,{n_val}) for k=1,...,{n_val-1}"]
    return MathResult("ring_units", steps,
                       f"Units: {units} (total φ({n_val})={len(units)}). Zero divisors: {zero_divisors}")


# ---------------------------------------------------------------------
# Metric Spaces: triangle inequality for the max/Chebyshev metric
# ---------------------------------------------------------------------
def solve_metric_triangle(q: str) -> MathResult:
    pairs = find_pairs(q)
    if len(pairs) < 3:
        return MathResult("metric_triangle", [], "",
                           error="Give 3 points, e.g. '(-14,4), (-2,16), (-1,18)'.")
    p1, p2, p3 = pairs[0], pairs[1], pairs[2]
    d12 = max(abs(p1[0]-p2[0]), abs(p1[1]-p2[1]))
    d23 = max(abs(p2[0]-p3[0]), abs(p2[1]-p3[1]))
    d13 = max(abs(p1[0]-p3[0]), abs(p1[1]-p3[1]))
    holds = d13 <= d12 + d23
    steps = [f"d({p1},{p2}) = {d12}", f"d({p2},{p3}) = {d23}", f"d({p1},{p3}) = {d13}"]
    return MathResult("metric_triangle", steps,
                       f"{d13} {'≤' if holds else '>'} {d12}+{d23} = {d12+d23}: "
                       f"{'holds' if holds else 'FAILS'}, {'confirming' if holds else 'violating'} "
                       f"the triangle inequality.")


# ---------------------------------------------------------------------
# PDEs: classification
# ---------------------------------------------------------------------
def solve_pde_classify(q: str) -> MathResult:
    n = nums(q)
    if len(n) < 3:
        return MathResult("pde_classify", [], "",
                           error="Try: 'Classify 3u_xx + 5u_xy + 2u_yy = 0'.")
    A_c, B_c, C_c = n[0], n[1], n[2]
    disc = B_c**2 - 4*A_c*C_c
    ptype = "hyperbolic" if disc > 0 else "parabolic" if disc == 0 else "elliptic"
    steps = [f"B²-4AC = ({B_c})² - 4({A_c})({C_c}) = {disc}"]
    return MathResult("pde_classify", steps, f"The PDE is {ptype} (discriminant = {disc}).")


# ---------------------------------------------------------------------
# Group Theory: order of an element in Z_n
# ---------------------------------------------------------------------
def solve_group_order(q: str) -> MathResult:
    n = nums(q)
    if len(n) < 2:
        return MathResult("group_order", [], "", error="Try: 'Find the order of 4 in Z_12'.")
    a_val, n_mod = int(n[0]), int(n[1])
    g = math.gcd(a_val, n_mod)
    order = n_mod // g
    steps = [f"gcd({a_val},{n_mod}) = {g}", f"order = {n_mod}/{g} = {order}"]
    return MathResult("group_order", steps, f"The order of {a_val} in Z_{n_mod} is {order}")


# ---------------------------------------------------------------------
# Probability: Chebyshev, Binomial, Poisson
# ---------------------------------------------------------------------
def solve_chebyshev(q: str) -> MathResult:
    mean_m = re.search(r"mean\s*[=:]?\s*(-?\d+\.?\d*)", q, re.IGNORECASE)
    var_m = re.search(r"variance\s*[=:]?\s*(-?\d+\.?\d*)", q, re.IGNORECASE)
    k_m = re.search(r">=\s*(\d+\.?\d*)\)|≥\s*(\d+\.?\d*)", q)
    if not (mean_m and var_m and k_m):
        return MathResult("chebyshev", [], "",
                           error="Try: 'mean=50, variance=16, bound P(|X-50|>=4) using Chebyshev'.")
    mean = float(mean_m.group(1))
    var = float(var_m.group(1))
    k_dist = float(k_m.group(1) or k_m.group(2))
    bound = round(var / (k_dist ** 2), 6)
    steps = [f"P(|X-{mean:g}| ≥ {k_dist:g}) ≤ {var:g}/{k_dist:g}²"]
    return MathResult("chebyshev", steps, f"P(|X-{mean:g}| ≥ {k_dist:g}) ≤ {bound}")


def solve_binomial(q: str) -> MathResult:
    n = nums(q)
    if len(n) < 3:
        return MathResult("binomial", [], "", error="Try: 'Binomial n=10 p=0.3, find P(X=4)'.")
    n_trials, p, k_val = int(n[0]), n[1], int(n[2])
    if p > 1:
        p = p / 100  # handle percentage input
    prob = math.comb(n_trials, k_val) * (p ** k_val) * ((1 - p) ** (n_trials - k_val))
    mean, var = n_trials * p, n_trials * p * (1 - p)
    steps = [f"P(X={k_val}) = C({n_trials},{k_val})×{p}^{k_val}×{round(1-p,4)}^{n_trials-k_val}",
             f"Mean = {n_trials}×{p} = {round(mean,4)}", f"Variance = {round(var,4)}"]
    return MathResult("binomial", steps,
                       f"P(X={k_val}) = {round(prob,6)}, mean = {round(mean,4)}, variance = {round(var,4)}")


def solve_poisson(q: str) -> MathResult:
    n = nums(q)
    if len(n) < 2:
        return MathResult("poisson", [], "", error="Try: 'Poisson lambda=3, find P(X=2)'.")
    lam, k_val = n[0], int(n[1])
    prob = (lam ** k_val) * math.exp(-lam) / math.factorial(k_val)
    steps = [f"P(X={k_val}) = {lam}^{k_val} × e^(-{lam}) / {k_val}!"]
    return MathResult("poisson", steps, f"P(X={k_val}) ≈ {round(prob,7)}")


DISPATCH = {
    "am_gm": solve_am_gm,
    "cauchy_schwarz": solve_cauchy_schwarz,
    "vieta": solve_vieta,
    "de_moivre": solve_de_moivre,
    "sequence_limit": solve_sequence_limit,
    "diophantine": solve_diophantine,
    "ring_ideals": solve_ring_ideals,
    "ring_units": solve_ring_units,
    "metric_triangle": solve_metric_triangle,
    "pde_classify": solve_pde_classify,
    "group_order": solve_group_order,
    "chebyshev": solve_chebyshev,
    "binomial": solve_binomial,
    "poisson": solve_poisson,
}


def detect_bsc_type(q: str) -> str | None:
    ql = q.lower()
    if "am-gm" in ql or "am gm" in ql:
        return "am_gm"
    if "cauchy-schwarz" in ql or "cauchy schwarz" in ql:
        return "cauchy_schwarz"
    if "vieta" in ql:
        return "vieta"
    if "de moivre" in ql or "de moivre's" in ql or ("roots of z" in ql and "cos" in ql):
        return "de_moivre"
    if "lim(n" in ql or ("limit" in ql and "n→∞" in q) or ("limit" in ql and "n->" in ql):
        return "sequence_limit"
    if "diophantine" in ql:
        return "diophantine"
    if "ideals of z" in ql or ("ideal" in ql and "z_" in ql):
        return "ring_ideals"
    if "units and zero divisors" in ql or "zero divisors" in ql:
        return "ring_units"
    if "triangle inequality" in ql and ("max(" in ql or "metric" in ql):
        return "metric_triangle"
    if "classify" in ql and ("u_xx" in ql or "pde" in ql):
        return "pde_classify"
    if "order of" in ql and ("z_" in ql or "group" in ql):
        return "group_order"
    if "chebyshev" in ql:
        return "chebyshev"
    if "binomial" in ql:
        return "binomial"
    if "poisson" in ql:
        return "poisson"
    return None


def solve_bsc_problem(q: str) -> MathResult | None:
    problem_type = detect_bsc_type(q)
    if problem_type is None:
        return None
    return DISPATCH[problem_type](q)
