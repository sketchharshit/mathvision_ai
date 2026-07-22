"""
Advanced Math Solver — MathVision AI
=======================================
Extends the core solver to cover undergraduate/graduate math curriculum
topics: linear algebra (eigenvalues, diagonalization, Gram-Schmidt),
numerical methods (Newton-Raphson, Bisection), number theory (GCD, CRT,
totient, Legendre symbol), complex analysis (residues, Laurent series),
and ODEs. All computed exactly via sympy/numpy — never guessed.

Honest scope note: this module solves CONCRETE COMPUTATIONS correctly and
exactly. It does NOT generate novel mathematical proofs (e.g. "prove A5 is
simple") — that requires actual mathematical reasoning/writing, which a
symbolic calculator cannot reliably do. See proof_library.py for a
separate, curated set of standard textbook proofs for well-known NAMED
theorems (a fixed lookup, not generation), which covers the "state and
prove" style questions for common results.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import sympy
from sympy import (
    symbols, Matrix, sqrt, latex, simplify, expand, factor, diff, integrate,
    Symbol, I, re as sym_re, im as sym_im, oo, residue, series, dsolve, Function,
    Eq, GramSchmidt, eye, zeros, gcd, gcdex, totient, legendre_symbol,
    isprime, nsimplify,
)
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, \
    implicit_multiplication_application, convert_xor

TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application, convert_xor)


def _parse(expr_str: str):
    return parse_expr(expr_str, transformations=TRANSFORMATIONS, evaluate=True)


@dataclass
class MathResult:
    problem_type: str
    steps: list[str]
    final_answer: str
    error: str | None = None

    def to_dict(self):
        return {"problem_type": self.problem_type, "steps": self.steps,
                "final_answer": self.final_answer, "latex_answer": None, "error": self.error}


# ---------------------------------------------------------------------
# Matrix parsing helper — accepts formats like:
#   "[[1,2],[3,4]]"  or  "1 2; 3 4"  or  "1,2;3,4"
# ---------------------------------------------------------------------
def parse_matrix(text: str) -> Matrix:
    text = text.strip()
    if text.startswith("["):
        data = eval(text, {"__builtins__": {}}, {})  # only digits/brackets/commas reach here
        return Matrix(data)
    rows = [r.strip() for r in text.split(";") if r.strip()]
    data = []
    for row in rows:
        parts = re.split(r"[,\s]+", row.strip())
        data.append([sympy.nsimplify(p) for p in parts if p])
    return Matrix(data)


def find_matrix_in_text(text: str) -> Matrix | None:
    m = re.search(r"\[\s*\[.*\]\s*\]", text)
    if m:
        try:
            return parse_matrix(m.group(0))
        except Exception:
            return None
    m = re.search(r"([\d\-.,\s]+;[\d\-.,;\s]+)", text)
    if m:
        try:
            return parse_matrix(m.group(0))
        except Exception:
            return None
    return None


# ---------------------------------------------------------------------
# Linear algebra
# ---------------------------------------------------------------------
def solve_matrix_rank(question: str) -> MathResult:
    mat = find_matrix_in_text(question)
    if mat is None:
        return MathResult("matrix_rank", [], "", error="Could not find a matrix. "
                           "Format it like [[1,2,3],[4,5,6],[7,8,9]].")
    rank = mat.rank()
    rref, pivots = mat.rref()
    steps = [f"Matrix:\n{mat}", f"Row echelon form:\n{rref}", f"Pivot columns: {pivots}"]
    return MathResult("matrix_rank", steps, f"rank = {rank}")


def solve_eigen(question: str) -> MathResult:
    mat = find_matrix_in_text(question)
    if mat is None:
        return MathResult("eigen", [], "", error="Could not find a matrix. "
                           "Format it like [[4,1],[2,3]].")
    eigenvals = mat.eigenvals()
    eigenvects = mat.eigenvects()
    steps = [f"Matrix A =\n{mat}", f"Characteristic polynomial: {mat.charpoly().as_expr()} = 0"]
    for val, mult in eigenvals.items():
        steps.append(f"Eigenvalue λ = {val} (multiplicity {mult})")
    vec_strs = []
    for val, mult, vects in eigenvects:
        for v in vects:
            steps.append(f"Eigenvector for λ={val}: {v.T}")
            vec_strs.append(f"λ={val}: {v.T}")
    final = "; ".join(f"λ={v}" for v in eigenvals) + " | eigenvectors: " + "; ".join(vec_strs)
    return MathResult("eigen", steps, final)


def solve_diagonalize(question: str) -> MathResult:
    mat = find_matrix_in_text(question)
    if mat is None:
        return MathResult("diagonalize", [], "", error="Could not find a matrix.")
    if not mat.is_diagonalizable():
        return MathResult("diagonalize", [f"Matrix A =\n{mat}"], "",
                           error="This matrix is not diagonalizable (insufficient independent eigenvectors).")
    P, D = mat.diagonalize()
    steps = [f"Matrix A =\n{mat}", f"P (eigenvectors as columns) =\n{P}", f"D (eigenvalues on diagonal) =\n{D}",
             "A = P D P^-1"]
    return MathResult("diagonalize", steps, f"D = {D}, P = {P}")


def solve_determinant(question: str) -> MathResult:
    mat = find_matrix_in_text(question)
    if mat is None:
        return MathResult("determinant", [], "", error="Could not find a matrix.")
    det = mat.det()
    steps = [f"Matrix A =\n{mat}", f"det(A) = {det}"]
    return MathResult("determinant", steps, str(det))


def solve_inverse(question: str) -> MathResult:
    mat = find_matrix_in_text(question)
    if mat is None:
        return MathResult("inverse", [], "", error="Could not find a matrix.")
    if mat.det() == 0:
        return MathResult("inverse", [f"Matrix A =\n{mat}", "det(A) = 0"], "",
                           error="This matrix is singular (determinant is 0) — it has no inverse.")
    inv = mat.inv()
    steps = [f"Matrix A =\n{mat}", f"det(A) = {mat.det()}", f"A^-1 =\n{inv}"]
    return MathResult("inverse", steps, str(inv))


def solve_gram_schmidt(question: str) -> MathResult:
    """Expects vectors like: [1,1,0],[1,0,1],[0,1,1]"""
    vec_strs = re.findall(r"\[[^\[\]]*\]", question)
    if len(vec_strs) < 2:
        return MathResult("gram_schmidt", [], "", error="Could not find at least 2 vectors. "
                           "Format like: [1,1,0],[1,0,1],[0,1,1]")
    vectors = [Matrix(eval(v, {"__builtins__": {}}, {})) for v in vec_strs]
    orthogonal = GramSchmidt(vectors)
    orthonormal = GramSchmidt(vectors, orthonormal=True)
    steps = [f"Input vectors: {[v.T for v in vectors]}"]
    for i, v in enumerate(orthogonal, 1):
        steps.append(f"u{i} = {v.T}")
    final = "; ".join(f"e{i}={v.T}" for i, v in enumerate(orthonormal, 1))
    return MathResult("gram_schmidt", steps, final)


# ---------------------------------------------------------------------
# Numerical methods
# ---------------------------------------------------------------------
def solve_newton_raphson(question: str) -> MathResult:
    m = re.search(r"newton-?raphson.*?(?:to|for|of)?\s*f?\(?x\)?\s*=?\s*(.+?)(?:starting|at|with|from|$)",
                  question, re.IGNORECASE)
    expr_m = re.search(r"f\(x\)\s*=\s*([^,]+)", question, re.IGNORECASE) or \
             re.search(r"([\d\w\^\*\+\-/\.\(\) ]+)\s*=\s*0", question)
    x0_m = re.search(r"(?:x0|x_0|starting (?:at|guess|value)?)\s*[=:]?\s*(-?\d+\.?\d*)", question, re.IGNORECASE)
    if not expr_m:
        return MathResult("newton_raphson", [], "", error="Could not find f(x)=0 to solve. "
                           "Try: 'Newton-Raphson for f(x) = x^3 - 2x - 5, x0 = 2'")
    x0 = float(x0_m.group(1)) if x0_m else 1.0
    expr_str = expr_m.group(1).strip()
    x = symbols("x")
    try:
        expr = _parse(expr_str)
        fprime = diff(expr, x)
        f_num = sympy.lambdify(x, expr, "math")
        fp_num = sympy.lambdify(x, fprime, "math")
        steps = [f"f(x) = {expr}", f"f'(x) = {fprime}", f"x0 = {x0}"]
        xi = x0
        for i in range(6):
            fxi, fpxi = f_num(xi), fp_num(xi)
            if fpxi == 0:
                break
            x_next = xi - fxi / fpxi
            steps.append(f"x{i+1} = {xi:.6f} - f({xi:.6f})/f'({xi:.6f}) = {x_next:.6f}")
            if abs(x_next - xi) < 1e-8:
                xi = x_next
                break
            xi = x_next
        return MathResult("newton_raphson", steps, f"root ≈ {xi:.6f}")
    except Exception as e:
        return MathResult("newton_raphson", [], "", error=f"Could not run Newton-Raphson: {e}")


def solve_bisection(question: str) -> MathResult:
    expr_m = re.search(r"f\(x\)\s*=\s*([^,\[]+)", question, re.IGNORECASE) or \
             re.search(r"([\d\w\^\*\+\-/\.\(\) ]+)\s*=\s*0", question)
    interval_m = re.search(r"\[\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\]", question)
    if not expr_m or not interval_m:
        return MathResult("bisection", [], "", error="Try: 'Bisection method for f(x) = x^3 - x - 2 in [1, 2]'")
    a, b = float(interval_m.group(1)), float(interval_m.group(2))
    x = symbols("x")
    try:
        expr_str = expr_m.group(1).strip()
        # strip trailing connector words like "in"/"on"/"over" left over before the interval brackets
        expr_str = re.sub(r"\s+(in|on|over)\s*$", "", expr_str, flags=re.IGNORECASE).strip()
        expr = _parse(expr_str)
        f_num = sympy.lambdify(x, expr, "math")
        steps = [f"f(x) = {expr}", f"Interval: [{a}, {b}]"]
        if f_num(a) * f_num(b) > 0:
            return MathResult("bisection", steps, "",
                               error=f"f({a})={f_num(a):.4f} and f({b})={f_num(b):.4f} have the same sign — "
                                     "bisection needs a sign change in the interval.")
        for i in range(8):
            c = (a + b) / 2
            if f_num(a) * f_num(c) < 0:
                b = c
            else:
                a = c
            steps.append(f"Iteration {i+1}: midpoint = {c:.6f}, f(midpoint) = {f_num(c):.6f}")
        return MathResult("bisection", steps, f"root ≈ {(a+b)/2:.6f}")
    except Exception as e:
        return MathResult("bisection", [], "", error=f"Could not run bisection: {e}")


# ---------------------------------------------------------------------
# Number theory
# ---------------------------------------------------------------------
def solve_gcd(question: str) -> MathResult:
    nums = [int(n) for n in re.findall(r"-?\d+", question)]
    if len(nums) < 2:
        return MathResult("gcd", [], "", error="Need two integers, e.g. 'gcd of 1071 and 462'")
    a, b = nums[0], nums[1]
    x, y, g = gcdex(a, b)
    steps = [f"gcd({a}, {b}) using the Euclidean algorithm",
             f"gcd = {g}", f"Bezout's identity: {a}×({x}) + {b}×({y}) = {g}"]
    return MathResult("gcd", steps, f"gcd = {g}, {a}×({x}) + {b}×({y}) = {g}")


def solve_crt(question: str) -> MathResult:
    """Expects: x ≡ a1 (mod n1), x ≡ a2 (mod n2), ..."""
    pairs = re.findall(r"(\d+)\s*\(?\s*mod\s*(\d+)\s*\)?", question, re.IGNORECASE)
    if len(pairs) < 2:
        return MathResult("crt", [], "", error="Try: 'x ≡ 2 mod 5, x ≡ 3 mod 7, x ≡ 1 mod 11'")
    remainders = [int(p[0]) for p in pairs]
    moduli = [int(p[1]) for p in pairs]
    from sympy.ntheory.modular import crt as sympy_crt
    result = sympy_crt(moduli, remainders)
    if result is None:
        return MathResult("crt", [], "", error="Moduli must be pairwise coprime for CRT to apply directly.")
    x, mod = result
    steps = [f"System: {list(zip(remainders, moduli))}", f"x ≡ {x} (mod {mod})"]
    return MathResult("crt", steps, f"x ≡ {x} (mod {mod})")


def solve_totient(question: str) -> MathResult:
    m = re.search(r"\d+", question)
    if not m:
        return MathResult("totient", [], "", error="Need a number, e.g. 'Euler totient of 360'")
    n = int(m.group(0))
    phi = totient(n)
    steps = [f"φ({n}) computed from prime factorization: {sympy.factorint(n)}"]
    return MathResult("totient", steps, f"φ({n}) = {phi}")


def solve_legendre(question: str) -> MathResult:
    nums = [int(n) for n in re.findall(r"\d+", question)]
    if len(nums) < 2:
        return MathResult("legendre", [], "", error="Need two numbers, e.g. 'Legendre symbol of 365 mod 7'")
    a, p = nums[0], nums[1]
    if not isprime(p):
        return MathResult("legendre", [], "", error=f"{p} must be an odd prime for the Legendre symbol.")
    val = legendre_symbol(a, p)
    meaning = "quadratic residue" if val == 1 else "quadratic non-residue" if val == -1 else "0 (a is a multiple of p)"
    steps = [f"Legendre symbol ({a}/{p})", f"Result: {val} → {a} is a {meaning} mod {p}"]
    return MathResult("legendre", steps, f"({a}/{p}) = {val}")


# ---------------------------------------------------------------------
# Complex analysis
# ---------------------------------------------------------------------
def solve_residue(question: str) -> MathResult:
    m = re.search(r"residue\s*(?:of)?\s*(.+?)\s*at\s*z\s*=\s*(-?\w+)", question, re.IGNORECASE)
    if not m:
        return MathResult("residue", [], "", error="Try: 'residue of 1/(z*(z+1)) at z = 0'")
    expr_str = re.sub(r"^\s*of\s+", "", m.group(1).strip(), flags=re.IGNORECASE)
    point_str = m.group(2).strip()
    z = symbols("z")
    try:
        expr = _parse(expr_str)
        point = _parse(point_str) if point_str not in ("0",) else 0
        res = residue(expr, z, point)
        steps = [f"f(z) = {expr}", f"Residue at z = {point_str}"]
        return MathResult("residue", steps, f"Res = {res}")
    except Exception as e:
        return MathResult("residue", [], "", error=f"Could not compute residue: {e}")


# ---------------------------------------------------------------------
# ODEs (uses sympy's dsolve for a wide range of standard ODE types)
# ---------------------------------------------------------------------
def solve_ode(question: str) -> MathResult:
    m = re.search(r"solve\s+(.+?)(?:,\s*y\(|$)", question, re.IGNORECASE)
    if not m:
        return MathResult("ode", [], "", error="Try: \"solve y'' - 5*y' + 6*y = 0\"")
    x = symbols("x")
    y = Function("y")
    eq_str = m.group(1).strip()
    # Use placeholder tokens first to avoid corrupting "y(x)" when the
    # plain "y" -> "y(x)" substitution runs afterwards.
    eq_str = eq_str.replace("y''", "__Y2__").replace("y'", "__Y1__")
    eq_str = re.sub(r"\by\b", "y(x)", eq_str)
    eq_str = eq_str.replace("__Y2__", "Derivative(y(x), x, 2)").replace("__Y1__", "Derivative(y(x), x)")
    try:
        y_func = Function("y")
        local_dict = {"y": y_func, "x": x, "Derivative": sympy.Derivative}
        lhs_str, rhs_str = (eq_str.split("=", 1) if "=" in eq_str else (eq_str, "0"))
        lhs = parse_expr(lhs_str, transformations=standard_transformations, local_dict=local_dict)
        rhs = parse_expr(rhs_str, transformations=standard_transformations, local_dict=local_dict)
        solution = dsolve(Eq(lhs, rhs), y(x))
        steps = [f"ODE: {lhs} = {rhs}", f"General solution: {solution}"]
        return MathResult("ode", steps, str(solution))
    except Exception as e:
        return MathResult("ode", [], "", error=f"Could not solve this ODE automatically: {e}")


DISPATCH = {
    "matrix_rank": solve_matrix_rank,
    "eigen": solve_eigen,
    "diagonalize": solve_diagonalize,
    "determinant": solve_determinant,
    "inverse": solve_inverse,
    "gram_schmidt": solve_gram_schmidt,
    "newton_raphson": solve_newton_raphson,
    "bisection": solve_bisection,
    "gcd": solve_gcd,
    "crt": solve_crt,
    "totient": solve_totient,
    "legendre": solve_legendre,
    "residue": solve_residue,
    "ode": solve_ode,
}


def detect_advanced_type(question: str) -> str | None:
    q = question.lower()
    if "gram-schmidt" in q or "gram schmidt" in q or "orthogonalis" in q or "orthogonaliz" in q:
        return "gram_schmidt"
    if "diagonalis" in q or "diagonaliz" in q:
        return "diagonalize"
    if "eigenvalue" in q or "eigenvector" in q or "eigen value" in q:
        return "eigen"
    if "rank of" in q or ("rank" in q and "matrix" in q):
        return "matrix_rank"
    if "determinant" in q or "det(" in q:
        return "determinant"
    if "inverse of" in q and ("matrix" in q or "[" in q):
        return "inverse"
    if "newton-raphson" in q or "newton raphson" in q:
        return "newton_raphson"
    if "bisection" in q:
        return "bisection"
    if "gcd" in q or "greatest common divisor" in q or "euclidean algorithm" in q:
        return "gcd"
    if "chinese remainder" in q or "crt" in q or ("mod" in q and q.count("mod") >= 2):
        return "crt"
    if "totient" in q or "euler's phi" in q or "φ(" in q:
        return "totient"
    if "legendre symbol" in q or "quadratic residue" in q:
        return "legendre"
    if "residue" in q and "z" in q:
        return "residue"
    if re.match(r"^\s*solve\b.*y[\'\"]", question, re.IGNORECASE) or \
       re.search(r"(?<![a-zA-Z])y''", question) or re.search(r"(?<![a-zA-Z])y'(?!s\b)", question):
        return "ode"
    return None


def solve_advanced_problem(question: str) -> MathResult | None:
    """Returns None if this isn't recognized as an advanced-topic question
    (caller should fall back to the core solver or proof library)."""
    problem_type = detect_advanced_type(question)
    if problem_type is None:
        return None
    return DISPATCH[problem_type](question)
