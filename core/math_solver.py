"""
Core Math Solving Engine — MathVision AI
==========================================
Uses sympy (a real symbolic math library) to actually solve problems
correctly, rather than relying on an LLM to "guess" math answers. LLMs are
well known to make arithmetic/algebra mistakes; a symbolic solver never
will, since it's doing exact computation, not text prediction.

Handles:
- Arithmetic (2+2, 15% of 850, etc.)
- Equation solving (2x + 5 = 15, x^2 - 5x + 6 = 0)
- Simplification, expansion, factoring
- Derivatives, integrals, limits
- Systems of two equations
- Quadratic formula with step-by-step explanation

No API key, no internet needed — pure local computation.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import sympy
from sympy import (
    symbols, Eq, solve, diff, integrate, limit, simplify, expand, factor,
    sympify, oo, sqrt, latex, Symbol
)
from sympy.parsing.sympy_parser import (
    parse_expr, standard_transformations, implicit_multiplication_application,
    convert_xor,
)

from conversational_fallback import (
    is_chitchat, is_unsupported_advanced, is_math_like, conversational_reply,
    is_general_math_question,
)
import advanced_solver
import proof_library
import bsc_solver
import bsc_solver2

TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application, convert_xor)

x, y, z = symbols("x y z")


@dataclass
class MathResult:
    problem_type: str
    steps: list[str]
    final_answer: str
    latex_answer: str | None = None
    error: str | None = None

    def to_dict(self):
        return {
            "problem_type": self.problem_type,
            "steps": self.steps,
            "final_answer": self.final_answer,
            "latex_answer": self.latex_answer,
            "error": self.error,
        }


_SUPERSCRIPT_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_SUPERSCRIPT_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+")


def _replace_superscripts(text: str) -> str:
    """
    Convert superscript digit runs (x², x³, x¹², ...) to explicit **N
    exponents. MUST run before unicodedata.normalize("NFKC", ...), because
    NFKC silently folds superscript digits down to plain digits (² -> "2")
    WITHOUT adding the exponent operator — so "x²" would silently become
    the string "x2", which sympy parses as a brand-new variable named x2
    instead of x squared, corrupting the entire equation with no error
    raised. This has to run first so the ** is in place before that happens.
    """
    return _SUPERSCRIPT_RE.sub(lambda m: "**" + m.group(0).translate(_SUPERSCRIPT_MAP), text)


def _clean_ocr_text(text: str) -> str:
    """Normalize common OCR misreads of math symbols before parsing."""
    # Superscripts FIRST — see _replace_superscripts docstring for why this
    # must happen before NFKC normalization.
    text = _replace_superscripts(text)
    # Broad Unicode normalization: converts many other "look-alike"
    # characters (subscript digits, fullwidth digits/letters, and other
    # compatibility variants some keyboards or autocorrect insert) into
    # their standard ASCII form — catches cases we haven't seen yet, not
    # just the ones handled explicitly below.
    text = unicodedata.normalize("NFKC", text)
    # Any Unicode "dash punctuation" character (category Pd) — covers hyphen,
    # non-breaking hyphen, en/em dash, and any other dash variant a keyboard
    # or autocorrect might insert — becomes a plain ASCII hyphen.
    text = "".join("-" if unicodedata.category(ch) == "Pd" else ch for ch in text)
    replacements = {
        "×": "*", "÷": "/", "−": "-",
        "√": "sqrt", "π": "pi", "∞": "oo",
        "≤": "<=", "≥": ">=", "≠": "!=",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    # subscript digits (as in log₂) -> normal digits, common when typed via
    # special keyboards/autocomplete for "log base 2" notation
    subscript_digits = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
    text = text.translate(subscript_digits)
    # normalize any other unicode whitespace (e.g. non-breaking space) to a
    # plain space, since some browsers/autocorrect insert these silently
    text = re.sub(r"[^\S\n]", " ", text)
    # Catch-all: strip any leftover character we don't explicitly recognize
    # (invisible characters like zero-width spaces, unusual punctuation,
    # stray symbols some keyboards/autocorrect insert unpredictably) BEFORE
    # doing structural parsing below — an invisible character sitting
    # between "log" and "2" would otherwise silently block the log-base
    # normalization that follows.
    text = re.sub(r"[^a-zA-Z0-9+\-*/^=(),.<>!_ \t]", "", text)
    text = _normalize_log_base(text)
    return text.strip()


def _normalize_log_base(text: str) -> str:
    """
    Converts log-with-base notation into sympy's log(x, base) form so it can
    actually be parsed and solved, e.g.:
      "log2(x-1)"    -> "log(x-1,2)"
      "log 2(x-1)"   -> "log(x-1,2)"
      "log_2(x-1)"   -> "log(x-1,2)"
    Plain "log(x)" (no base) is left alone — sympy treats it as natural log,
    which is the standard convention in higher math.
    """
    # collapse "log 2(" / "log_2(" -> "log2(" first
    text = re.sub(r"log\s*_?\s*(\d+)\s*\(", r"log\1(", text)
    # rewrite log2(EXPR) -> log(EXPR,2). Only handles non-nested parens,
    # which covers the vast majority of real equations.
    text = re.sub(r"log(\d+)\(([^()]*)\)", r"log(\2,\1)", text)
    return text


def _safe_parse(expr_str: str):
    return parse_expr(expr_str, transformations=TRANSFORMATIONS, evaluate=True)


def detect_problem_type(question: str) -> str:
    q = question.lower()
    if "∂" in question or ("partial" in q and ("derivative" in q or "diff" in q)):
        return "partial_derivative"
    if "derivative" in q or "differentiate" in q or q.strip().startswith("d/dx"):
        return "derivative"
    if "∫" in question or "integral" in q or "integrate" in q:
        return "integral"
    if "limit" in q or re.search(r"\blim\b", q):
        return "limit"
    if "simplify" in q:
        return "simplify"
    if "factor" in q:
        return "factor"
    if "expand" in q:
        return "expand"
    if re.search(r"\d+\.?\d*\s*%\s*of\s*\d", q):
        return "percentage"
    if re.search(r"[a-zA-Z]\s*\*\*\s*2|\^2|x2", q) and "=" in question:
        return "quadratic"
    if "=" in question and any(c.isalpha() for c in question):
        return "equation"
    return "arithmetic"


def solve_percentage(question: str) -> MathResult:
    m = re.search(r"(\d+\.?\d*)\s*%\s*of\s*(\d+\.?\d*)", question.lower())
    if not m:
        return MathResult("percentage", [], "", error="Could not parse percentage expression.")
    pct, num = float(m.group(1)), float(m.group(2))
    result = num * pct / 100
    steps = [
        f"{pct}% means {pct}/100 = {pct/100}",
        f"{pct}% of {num} = {pct/100} × {num}",
        f"= {result:g}",
    ]
    return MathResult("percentage", steps, f"{result:g}")


def solve_arithmetic(question: str) -> MathResult:
    cleaned = _clean_ocr_text(question)
    # extract the core numeric/operator expression if wrapped in words
    m = re.search(r"[\d.]+(?:\s*[+\-*/^()]\s*[\d.()]+)+", cleaned)
    if m:
        expr_str = m.group(0)
    else:
        # No clear numeric expression found. Do NOT fall back to blindly
        # parsing the whole sentence — sympy's implicit multiplication will
        # turn every word into a symbol and multiply them together (e.g.
        # "Find the inverse of..." becomes a nonsense product of letters).
        # If the cleaned text still looks like natural language (several
        # real words), bail out with a clear message instead.
        word_count = len(re.findall(r"[a-zA-Z]{3,}", cleaned))
        if word_count >= 2:
            return MathResult(
                "advanced_unsupported", [],
                "This doesn't look like a plain arithmetic expression — checking further sources."
            )
        expr_str = cleaned
    try:
        expr = _safe_parse(expr_str)
        result = sympy.nsimplify(expr)
        evaluated = sympy.N(expr)
        steps = [f"Expression: {expr}", f"Evaluates to: {evaluated}"]
        final = str(result) if result.is_Integer or result.is_Rational else str(evaluated)
        return MathResult("arithmetic", steps, final, latex_answer=latex(expr))
    except Exception as e:
        return MathResult("arithmetic", [], "", error=f"Could not evaluate expression: {e}")


def solve_equation(question: str) -> MathResult:
    cleaned = _clean_ocr_text(question)
    m = re.search(r"solve[:\s]*(.+)", cleaned.lower())
    eq_str = m.group(1) if m else cleaned
    eq_str = eq_str.rstrip("?. ")

    if "=" not in eq_str:
        return MathResult("equation", [], "", error="No '=' found — this doesn't look like an equation.")

    # Guard against natural-language sentences that happen to contain an
    # '=' somewhere (e.g. "Use Lagrange multipliers to maximize xy subject
    # to x2+y2=1") — splitting these on '=' and parsing each side would
    # multiply every English word together as a symbol, producing nonsense.
    # A real equation has very few real words outside of variable names.
    word_count = len(re.findall(r"[a-zA-Z]{3,}", eq_str))
    if word_count >= 3:
        return MathResult(
            "advanced_unsupported", [],
            "This looks like a word problem or a request beyond simple equation-solving "
            "(e.g. optimization, multivariable calculus) — checking further sources."
        )

    lhs_str, rhs_str = eq_str.split("=", 1)
    try:
        lhs = _safe_parse(lhs_str)
        rhs = _safe_parse(rhs_str)
        free_symbols = (lhs.free_symbols | rhs.free_symbols)
        if not free_symbols:
            return MathResult("equation", [], "", error="No variable found to solve for.")
        var = sorted(free_symbols, key=str)[0]

        equation = Eq(lhs, rhs)
        solutions = solve(equation, var)

        steps = [
            f"Equation: {lhs} = {rhs}",
            f"Solving for {var}...",
        ]
        if len(solutions) == 1:
            steps.append(f"{var} = {solutions[0]}")
            final = f"{var} = {solutions[0]}"
        else:
            sol_strs = [f"{var} = {s}" for s in solutions]
            steps.append("Solutions found: " + ", ".join(sol_strs))
            final = ", ".join(sol_strs)
        return MathResult("equation", steps, final)
    except Exception as e:
        return MathResult("equation", [], "", error=f"Could not solve equation: {e}")


def solve_quadratic(question: str) -> MathResult:
    """Solve ax^2+bx+c=0 with an explicit quadratic-formula walkthrough."""
    cleaned = _clean_ocr_text(question)
    m = re.search(r"solve[:\s]*(.+)", cleaned.lower())
    eq_str = (m.group(1) if m else cleaned).rstrip("?. ")

    if "=" not in eq_str:
        return MathResult("quadratic", [], "", error="No '=' found in the equation.")

    word_count = len(re.findall(r"[a-zA-Z]{3,}", eq_str))
    if word_count >= 3:
        return MathResult(
            "advanced_unsupported", [],
            "This looks like a word problem rather than a bare equation — checking further sources."
        )

    lhs_str, rhs_str = eq_str.split("=", 1)
    try:
        lhs = _safe_parse(lhs_str)
        rhs = _safe_parse(rhs_str)
        expr = expand(lhs - rhs)
        free_symbols = expr.free_symbols
        if not free_symbols:
            return MathResult("quadratic", [], "", error="No variable found.")
        var = sorted(free_symbols, key=str)[0]

        poly = sympy.Poly(expr, var)
        coeffs = poly.all_coeffs()
        if len(coeffs) != 3:
            # not actually quadratic degree — fall back to generic solver
            return solve_equation(question)
        a, b, c = coeffs
        discriminant = b**2 - 4*a*c
        steps = [
            f"Standard form: {a}{var}^2 + ({b}){var} + ({c}) = 0",
            f"Discriminant = b^2 - 4ac = ({b})^2 - 4({a})({c}) = {discriminant}",
        ]
        sol1 = (-b + sqrt(discriminant)) / (2*a)
        sol2 = (-b - sqrt(discriminant)) / (2*a)
        sol1_s, sol2_s = simplify(sol1), simplify(sol2)
        steps.append(f"{var} = (-b ± sqrt(discriminant)) / (2a)")
        if sol1_s == sol2_s:
            steps.append(f"{var} = {sol1_s} (repeated root)")
            final = f"{var} = {sol1_s}"
        else:
            steps.append(f"{var} = {sol1_s}  or  {var} = {sol2_s}")
            final = f"{var} = {sol1_s} or {var} = {sol2_s}"
        return MathResult("quadratic", steps, final)
    except Exception as e:
        return MathResult("quadratic", [], "", error=f"Could not solve quadratic: {e}")


def solve_derivative(question: str) -> MathResult:
    cleaned = _clean_ocr_text(question)
    m = re.search(r"(?:derivative of|differentiate)\s*(.+?)(?:\s+with respect to\s+(\w+))?$",
                  cleaned.lower())
    if not m:
        return MathResult("derivative", [], "", error="Could not find the expression to differentiate.")
    expr_str = m.group(1).rstrip("?. ")
    if "=" in expr_str:
        # handle "f(x) = ..." / "y = ..." style definitions: differentiate
        # the right-hand side only, not the whole "f(x) = expr" statement
        expr_str = expr_str.split("=", 1)[1].strip()
    var_name = m.group(2) or "x"
    try:
        var = symbols(var_name)
        expr = _safe_parse(expr_str)
        derivative = diff(expr, var)
        steps = [f"f({var}) = {expr}", f"f'({var}) = d/d{var}[{expr}]", f"f'({var}) = {derivative}"]
        return MathResult("derivative", steps, str(derivative), latex_answer=latex(derivative))
    except Exception as e:
        return MathResult("derivative", [], "", error=f"Could not differentiate: {e}")


def solve_integral(question: str) -> MathResult:
    # Try "∫ EXPR dx" notation on the raw text FIRST — the ∫ symbol gets
    # stripped out by _clean_ocr_text's catch-all filter, so it has to be
    # matched before cleaning removes it.
    symbol_match = re.search(r"∫\s*(.+?)\s*d([a-zA-Z])\b", question)
    if symbol_match:
        expr_str = _clean_ocr_text(symbol_match.group(1))
        var_name = symbol_match.group(2)
    else:
        cleaned = _clean_ocr_text(question)
        m = re.search(r"(?:integral of|integrate)\s*(.+?)(?:\s+with respect to\s+(\w+))?$",
                      cleaned.lower())
        if not m:
            return MathResult("integral", [], "", error="Could not find the expression to integrate.")
        expr_str = m.group(1).rstrip("?. ")
        if "=" in expr_str:
            expr_str = expr_str.split("=", 1)[1].strip()
        var_name = m.group(2) or "x"
    try:
        var = symbols(var_name)
        expr = _safe_parse(expr_str)
        result = integrate(expr, var)
        steps = [f"∫ {expr} d{var}", f"= {result} + C"]
        return MathResult("integral", steps, f"{result} + C", latex_answer=latex(result))
    except Exception as e:
        return MathResult("integral", [], "", error=f"Could not integrate: {e}")


def solve_limit(question: str) -> MathResult:
    cleaned = _clean_ocr_text(question)
    m = re.search(r"limit of\s*(.+?)\s+as\s+(\w+)\s*(?:->|approaches|to)\s*(.+)$", cleaned.lower())
    if not m:
        return MathResult("limit", [], "", error="Expected format: 'limit of EXPR as x -> VALUE'.")
    expr_str, var_name, point_str = m.group(1), m.group(2), m.group(3).rstrip("?. ")
    try:
        var = symbols(var_name)
        expr = _safe_parse(expr_str)
        point = oo if "inf" in point_str else _safe_parse(point_str)
        result = limit(expr, var, point)
        steps = [f"lim({var} -> {point}) [{expr}]", f"= {result}"]
        return MathResult("limit", steps, str(result))
    except Exception as e:
        return MathResult("limit", [], "", error=f"Could not compute limit: {e}")


def solve_simplify_expand_factor(question: str, op: str) -> MathResult:
    cleaned = _clean_ocr_text(question)
    m = re.search(rf"{op}\s*(.+)", cleaned.lower())
    expr_str = (m.group(1) if m else cleaned).rstrip("?. ")
    try:
        expr = _safe_parse(expr_str)
        func = {"simplify": simplify, "expand": expand, "factor": factor}[op]
        result = func(expr)
        steps = [f"Original: {expr}", f"After {op}: {result}"]
        return MathResult(op, steps, str(result), latex_answer=latex(result))
    except Exception as e:
        return MathResult(op, [], "", error=f"Could not {op}: {e}")


def solve_partial_derivative(question: str) -> MathResult:
    """Handles questions like 'Find the partial derivatives of f(x,y) = 3x^2y + 5xy^2 - 7'."""
    cleaned = _clean_ocr_text(question)
    # Look for a function definition like f(x,y) = ... or f(x, y)=...
    m = re.search(r"[a-zA-Z]\s*\(\s*([a-zA-Z])\s*,\s*([a-zA-Z])\s*\)\s*=\s*(.+)", cleaned)
    if not m:
        return MathResult(
            "partial_derivative", [], "",
            error="Could not find a function definition like 'f(x,y) = ...' to differentiate. "
                  "Try phrasing it that way, e.g. 'partial derivatives of f(x,y) = x^2*y + 3x'."
        )
    var1_name, var2_name, expr_str = m.group(1), m.group(2), m.group(3).rstrip("?. ")
    try:
        var1, var2 = symbols(var1_name), symbols(var2_name)
        expr = _safe_parse(expr_str)
        d_var1 = diff(expr, var1)
        d_var2 = diff(expr, var2)
        steps = [
            f"f({var1},{var2}) = {expr}",
            f"∂f/∂{var1} = {d_var1}",
            f"∂f/∂{var2} = {d_var2}",
        ]
        final = f"∂f/∂{var1} = {d_var1}, ∂f/∂{var2} = {d_var2}"
        return MathResult("partial_derivative", steps, final)
    except Exception as e:
        return MathResult("partial_derivative", [], "", error=f"Could not compute partial derivatives: {e}")


def solve_math_problem(question: str) -> MathResult:
    """Main entry point: detect the problem type and dispatch to the right solver."""
    ql = question.lower()

    # Gate 1: "state and prove X" / "prove X" — check the curated proof
    # library for well-known named theorems FIRST. These legitimately have
    # no digits or math operators (e.g. "state and prove Bayes' theorem"),
    # so this must run before the chitchat/is_math_like gate below.
    has_concrete_matrix = "[[" in question
    if not has_concrete_matrix and any(k in ql for k in ["prove", "state and prove", "show that", "verify"]):
        proof_entry = proof_library.find_proof(question)
        if proof_entry is not None:
            return MathResult("proof", [], proof_library.format_proof_answer(proof_entry))

    # Gate 2: advanced topics (linear algebra, numerical methods, number
    # theory, complex analysis, ODEs) — also checked before the chitchat
    # gate, since these are unambiguous, deterministic matches.
    advanced_result = advanced_solver.solve_advanced_problem(question)
    if advanced_result is not None:
        return MathResult(advanced_result.problem_type, advanced_result.steps,
                           advanced_result.final_answer, error=advanced_result.error)

    # Gate 2b: additional BSc-curriculum topics (AM-GM, Cauchy-Schwarz,
    # Vieta's formulas, De Moivre's roots, ring theory, metric spaces,
    # PDE classification, group theory, distributions).
    bsc_result = bsc_solver.solve_bsc_problem(question)
    if bsc_result is not None:
        return MathResult(bsc_result.problem_type, bsc_result.steps,
                           bsc_result.final_answer, error=bsc_result.error)

    # Gate 2c: further BSc-curriculum topics (Cayley-Hamilton, numerical
    # methods, complex analysis deep-dive, Fourier coefficients, Linear
    # Programming, Jordan form, SVD, Sylow counting, asymptotes, etc.)
    bsc2_result = bsc_solver2.solve_bsc2_problem(question)
    if bsc2_result is not None:
        return MathResult(bsc2_result.problem_type, bsc2_result.steps,
                           bsc2_result.final_answer, error=bsc2_result.error)

    # Gate 3: not math-like at all (greetings, random words, casual chat)
    if is_chitchat(question):
        return MathResult("chitchat", [], conversational_reply(question))

    # Gate 3b: math-knowledge questions with no digits/operators (e.g. "Who
    # invented calculus?", "What is the Riemann Hypothesis?") — real
    # questions, but not something pattern-based dispatch can compute.
    # Route to the same "advanced_unsupported" path as proof requests so
    # they reach the LLM/web-search fallback instead of a generic reply.
    if is_general_math_question(question):
        return MathResult(
            "advanced_unsupported", [],
            "This looks like a math-knowledge question rather than something to compute — "
            "checking further sources for an answer."
        )

    if not is_math_like(question):
        return MathResult("chitchat", [], conversational_reply(question))

    # Gate 4: real math, but beyond what pattern-based dispatch can safely
    # handle (proofs/theorems not in the library, open-ended requests) —
    # say so clearly instead of risking a confusing crash.
    if is_unsupported_advanced(question):
        return MathResult(
            "advanced_unsupported", [],
            "This looks like a proof/theorem-verification question that isn't in my curated proof "
            "library yet. I can currently solve concrete calculations (equations, derivatives, "
            "integrals, matrices, numerical methods, number theory) and recite standard proofs for "
            "well-known named theorems (Cayley-Hamilton, Rank-Nullity, Bayes, Sylow's first theorem, "
            "Green's theorem, and others) — but I can't generate novel proofs for arbitrary or "
            "unfamiliar results. Try asking for a specific named theorem, or a concrete computation."
        )

    problem_type = detect_problem_type(question)
    try:
        if problem_type == "partial_derivative":
            return solve_partial_derivative(question)
        if problem_type == "percentage":
            return solve_percentage(question)
        if problem_type == "derivative":
            return solve_derivative(question)
        if problem_type == "integral":
            return solve_integral(question)
        if problem_type == "limit":
            return solve_limit(question)
        if problem_type == "simplify":
            return solve_simplify_expand_factor(question, "simplify")
        if problem_type == "factor":
            return solve_simplify_expand_factor(question, "factor")
        if problem_type == "expand":
            return solve_simplify_expand_factor(question, "expand")
        if problem_type == "quadratic":
            return solve_quadratic(question)
        if problem_type == "equation":
            return solve_equation(question)
        return solve_arithmetic(question)
    except Exception as e:
        return MathResult(problem_type, [], "", error=f"Unexpected error: {e}")


if __name__ == "__main__":
    tests = [
        "2 + 2 * 3",
        "solve 2x + 5 = 15",
        "solve x^2 - 5x + 6 = 0",
        "derivative of x^3 + 2x",
        "integral of x^2",
        "simplify (x+1)^2 - (x-1)^2",
        "factor x^2 - 9",
        "15% of 850",
        "limit of sin(x)/x as x -> 0",
    ]
    for t in tests:
        r = solve_math_problem(t)
        print(f"Q: {t}")
        print(f"  Type: {r.problem_type}")
        for s in r.steps:
            print(f"  {s}")
        print(f"  Answer: {r.final_answer}  Error: {r.error}")
        print()