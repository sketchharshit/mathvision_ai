"""
Conversational Fallback — MathVision AI
==========================================
Not everything typed into a math chat box is actually a math problem
("hi", "kyu", "thanks", random text). Before math_solver.py tries to force
EVERYTHING through the arithmetic parser (which is wrong — e.g. "kyu" was
getting silently parsed as the multiplication k*y*u), this module decides
whether input is math-like at all, and gives a sensible reply when it's
not — the same "always reply sensibly, never force a wrong category"
philosophy as the earlier agentic_model.py project.
"""

from __future__ import annotations

import re

MATH_KEYWORDS = [
    "solve", "derivative", "differentiate", "integral", "integrate", "limit",
    "simplify", "factor", "expand", "percent", "partial", "equation",
    "of", "matrix", "vector", "sum", "product",
]

CHITCHAT_EXACT = {
    "hi", "hello", "hey", "hii", "hiya", "yo", "sup",
    "good morning", "good evening", "good afternoon",
    "thanks", "thank you", "ok", "okay", "cool", "nice", "bye", "kyu", "kyun",
}

CHITCHAT_SUBSTRINGS = [
    "kya kar rahe", "kya kar rhe", "kaise ho", "kaisi ho", "kya haal",
    "kya chal raha", "tum kaun ho", "who are you", "what are you doing",
    "how are you", "how is it going", "hows it going", "what's up", "whats up",
    "kaun ho tum", "aap kaise ho", "aap kaun ho", "kyu", "kyun",
]

GK_FACTS = {
    "capital of india": "The capital of India is New Delhi.",
    "capital of japan": "The capital of Japan is Tokyo.",
    "who created you": "I was built as MathVision AI's local math-solving engine.",
    "what can you do": "I can solve arithmetic, equations, quadratics, derivatives, "
                        "integrals, limits, factoring, simplification, and percentages — "
                        "just type a math question or upload a photo of one.",
}


GENERAL_MATH_TOPICS = [
    "calculus", "algebra", "geometry", "theorem", "hypothesis", "conjecture",
    "mathematician", "formula", "proof", "number theory", "topology",
    "probability", "statistics", "paradox", "problem", "puzzle", "axiom",
    "postulate", "lemma", "corollary", "series", "sequence", "function",
    "equation", "inequality", "identity", "distribution", "matrix", "vector",
    "group theory", "ring theory", "set theory", "logic", "fractal",
]

QUESTION_STARTERS = ["who ", "what ", "when ", "why ", "how ", "explain ", "define "]


def is_general_math_question(text: str) -> bool:
    """
    Catches math-knowledge questions that don't contain digits/operators/
    computation keywords (so is_math_like() misses them) but are clearly
    asking about a math topic, e.g. "Who invented calculus?",
    "What is the Riemann Hypothesis?", "Explain the Monty Hall problem".
    These should go to the advanced_unsupported gate (LLM/web fallback),
    not be treated as chitchat.
    """
    tl = text.strip().lower()
    looks_like_question = tl.endswith("?") or any(tl.startswith(s) for s in QUESTION_STARTERS)
    mentions_math_topic = any(topic in tl for topic in GENERAL_MATH_TOPICS)
    return looks_like_question and mentions_math_topic


def is_math_like(text: str) -> bool:
    """Does this look like an actual math question? True if it has digits,
    common math operators, or an explicit math keyword. Deliberately
    conservative: plain words with no numbers or operators (e.g. "kyu",
    "hi", "thanks") should NOT be treated as math, even though a symbol
    parser could technically interpret letters as variables."""
    if re.search(r"\d", text):
        return True
    if re.search(r"[+\-*/^%=]", text):
        return True
    tl = text.lower()
    if any(re.search(rf"\b{kw}\b", tl) for kw in MATH_KEYWORDS):
        return True
    return False


def is_chitchat(text: str) -> bool:
    stripped = text.strip().lower().strip("!.? ")
    if stripped in CHITCHAT_EXACT:
        return True
    if any(p in stripped for p in CHITCHAT_SUBSTRINGS):
        return True
    return False


def is_unsupported_advanced(text: str) -> bool:
    """Requests like 'verify Clairaut's theorem', 'prove that...' are real
    math, but well beyond what this solver's pattern-based dispatch can
    safely handle — better to say so clearly than crash on a confusing
    parse error (e.g. an apostrophe in "Clairaut's" breaking expression
    parsing)."""
    tl = text.lower()
    return any(k in tl for k in ["verify", "prove", "proof that", "show that", "theorem"])


def conversational_reply(text: str) -> str:
    tl = text.strip().lower().strip("!.? ")
    for key, fact in GK_FACTS.items():
        if key in tl:
            return fact
    if any(p in tl for p in ["kya kar rahe", "kya kar rhe", "kya chal raha"]):
        return ("Bas yahan hoon aapke math sawalon ka jawab dene ke liye! Koi bhi equation, "
                "derivative, integral, ya calculation poochiye.")
    if any(p in tl for p in ["kaise ho", "kaisi ho", "how are you"]):
        return "Main theek hoon! Aap batayein, kaunsa math problem solve karna hai?"
    if tl in ("thanks", "thank you"):
        return "You're welcome! Ask me another math question anytime."
    if tl in ("kyu", "kyun"):
        return ("Ye ek math solver hai, isliye main sirf math-related sawalon ka jawab de sakta "
                "hoon. Koi equation ya calculation poochiye — jaise 'solve x^2 - 5x + 6 = 0'.")
    return ("Hi! I'm MathVision AI — ask me a math question (equations, derivatives, integrals, "
            "factoring, percentages, and more), or upload a photo of a problem.")