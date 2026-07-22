"""
Loads the fine-tuned MathVision model (once, lazily) and exposes a simple
ask_llm() function that the web app can call as a fallback when the
symbolic solver (math_solver.py) can't handle a question.

Prefers a merged standalone model (./fine_tuning/merged-model) if present;
otherwise falls back to base model + LoRA adapter (./fine_tuning/test-finetuned).
"""

from __future__ import annotations

from pathlib import Path

import torch

PROMPT_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"

BASE_DIR = Path(__file__).resolve().parent.parent
FINE_TUNING_DIR = BASE_DIR / "fine_tuning"
MERGED_MODEL_DIR = FINE_TUNING_DIR / "merged-model-full"
ADAPTER_DIR = FINE_TUNING_DIR / "test-finetuned"
BASE_MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

_model = None
_tokenizer = None

# The exact topics the model was fine-tuned on (from data/bsc_math_dataset.jsonl).
# We only trust the model's output for questions that plausibly relate to one
# of these — anything else is out-of-domain and the model is likely to
# hallucinate rather than give a real answer.
TRAINED_TOPICS = [
    "am-gm", "arc length", "asymptote", "bayes", "beta and gamma", "cardan",
    "cauchy", "cayley-hamilton", "cayley hamilton", "chebyshev", "chinese remainder",
    "convergence", "cyclic group", "d'alembert", "darboux", "de moivre",
    "directional derivative", "gradient", "double integral", "eigenvalue",
    "eigenvector", "euler's method", "euler's totient", "fermat", "ferrari",
    "fourier", "abelian group", "gcd", "euclidean algorithm", "gram-schmidt",
    "graph problem", "graphical method", "harmonic conjugate", "improper integral",
    "uniformly convergent", "jordan canonical", "lagrange", "laurent series",
    "leibniz", "diophantine", "maxima and minima", "metric axiom", "möbius",
    "mobius transformation", "named theorem", "normal distribution", "open and closed set",
    "parseval", "partial derivative", "pointwise convergence", "poisson distribution",
    "power series", "quadratic residue", "quotient ring", "radius of convergence",
    "rank of a matrix", "rank-nullity", "ratio test", "root test", "recurrence relation",
    "residue", "svd", "separable ode", "simplex method", "simpson's rule", "subring",
    "ideal", "sylow", "taylor series", "taylor's theorem", "maclaurin",
    "term-by-term differentiation", "trapezoidal rule", "uniform convergence",
    "vieta", "weierstrass", "zero divisor", "binomial distribution",
]


def is_in_training_domain(question: str) -> bool:
    """
    Heuristic check: does this question plausibly relate to a topic the model
    was actually fine-tuned on? Also requires an actual identity/theorem
    statement (an '=' sign, or a recognized topic keyword) rather than a bare
    fragment like "prove sin(1+x)" with nothing to prove.
    """
    q = question.lower()
    return any(topic in q for topic in TRAINED_TOPICS)


def _load_model():
    """Load the model once and cache it. Returns (model, tokenizer) or (None, None)."""
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if MERGED_MODEL_DIR.exists():
        print(f"[llm_solver] Loading merged model from {MERGED_MODEL_DIR} ...")
        _tokenizer = AutoTokenizer.from_pretrained(str(MERGED_MODEL_DIR))
        _model = AutoModelForCausalLM.from_pretrained(
            str(MERGED_MODEL_DIR), torch_dtype=torch.float32
        )
    elif ADAPTER_DIR.exists():
        from peft import PeftModel

        print(f"[llm_solver] Loading base model + adapter from {ADAPTER_DIR} ...")
        _tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME, torch_dtype=torch.float32
        )
        _model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    else:
        print("[llm_solver] No fine-tuned model found — LLM fallback disabled.")
        return None, None

    _model.eval()
    return _model, _tokenizer


def is_available() -> bool:
    return MERGED_MODEL_DIR.exists() or ADAPTER_DIR.exists()


def ask_llm(question: str, max_new_tokens: int = 200) -> str | None:
    """Ask the fine-tuned model a question. Returns None if no model is available."""
    model, tokenizer = _load_model()
    if model is None:
        return None

    prompt = PROMPT_TEMPLATE.format(instruction=question)
    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.15,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return full_text[len(prompt):].strip()