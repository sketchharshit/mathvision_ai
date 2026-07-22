"""
MathVision AI — Backend Server
=================================
A local Flask server exposing:
  - GET  /                 -> serves the chat-style web UI
  - POST /ask              -> {"question": "..."} -> solved math answer
  - POST /upload           -> multipart image upload -> OCR -> solved answer
  - GET  /stats             -> usage stats from logged interactions

Run:
    pip install flask sympy pytesseract pillow
    python app.py

Then open http://localhost:5000 in a browser.

No API key required anywhere — everything runs locally.
"""

from __future__ import annotations

import sys
from pathlib import Path

from flask import Flask, request, jsonify, render_template

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

from math_solver import solve_math_problem
from ocr_reader import extract_text_from_bytes, check_tesseract_installed
from interaction_logger import log_interaction, summarize_interactions
from llm_solver import ask_llm, is_available as llm_is_available, is_in_training_domain
from web_search_solver import search_web

BASE_DIR = Path(__file__).resolve().parent.parent
app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)

MAX_UPLOAD_SIZE = 8 * 1024 * 1024  # 8MB
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE


def _apply_llm_fallback(question: str, result_dict: dict) -> dict:
    """
    If the symbolic solver flagged this as a genuinely advanced/unsupported
    question (proofs, named theorems, etc. — the domain the fine-tuned model
    was actually trained on), try the fine-tuned model instead.

    NOTE: this deliberately does NOT fire on generic parsing errors from the
    equation/arithmetic solvers — those should be fixed in math_solver.py
    itself (sympy is exact; the LLM is not, and will hallucinate on
    out-of-domain questions like everyday algebra it wasn't trained on).
    """
    needs_fallback = result_dict.get("problem_type") == "advanced_unsupported"
    if not needs_fallback:
        return result_dict

    if llm_is_available() and is_in_training_domain(question):
        llm_answer = ask_llm(question)
        if llm_answer:
            result_dict["final_answer"] = llm_answer
            result_dict["problem_type"] = "advanced_unsupported_llm_fallback"
            result_dict["error"] = None
            result_dict["source"] = "fine_tuned_model"
            return result_dict

    # Out of the local model's domain (or it gave nothing) — try a free web
    # search as a last resort. Requires internet; not as reliable as the
    # symbolic solver or the fine-tuned model on its trained topics, so it's
    # clearly labelled as a web-sourced, unverified answer.
    web_answer = search_web(question)
    if web_answer:
        result_dict["final_answer"] = (
            f"{web_answer}\n\n(Sourced from a web search — not verified by the symbolic "
            f"solver, so please double-check this.)"
        )
        result_dict["problem_type"] = "advanced_unsupported_web_fallback"
        result_dict["error"] = None
        result_dict["source"] = "web_search"
    else:
        result_dict["final_answer"] = (
            "I couldn't find a reliable answer for this — neither locally nor via web "
            "search (check the server's terminal for a [web_search_solver] error, and "
            "confirm this machine has an internet connection). Try rephrasing, or ask "
            "about a specific named theorem/computation instead."
        )

    return result_dict


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "No question provided."}), 400

    result = solve_math_problem(question)
    response = result.to_dict()
    response = _apply_llm_fallback(question, response)
    log_interaction(
        question=question, source="text", problem_type=response["problem_type"],
        final_answer=response["final_answer"], error=response["error"],
    )
    return jsonify(response)


@app.route("/upload", methods=["POST"])
def upload():
    ok, msg = check_tesseract_installed()
    if not ok:
        return jsonify({"error": msg}), 500

    if "image" not in request.files:
        return jsonify({"error": "No image file uploaded (expected field name 'image')."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    try:
        image_bytes = file.read()
        extracted_text = extract_text_from_bytes(image_bytes)
    except Exception as e:
        return jsonify({"error": f"Could not read image: {e}"}), 400

    if not extracted_text:
        return jsonify({
            "error": "Could not extract any text from the image. Try a clearer, "
                     "well-lit photo of a printed/typed problem."
        }), 200

    result = solve_math_problem(extracted_text)
    response = result.to_dict()
    response = _apply_llm_fallback(extracted_text, response)
    log_interaction(
        question=extracted_text, source="image", problem_type=response["problem_type"],
        final_answer=response["final_answer"], error=response["error"], ocr_raw_text=extracted_text,
    )
    response["ocr_extracted_text"] = extracted_text
    return jsonify(response)


@app.route("/stats")
def stats():
    return jsonify(summarize_interactions())


@app.route("/health")
def health():
    ok, msg = check_tesseract_installed()
    return jsonify({"status": "ok", "ocr_available": ok, "ocr_message": msg})


if __name__ == "__main__":
    ok, msg = check_tesseract_installed()
    print(msg)
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)