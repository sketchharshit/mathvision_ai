"""
MathVision AI — Fine-Tuning Script
=====================================
Fine-tunes an open-source LLM (Mistral-7B, Llama-3-8B, or a smaller model
like Phi-3-mini / TinyLlama) on data/bsc_math_dataset.jsonl (33,449
step-by-step math solutions across the full BSc curriculum) using LoRA.

Why fine-tune on top of the deterministic solvers (math_solver.py,
advanced_solver.py, bsc_solver.py, bsc_solver2.py)?
- The deterministic solvers are always exactly correct for the ~70
  question types they cover, but only for questions matching their
  patterns.
- A fine-tuned LLM generalizes beyond those fixed patterns — it can
  attempt novel phrasings, word problems, and topics the pattern-based
  solvers don't recognize, at the cost of no longer being guaranteed
  correct (LLMs can make arithmetic/reasoning mistakes).
- The recommended setup (see core/bsc_solver2's load_llm-style hook, or
  wire this into math_solver.py similarly) is: try the deterministic
  solvers FIRST (exact, when they match), and only fall back to the
  fine-tuned LLM for questions nothing else recognizes.

No API key required anywhere — this trains and runs entirely locally.

Requirements (install first):
    pip install torch transformers datasets peft trl accelerate bitsandbytes

Usage:
    python fine_tune.py --base-model mistralai/Mistral-7B-v0.1 \
                         --dataset ../data/bsc_math_dataset.jsonl \
                         --output-dir ./mathvision-finetuned \
                         --epochs 3

Hardware notes:
- 7B models with 4-bit QLoRA need roughly 8-10GB of GPU VRAM.
- 33,449 examples at 3 epochs on a single consumer GPU (e.g. RTX 3090)
  takes several hours; budget accordingly, or use --max-examples to
  train on a subset first to sanity-check the pipeline.
- No GPU? Use a small model (--base-model TinyLlama/TinyLlama-1.1B-Chat-v1.0)
  and --no-4bit; it'll be slow but will run on CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

MIN_SUPPORTED = (3, 10)
if sys.version_info[:2] < MIN_SUPPORTED:
    print(
        f"Warning: this script targets Python {'.'.join(map(str, MIN_SUPPORTED))}+ "
        f"(you're running {sys.version.split()[0]}).",
        file=sys.stderr,
    )

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer


PROMPT_TEMPLATE = (
    "### Subject: {subject} ({code})\n"
    "### Problem:\n{instruction}\n\n"
    "### Solution:\n{output}"
)


@dataclass(slots=True)
class TrainConfig:
    base_model: str
    dataset_path: Path
    output_dir: Path
    epochs: int = 3
    batch_size: int = 2
    learning_rate: float = 2e-4
    use_4bit: bool = True
    max_seq_length: int = 1024
    max_examples: int | None = None


def load_jsonl_dataset(path: Path, max_examples: int | None = None) -> Dataset:
    """Load the BSc math dataset ({instruction, output, subject, code,
    topic} per line) and format each row as a single training text field
    that includes the subject/topic as light context, since the same
    question phrasing can appear in different subjects with different
    expected solution styles."""
    examples: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_examples is not None and i >= max_examples:
                break
            line = line.strip()
            if not line:
                continue
            row: dict[str, str] = json.loads(line)
            text = PROMPT_TEMPLATE.format(
                subject=row.get("subject", "Mathematics"),
                code=row.get("code", ""),
                instruction=row["instruction"],
                output=row["output"],
            )
            examples.append({"text": text})
    return Dataset.from_list(examples)


def build_quant_config(use_4bit: bool) -> BitsAndBytesConfig | None:
    if not (use_4bit and torch.cuda.is_available()):
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", dest="base_model", type=str, required=True,
                         help="Hugging Face model id, e.g. mistralai/Mistral-7B-v0.1")
    parser.add_argument("--dataset", dest="dataset_path", type=Path,
                         default=Path("../data/bsc_math_dataset.jsonl"),
                         help="Path to bsc_math_dataset.jsonl")
    parser.add_argument("--output-dir", dest="output_dir", type=Path,
                         default=Path("./mathvision-finetuned"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=2)
    parser.add_argument("--learning-rate", dest="learning_rate", type=float, default=2e-4)
    parser.add_argument("--no-4bit", dest="use_4bit", action="store_false", default=True,
                         help="Disable 4-bit QLoRA quantization (use on CPU-only setups)")
    parser.add_argument("--max-seq-length", dest="max_seq_length", type=int, default=1024)
    parser.add_argument("--max-examples", dest="max_examples", type=int, default=None,
                         help="Train on only the first N examples (useful for a quick sanity check)")
    ns = parser.parse_args()
    return TrainConfig(
        base_model=ns.base_model,
        dataset_path=ns.dataset_path,
        output_dir=ns.output_dir,
        epochs=ns.epochs,
        batch_size=ns.batch_size,
        learning_rate=ns.learning_rate,
        use_4bit=ns.use_4bit,
        max_seq_length=ns.max_seq_length,
        max_examples=ns.max_examples,
    )


def main() -> None:
    cfg = parse_args()

    if not cfg.dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {cfg.dataset_path}\n"
            f"Expected it at ../data/bsc_math_dataset.jsonl relative to this script, "
            f"or pass --dataset with the correct path."
        )

    print(f"Loading dataset from {cfg.dataset_path} ...")
    dataset = load_jsonl_dataset(cfg.dataset_path, cfg.max_examples)
    print(f"Loaded {len(dataset)} training examples.")

    print(f"Loading base model: {cfg.base_model} ...")
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = build_quant_config(cfg.use_4bit)

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=quant_config,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    if quant_config is not None:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    training_args = SFTConfig(
        output_dir=str(cfg.output_dir),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=cfg.learning_rate,
        logging_steps=25,
        save_strategy="epoch",
        fp16=torch.cuda.is_available(),
        use_cpu=not torch.cuda.is_available(),
        report_to="none",
        dataset_text_field="text",
        max_length=cfg.max_seq_length,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    print("Starting training...")
    trainer.train()

    print(f"Saving fine-tuned adapter to {cfg.output_dir} ...")
    trainer.save_model(str(cfg.output_dir))
    tokenizer.save_pretrained(str(cfg.output_dir))
    print("Done. Load it later with peft's PeftModel.from_pretrained().")


if __name__ == "__main__":
    main()