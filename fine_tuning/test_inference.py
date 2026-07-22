"""
Quick test script for your fine-tuned adapter.

Usage:
    python3 test_inference.py --adapter ./test-finetuned --base-model TinyLlama/TinyLlama-1.1B-Chat-v1.0
"""

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TEMPLATE = (
    "### Instruction:\n{instruction}\n\n### Response:\n"
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--adapter", default="./test-finetuned")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Loading base model: {args.base_model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float32,
        device_map="cpu",
    )

    print(f"Loading adapter from: {args.adapter} ...")
    model = PeftModel.from_pretrained(base_model, args.adapter)
    model.eval()

    print("\nType a math question (or 'quit' to exit).\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue

        prompt = PROMPT_TEMPLATE.format(instruction=question)
        inputs = tokenizer(prompt, return_tensors="pt")

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )

        full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        response = full_text[len(prompt):].strip()
        print(f"\nModel: {response}\n")


if __name__ == "__main__":
    main()
