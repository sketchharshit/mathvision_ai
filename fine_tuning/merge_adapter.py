"""
Merge the fine-tuned LoRA adapter into the base model, producing a single
standalone model folder that can be loaded directly (no PEFT needed).

Usage:
    python3 merge_adapter.py --base-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --adapter ./test-finetuned --output ./merged-model
"""

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--adapter", default="./test-finetuned")
    parser.add_argument("--output", default="./merged-model")
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Loading base model: {args.base_model} ...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.float32
    )

    print(f"Loading adapter from: {args.adapter} ...")
    model = PeftModel.from_pretrained(base_model, args.adapter)

    print("Merging adapter into base model weights...")
    merged = model.merge_and_unload()

    print(f"Saving merged model to: {args.output} ...")
    merged.save_pretrained(args.output)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.save_pretrained(args.output)

    print("Done. You can now load this folder directly with:")
    print(f'  AutoModelForCausalLM.from_pretrained("{args.output}")')


if __name__ == "__main__":
    main()
