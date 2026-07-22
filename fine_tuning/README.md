# MathVision AI — Fine-Tuning Guide

`data/bsc_math_dataset.jsonl` (33,449 examples) ko use karke apna khud ka
math-focused LLM fine-tune karne ka poora setup.

## Kyun fine-tune karein (jab deterministic solvers already hain)?

MathVision ke `core/` mein already 4 solver modules hain
(`math_solver.py`, `advanced_solver.py`, `bsc_solver.py`, `bsc_solver2.py`)
jo ~70 question-types ko **exactly correct** solve karte hain — koi
training ki zaroorat nahi unke liye.

Fine-tuning tab useful hai jab aap chahte hain:
- Naye phrasing/word-problems handle karna jo pattern-matching solvers
  detect nahi karte
- Ek fallback jo kisi bhi tarah ke math sawal ka reasonable attempt kare,
  bhale hi wo koi specific pattern na ho

**Best practice**: pehle deterministic solvers try karein (exact answer
milta hai jab bhi match ho), aur sirf jab wo koi match na dhoondein, tabhi
fine-tuned LLM ko fallback ke roop mein call karein — jaisa `bsc_solver2.py`
ke comments mein explain kiya hai.

## Setup

```bash
cd fine_tuning
pip install torch transformers datasets peft trl accelerate bitsandbytes
```

## Chalane ke liye

```bash
python fine_tune.py \
  --base-model mistralai/Mistral-7B-v0.1 \
  --dataset ../data/bsc_math_dataset.jsonl \
  --output-dir ./mathvision-finetuned \
  --epochs 3
```

**Pehle quick sanity-check ke liye** (chhote model, chhote dataset subset se
test karein ki pipeline sahi kaam kar rahi hai, poore 33k par jaane se
pehle):
```bash
python fine_tune.py \
  --base-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --dataset ../data/bsc_math_dataset.jsonl \
  --output-dir ./test-finetuned \
  --epochs 1 --batch-size 1 --no-4bit --max-examples 500
```

## Data format jo model dekhega

```
### Subject: Algebra (BMATH101)
### Problem:
Find all 5th roots of z = 27(cos 270° + i sin 270°) using De Moivre's theorem.

### Solution:
Thought: By De Moivre's theorem...
Step: r^(1/5) = 27^(1/5) = 1.9332
Step: Angles are (270° + 360°k)/5 for k=0,...,4
Final Answer: The 5 roots are: ...
```

Subject/code context include kiya hai taaki model ko pata chale konsa
domain-specific notation/convention use karna hai.

## Fine-tuned model ko wapas MathVision mein use karna

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-v0.1")
model = PeftModel.from_pretrained(base, "./mathvision-finetuned")
tokenizer = AutoTokenizer.from_pretrained("./mathvision-finetuned")

prompt = "### Subject: Algebra (BMATH101)\n### Problem:\nSolve x^2-5x+6=0\n\n### Solution:\n"
inputs = tokenizer(prompt, return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=300)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

## Hardware notes

- 7B model + 4-bit QLoRA: ~8-10GB VRAM chahiye
- 33,449 examples, 3 epochs: consumer GPU (RTX 3090 jaisa) par kai ghante
  lagenge — pehle `--max-examples` se chhota test karein
- GPU nahi hai? `TinyLlama/TinyLlama-1.1B-Chat-v1.0` + `--no-4bit` use
  karein — CPU par chalega, dheere lekin chalega

## Ek dataset fix bhi kiya

Fine-tuning script banate waqt dataset mein ek chhoti si formatting bug
mili ("3th roots" ki jagah "3rd roots" hona chahiye tha) — 455 examples
mein thi, sab fix kar diya gaya hai.
