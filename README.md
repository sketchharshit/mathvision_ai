# MathVision AI — Local Math-Solving Agent (No API Key)

MathVision mein integrate karne ke liye ek complete, working math AI
system — text se sawal poochne ka "ask" feature, image upload karke
problems solve karna, aur real symbolic math engine jo LLM se bhi zyada
accurate hai calculations ke liye. Sab kuch local chalta hai, koi API key
nahi chahiye.

## 🎯 Ye kya karta hai

1. **Ask feature** (jaisa har AI mein hota hai) — text mein math sawal
   type karke turant step-by-step solution
2. **Image upload** — math problem ki photo upload karo, OCR se text
   nikalega, phir solve karega
3. **Real symbolic math engine** (sympy) — arithmetic, equations,
   quadratics, derivatives, integrals, limits, factoring, simplification
4. **Usage logging** — har sawal ek dataset mein save hota hai, taaki
   system ke real usage patterns dekh ke aage improve kiya ja sake

## 📁 Folder Structure

```
mathvision_ai/
├── core/
│   ├── math_solver.py         -- symbolic math engine (sympy based)
│   ├── ocr_reader.py           -- image se text nikalne ka module
│   └── interaction_logger.py   -- har sawal log karta hai
├── web/
│   └── app.py                  -- Flask backend (/ask, /upload endpoints)
├── templates/
│   └── index.html               -- chat-style web UI
├── static/
│   ├── style.css                -- "Blueprint Notebook" theme
│   └── script.js                -- frontend logic (ask + image upload)
├── data/
│   └── interactions.jsonl       -- (auto-generated) usage log
├── analyze_interactions.py     -- usage stats + failure analysis
└── requirements.txt
```

## 🚀 Shuru kaise karein

### 1. Python packages install karein
```bash
cd mathvision_ai
pip install -r requirements.txt
```

### 2. Tesseract OCR install karein (image feature ke liye)
```bash
# Ubuntu/Debian
sudo apt-get install tesseract-ocr

# Mac
brew install tesseract

# Windows
# https://github.com/UB-Mannheim/tesseract/wiki se installer download karein
```

### 3. Server chalayein
```bash
cd web
python3 app.py
```
Browser mein `http://localhost:5000` kholein — chat UI turant use kar
sakte hain.

## 🧪 Test karke dekha hai (real verified examples)

| Sawal | Answer |
|---|---|
| `solve 2x + 5 = 15` | `x = 5` |
| `solve x^2 - 5x + 6 = 0` | Discriminant se step-by-step: `x = 2` ya `x = 3` |
| `derivative of x^3 + 2x` | `3x^2 + 2` |
| `integral of x^2` | `x^3/3 + C` |
| `factor x^2 - 9` | `(x-3)(x+3)` |
| `15% of 850` | `127.5` |
| `limit of sin(x)/x as x -> 0` | `1` |
| Image with "factor x²-9" | OCR se text nikal ke `(x-3)(x+3)` |

Image upload ke liye maine specifically test kiya ki OCR exponents
("x²" ya "x^2") ko sahi padhe — Tesseract aksar `^` symbol ko `*` ya
superscript digits ko normal digit padhta hai, isliye maine
`ocr_reader.py` mein ek normalization step add kiya jo isse fix karta hai.

## 🔌 MathVision mein integrate kaise karein

Ye 3 tarike se integrate ho sakta hai:

**Option A — Backend API ke roop mein**: `web/app.py` ko apne existing
server ke saath chalayein (ya isi Flask app ko apne app mein mount karein),
aur MathVision se `/ask` aur `/upload` endpoints ko call karein.

**Option B — Sirf core logic use karein**: `core/math_solver.py` aur
`core/ocr_reader.py` ko directly apne codebase mein import karke use
karein, apna khud ka UI/API layer bana ke:
```python
from math_solver import solve_math_problem
result = solve_math_problem("solve x^2 - 5x + 6 = 0")
print(result.final_answer)  # "x = 3 or x = 2"
print(result.steps)          # step-by-step list
```

**Option C — Poora frontend bhi use karein**: `templates/index.html`,
`static/style.css`, aur `static/script.js` ko apne project mein copy
karke apne branding/colors ke hisaab se customize kar sakte hain.

## 🧠 "Large-scale data se trained" aur "seekhta hai" — honest explanation

Aapne kaha tha ki system "large scale data se trained ho aur logo ke
prompts se bhi seekhe." Yahan ek transparent clarification zaroori hai:

- **Math ke liye**, ye system ek generic LLM se **behtar** hai kyunki ye
  symbolic computation (sympy) use karta hai — matlab har calculation
  exactly correct hoti hai, kabhi "guess" nahi karta. Isko "training data"
  ki zaroorat nahi kyunki ye asli math kar raha hai, prediction nahi.
- **"Seekhna" (learning from prompts)** is version mein practical roop mein
  implement kiya gaya hai: har sawal `data/interactions.jsonl` mein log
  hota hai. `analyze_interactions.py` chala ke aap dekh sakte hain log
  mein kaun se problem-types fail ho rahe hain, aur `math_solver.py` mein
  unke liye naya handler add kar sakte hain — ye ek real, actionable
  improvement loop hai.
- **Asli neural "self-learning"** (jaisa ki bade LLMs karte hain) ke liye
  GPU infrastructure chahiye hoti hai online fine-tuning ke liye, jo abhi
  is scope mein nahi hai. Agar aap chahte hain, pehle diye gaye
  `fine_tune.py` (agentic model project se) is `interactions.jsonl` file
  ko dataset ki tarah use karke ek open-source LLM (Mistral/Llama) ko
  periodically retrain kar sakte hain real user questions par — ye
  "batch learning" hai, live/online learning nahi, lekin practical aur
  honest approach hai.

## ⚠️ Limitations

1. **Handwriting OCR** kamzor hai — Tesseract printed/typed text par best
   kaam karta hai. Photo clear aur well-lit honi chahiye, printed/typed
   problems ke liye.
2. Math solver **known problem types** (arithmetic, equations, calculus,
   factoring) tak accurate hai — bilkul naye tarah ke word problems
   (jaise "a train leaves station A...") abhi supported nahi hain; unke
   liye NLP-based extraction ya LLM integration add karna hoga.
3. Multi-step/complex word problems ke liye is version mein dedicated
   handler nahi hai.

## 🎓 Advanced Topics Support (naya)

Undergraduate/graduate math curriculum ke liye ye bhi ab solve hote hain:

**Linear Algebra**: eigenvalues/eigenvectors, diagonalization, rank, determinant,
inverse, Gram-Schmidt orthogonalization
```
Find the eigenvalues and eigenvectors of the matrix [[4,1],[2,3]]
Diagonalise the matrix [[4,1],[2,3]]
Find the rank of [[1,2,3],[4,5,6],[7,8,9]]
Apply Gram-Schmidt to [1,1,0],[1,0,1],[0,1,1]
```

**Numerical Methods**: Newton-Raphson, Bisection
```
Use Newton-Raphson for f(x) = x^3 - 2x - 5, x0 = 2
Bisection method for f(x) = x^3 - x - 2 in [1, 2]
```

**Number Theory**: GCD/Bezout, Chinese Remainder Theorem, Euler totient, Legendre symbol
```
gcd of 1071 and 462
Solve x = 2 mod 5, x = 3 mod 7, x = 1 mod 11 using CRT
Euler totient of 360
Legendre symbol of 365 mod 7
```

**Complex Analysis**: residues
```
residue of 1/(z*(z+1)) at z = 0
```

**ODEs**: sympy's general ODE solver
```
solve y'' - 5*y' + 6*y = 0
```

**Multivariable Calculus**: partial derivatives
```
Find the first-order partial derivatives of f(x,y)=3x^2y+5xy^2-7
```

**Named theorem proofs** — a curated library of standard, textbook-correct
proofs (NOT generated — looked up, so always correct) for well-known results:
Cayley-Hamilton, Rank-Nullity, Bayes' theorem, Chebyshev's inequality,
Monotone Convergence Theorem, Cauchy's criterion, Weierstrass M-test,
Fundamental Theorem of Calculus, Euler's theorem, Fundamental Theorem of
Arithmetic, First Isomorphism Theorem, Sylow's First Theorem, Green's
theorem, Divergence theorem, Spectral theorem, SVD existence, Abel's
theorem, Newton-Raphson convergence, Simpson's rule error, Baire Category
Theorem, Cantor's Intersection Theorem, and more.
```
State and prove Bayes' theorem
State and prove the Rank-Nullity theorem
State and prove Sylow's first theorem
```

### ⚠️ Honest limits on advanced topics

1. **Proof questions only work for theorems in the curated library** (see
   `core/proof_library.py` for the full list). Asking to "prove A5 is
   simple" or any theorem not in that list gets an honest "not available"
   message — the system will never fabricate a proof for something it
   doesn't have a verified answer for.
2. **Full Simplex method tableaus, Sylow-application word problems,
   group-classification proofs, and similarly open-ended graduate proofs**
   are not yet supported — these require either expanding the proof
   library with more named results, or genuine LLM-based reasoning (with
   the accuracy trade-offs that come with it).
3. Matrix input must use bracket notation: `[[1,2],[3,4]]`.


`core/math_solver.py` mein:
1. `detect_problem_type()` mein ek naya keyword-check add karein
2. Ek naya `solve_xxx(question)` function likhein jo `MathResult` return kare
3. `solve_math_problem()` mein us naye type ko route karein
