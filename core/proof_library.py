"""
Proof Library — MathVision AI
================================
"State and prove [named theorem]" questions are different from
computations: the correct proof of a well-known, fixed theorem (like
Cayley-Hamilton, Bayes' theorem, Rank-Nullity) doesn't change — it's not
something to "compute", it's a fixed piece of mathematical knowledge. So
instead of trying to have a symbolic engine "generate" a proof (which
would risk subtle errors), this module is a curated LOOKUP of standard,
textbook-correct proofs for common named theorems, matched by keyword.

Honest scope: this only covers the specific theorems listed below. A
"prove that G is simple" for an arbitrary/novel group, or any proof this
library doesn't recognize, is NOT something this can safely generate —
seeing the code below is a signal for what's covered, not a general
theorem-prover. For anything not in here, the system says so honestly
rather than fabricating a proof.
"""

from __future__ import annotations

PROOFS = {
    "cayley-hamilton": {
        "keywords": ["cayley-hamilton", "cayley hamilton"],
        "statement": "Every square matrix satisfies its own characteristic equation.",
        "proof": (
            "For a 2×2 matrix A with characteristic polynomial p(λ) = λ² - tr(A)λ + det(A), "
            "we show p(A) = A² - tr(A)A + det(A)I = 0.\n"
            "Let A = [[a,b],[c,d]]. Then tr(A) = a+d, det(A) = ad-bc.\n"
            "A² = [[a²+bc, ab+bd],[ca+dc, cb+d²]].\n"
            "A² - (a+d)A + (ad-bc)I:\n"
            "  (1,1) entry: a²+bc - (a+d)a + (ad-bc) = a²+bc-a²-ad+ad-bc = 0\n"
            "  (2,2) entry: cb+d² - (a+d)d + (ad-bc) = cb+d²-ad-d²+ad-bc = 0\n"
            "  Off-diagonal entries similarly vanish.\n"
            "Hence A² - tr(A)A + det(A)I = 0, i.e. A satisfies its own characteristic equation. "
            "(The general n×n proof uses the adjugate matrix identity adj(A)(λI-A) = det(λI-A)I "
            "and compares coefficients, but the 2×2 case above illustrates the core idea directly.)"
        ),
    },
    "rank-nullity": {
        "keywords": ["rank-nullity", "rank nullity"],
        "statement": "For a linear map T: V → W with V finite-dimensional, dim(V) = rank(T) + nullity(T).",
        "proof": (
            "Let dim(V) = n and let {v1,...,vk} be a basis for ker(T), so nullity(T) = k.\n"
            "Extend this to a basis {v1,...,vk,vk+1,...,vn} of V.\n"
            "Claim: {T(vk+1),...,T(vn)} is a basis for the image of T.\n"
            "Spanning: any T(v) for v in V is a linear combination of T(v1),...,T(vn), but "
            "T(v1)=...=T(vk)=0, so T(v) is a combination of T(vk+1),...,T(vn).\n"
            "Independence: suppose c(k+1)T(vk+1)+...+cnT(vn) = 0. Then T(c(k+1)v(k+1)+...+cnvn) = 0, "
            "so this vector is in ker(T), meaning it's a combination of v1,...,vk. But the full set "
            "{v1,...,vn} is linearly independent, forcing all the c_i = 0.\n"
            "So {T(vk+1),...,T(vn)} is a basis for im(T), giving rank(T) = n-k.\n"
            "Therefore dim(V) = n = k + (n-k) = nullity(T) + rank(T)."
        ),
    },
    "bayes": {
        "keywords": ["bayes"],
        "statement": "P(A|B) = P(B|A)P(A) / P(B), for events A, B with P(B) > 0.",
        "proof": (
            "By the definition of conditional probability: P(A|B) = P(A∩B)/P(B) and P(B|A) = P(A∩B)/P(A).\n"
            "From the second equation: P(A∩B) = P(B|A)P(A).\n"
            "Substituting into the first: P(A|B) = P(B|A)P(A) / P(B).\n\n"
            "Example (medical testing): Let A = 'has disease' (prior P(A)=0.01), B = 'tests positive', "
            "with P(B|A)=0.95 (sensitivity) and P(B|not A)=0.05 (false positive rate).\n"
            "P(B) = P(B|A)P(A) + P(B|not A)P(not A) = 0.95×0.01 + 0.05×0.99 = 0.0095+0.0495 = 0.059.\n"
            "P(A|B) = 0.0095/0.059 ≈ 0.161 — only about 16%, even with a 95%-accurate test, because "
            "the disease is rare. This is the classic 'base rate neglect' illustration."
        ),
    },
    "chebyshev": {
        "keywords": ["chebyshev"],
        "statement": "For a random variable X with mean μ and variance σ², P(|X-μ| ≥ k) ≤ σ²/k² for any k > 0.",
        "proof": (
            "For continuous X with density f: σ² = E[(X-μ)²] = ∫(x-μ)²f(x)dx "
            "≥ ∫_{|x-μ|≥k} (x-μ)²f(x)dx ≥ ∫_{|x-μ|≥k} k²f(x)dx = k²P(|X-μ|≥k).\n"
            "Dividing both sides by k² gives P(|X-μ|≥k) ≤ σ²/k².\n"
            "Tightness: consider X taking values μ-k, μ, μ+k with probabilities p/2, 1-p, p/2 "
            "respectively (variance = pk²). Then P(|X-μ|≥k) = p = σ²/k² exactly, so the bound "
            "cannot be improved in general without more information about the distribution."
        ),
    },
    "monotone convergence": {
        "keywords": ["monotone convergence theorem"],
        "statement": "A monotone (increasing or decreasing) sequence of real numbers that is bounded converges.",
        "proof": (
            "Let (a_n) be increasing and bounded above. By the completeness axiom, "
            "S = sup{a_n : n ∈ ℕ} exists and is finite.\n"
            "Claim: a_n → S. Given ε>0, since S is the least upper bound, S-ε is not an upper bound, "
            "so there exists N with a_N > S-ε. Since (a_n) is increasing, for all n≥N, "
            "a_N ≤ a_n ≤ S (the last inequality since S is an upper bound).\n"
            "So for n≥N: S-ε < a_n ≤ S, i.e. |a_n - S| < ε. Hence a_n → S.\n"
            "(The decreasing case is symmetric, using the infimum.)\n\n"
            "Counterexample without boundedness: a_n = n is increasing but unbounded and diverges — "
            "so the boundedness hypothesis cannot be dropped."
        ),
    },
    "cauchy criterion": {
        "keywords": ["cauchy's general principle", "cauchy criterion", "cauchy's criterion"],
        "statement": "A sequence of real numbers converges if and only if it is a Cauchy sequence.",
        "proof": (
            "(⇒) If a_n → L, given ε>0 choose N so |a_n-L|<ε/2 for n≥N. Then for m,n≥N: "
            "|a_n-a_m| ≤ |a_n-L|+|L-a_m| < ε/2+ε/2 = ε. So (a_n) is Cauchy.\n"
            "(⇐) If (a_n) is Cauchy, it is bounded (take ε=1, all terms beyond some N lie within "
            "1 of a_N, and there are finitely many terms before that). By Bolzano-Weierstrass, "
            "it has a convergent subsequence a_{n_k} → L. Given ε>0, choose N so |a_n-a_m|<ε/2 for "
            "n,m≥N, and choose n_k≥N with |a_{n_k}-L|<ε/2. Then for n≥N: "
            "|a_n-L| ≤ |a_n-a_{n_k}|+|a_{n_k}-L| < ε/2+ε/2 = ε. So a_n → L.\n"
            "This equivalence relies on the completeness of ℝ (it fails in ℚ)."
        ),
    },
    "weierstrass m-test": {
        "keywords": ["weierstrass m-test", "weierstrass m test"],
        "statement": "If |f_n(x)| ≤ M_n for all x in a set S with ΣM_n convergent, then Σf_n converges uniformly on S.",
        "proof": (
            "Let S_N(x) = Σ_{n=1}^N f_n(x). For N > M: "
            "|S_N(x)-S_M(x)| = |Σ_{n=M+1}^N f_n(x)| ≤ Σ_{n=M+1}^N |f_n(x)| ≤ Σ_{n=M+1}^N M_n.\n"
            "Since ΣM_n converges, its partial sums are Cauchy, so the right side → 0 as M,N→∞, "
            "independent of x. Hence (S_N) is uniformly Cauchy, so it converges uniformly to some "
            "function f on S (uniform limit of a uniformly Cauchy sequence of functions exists by "
            "completeness of ℝ applied pointwise, plus the uniform Cauchy estimate transferring to f).\n\n"
            "Example: Σ cos(nx)/n² has |cos(nx)/n²| ≤ 1/n², and Σ1/n² converges (p-series, p=2>1), "
            "so the series converges uniformly on all of ℝ by the M-test."
        ),
    },
    "fundamental theorem of calculus": {
        "keywords": ["fundamental theorem of calculus"],
        "statement": "Part 1: If f is continuous on [a,b] and F(x)=∫ₐˣf(t)dt, then F'(x)=f(x). "
                      "Part 2: If F'=f on [a,b], then ∫ₐᵇf(x)dx = F(b)-F(a).",
        "proof": (
            "Part 1: F(x+h)-F(x) = ∫ₓ^(x+h) f(t)dt. By the Mean Value Theorem for integrals, this "
            "equals h·f(c) for some c between x and x+h. So [F(x+h)-F(x)]/h = f(c). As h→0, c→x, "
            "and by continuity of f, f(c)→f(x). So F'(x) = lim[F(x+h)-F(x)]/h = f(x).\n\n"
            "Part 2: Since F' = f = G' (where G(x)=∫ₐˣf(t)dt from Part 1), F-G has zero derivative "
            "on [a,b], so F-G is constant (by the Mean Value Theorem). "
            "F(x)-G(x) = F(a)-G(a) = F(a)-0 = F(a). At x=b: F(b)-G(b)=F(a), so G(b) = F(b)-F(a), "
            "i.e. ∫ₐᵇf(x)dx = F(b)-F(a)."
        ),
    },
    "euler's theorem": {
        "keywords": ["euler's theorem", "eulers theorem"],
        "statement": "If gcd(a,n)=1, then a^φ(n) ≡ 1 (mod n).",
        "proof": (
            "Let {r1,...,r_φ(n)} be a reduced residue system mod n (the φ(n) integers in [1,n] "
            "coprime to n). Since gcd(a,n)=1, the map x ↦ ax mod n permutes this set: each ar_i mod n "
            "is still coprime to n, and the map is injective (if ar_i≡ar_j mod n then r_i≡r_j mod n "
            "since a is invertible mod n).\n"
            "So {ar_1 mod n,...,ar_φ(n) mod n} = {r_1,...,r_φ(n)} as sets (just reordered).\n"
            "Taking the product of both sides: a^φ(n) · (r_1r_2...r_φ(n)) ≡ r_1r_2...r_φ(n) (mod n).\n"
            "Since each r_i is coprime to n, their product is too, so it's invertible mod n — "
            "cancel it from both sides: a^φ(n) ≡ 1 (mod n).\n\n"
            "Fermat's little theorem is the special case n=p prime, where φ(p)=p-1: "
            "a^(p-1) ≡ 1 (mod p) for gcd(a,p)=1."
        ),
    },
    "fundamental theorem of arithmetic": {
        "keywords": ["fundamental theorem of arithmetic"],
        "statement": "Every integer n>1 can be written as a product of primes, uniquely up to order.",
        "proof": (
            "Existence: by strong induction. n=2 is prime. If n>2, either n is prime (done), or "
            "n=ab with 1<a,b<n, and by induction both a,b are products of primes, so n is too.\n\n"
            "Uniqueness: suppose n = p1p2...pr = q1q2...qs are two prime factorizations. "
            "Since p1 | q1q2...qs and p1 is prime, Euclid's lemma gives p1 | q_i for some i, "
            "and since q_i is prime, p1 = q_i. Cancel p1 from both sides and repeat by induction "
            "on the (now shorter) products. This forces r=s and the primes to match up "
            "(after reordering), proving uniqueness.\n"
            "(Euclid's lemma itself — if p|ab then p|a or p|b for prime p — follows from Bezout's "
            "identity: if p∤a then gcd(p,a)=1, so 1=px+ay for some integers x,y; multiply by b: "
            "b=pbx+aby, and since p|ab, p divides both terms on the right, so p|b.)"
        ),
    },
    "first isomorphism theorem": {
        "keywords": ["first isomorphism theorem"],
        "statement": "If φ: G → H is a group homomorphism, then G/ker(φ) ≅ im(φ).",
        "proof": (
            "Let K = ker(φ). Define ψ: G/K → im(φ) by ψ(gK) = φ(g).\n"
            "Well-defined: if gK = g'K then g'=gk for some k∈K, so φ(g')=φ(g)φ(k)=φ(g)·e=φ(g).\n"
            "Homomorphism: ψ(gK · g'K) = ψ(gg'K) = φ(gg') = φ(g)φ(g') = ψ(gK)ψ(g'K).\n"
            "Injective: if ψ(gK)=e then φ(g)=e, so g∈K, so gK=K is the identity coset.\n"
            "Surjective onto im(φ): any element of im(φ) is φ(g) for some g∈G, which equals ψ(gK).\n"
            "So ψ is a bijective homomorphism, i.e. an isomorphism: G/K ≅ im(φ).\n\n"
            "Example: φ: ℤ → ℤ_n by φ(k) = k mod n has ker(φ) = nℤ, so ℤ/nℤ ≅ ℤ_n."
        ),
    },
    "sylow first theorem": {
        "keywords": ["sylow's first theorem", "sylow first theorem", "sylow theorem"],
        "statement": "If |G| = p^a·m with p prime and gcd(p,m)=1, then G has a subgroup of order p^a "
                      "(a Sylow p-subgroup).",
        "proof": (
            "(Standard proof sketch via group actions.) Let G act on the set X of all p^a-element "
            "subsets of G by left multiplication. |X| = C(p^a·m, p^a), and one shows via a careful "
            "count (using the fact that p^a is exactly the highest power of p dividing |X|, provable "
            "with Kummer's theorem on binomial coefficients) that at least one orbit has size not "
            "divisible by p.\n"
            "For a set S in such an orbit, the stabilizer Stab(S) has |G|/|orbit| elements, and this "
            "index calculation forces |Stab(S)| to be divisible by p^a. But Stab(S) acts freely on S "
            "(right multiplication by stabilizer elements permutes S without collision beyond size), "
            "giving |Stab(S)| ≤ |S| = p^a. Combining these, |Stab(S)| = p^a exactly — a Sylow "
            "p-subgroup.\n\n"
            "Example: |G|=12=2²×3. This guarantees a subgroup of order 4 (Sylow 2-subgroup) and a "
            "subgroup of order 3 (Sylow 3-subgroup) exist in G."
        ),
    },
    "green's theorem": {
        "keywords": ["green's theorem", "greens theorem"],
        "statement": "For a positively-oriented simple closed curve C bounding region D: "
                      "∮_C (P dx + Q dy) = ∬_D (∂Q/∂x - ∂P/∂y) dA.",
        "proof": (
            "(Sketch for a simple region D, both x-simple and y-simple.)\n"
            "Show ∮_C P dx = -∬_D ∂P/∂y dA: write D = {(x,y): a≤x≤b, g1(x)≤y≤g2(x)}. Then "
            "∬_D ∂P/∂y dA = ∫ₐᵇ[P(x,g2(x))-P(x,g1(x))]dx. The boundary C consists of the bottom "
            "curve y=g1(x) (traversed left-to-right) and top curve y=g2(x) (traversed right-to-left), "
            "so ∮_C P dx = ∫ₐᵇP(x,g1(x))dx - ∫ₐᵇP(x,g2(x))dx = -∬_D ∂P/∂y dA. ✓\n"
            "Symmetrically, using y-simplicity: ∮_C Q dy = ∬_D ∂Q/∂x dA.\n"
            "Adding: ∮_C(P dx+Q dy) = ∬_D(∂Q/∂x - ∂P/∂y)dA.\n\n"
            "Application (area of ellipse): with P=-y/2, Q=x/2, Green's theorem gives "
            "Area = ∮(x dy - y dx)/2. Parametrize the ellipse x=a cosθ, y=b sinθ: "
            "Area = (1/2)∫₀^{2π}(ab cos²θ + ab sin²θ)dθ = (1/2)(ab)(2π) = πab."
        ),
    },
    "divergence theorem": {
        "keywords": ["divergence theorem", "gauss's theorem", "gauss divergence"],
        "statement": "For a vector field F and solid region V with boundary surface S: "
                      "∬_S F·n̂ dS = ∭_V ∇·F dV.",
        "proof": (
            "(Sketch, component by component.) It suffices to show ∬_S F₃k̂·n̂ dS = ∭_V ∂F₃/∂z dV "
            "for a z-simple region V (between z=g1(x,y) below and z=g2(x,y) above), and symmetrically "
            "for the x- and y-components; summing gives the full result.\n"
            "∭_V ∂F₃/∂z dV = ∬_D [F₃(x,y,g2(x,y)) - F₃(x,y,g1(x,y))] dA (integrating the innermost "
            "z-integral by the Fundamental Theorem of Calculus).\n"
            "On the top surface z=g2, the outward normal has positive z-component, contributing "
            "∬_D F₃(x,y,g2)dA to the flux; on the bottom z=g1, the outward normal has negative "
            "z-component, contributing -∬_D F₃(x,y,g1)dA. The flux through any vertical side "
            "surfaces contributes zero k̂-component. Summing matches the volume integral exactly."
        ),
    },
    "spectral theorem": {
        "keywords": ["spectral theorem"],
        "statement": "Every self-adjoint (real symmetric or complex Hermitian) operator T on a "
                      "finite-dimensional inner product space has an orthonormal basis of eigenvectors.",
        "proof": (
            "By induction on dimension n. Base case n=1 is trivial.\n"
            "Since T is self-adjoint, its characteristic polynomial has at least one real root "
            "(eigenvalues of self-adjoint operators are always real: if Tv=λv, then "
            "λ⟨v,v⟩=⟨Tv,v⟩=⟨v,Tv⟩=λ̄⟨v,v⟩, forcing λ=λ̄, i.e. λ real).\n"
            "Let v1 be a unit eigenvector for eigenvalue λ1. Let W = {v1}^⊥ (orthogonal complement), "
            "of dimension n-1. Claim T maps W to W: for w∈W, ⟨Tw,v1⟩=⟨w,Tv1⟩=λ1⟨w,v1⟩=0, so Tw∈W.\n"
            "So T restricted to W is a self-adjoint operator on an (n-1)-dimensional space. By the "
            "inductive hypothesis, W has an orthonormal eigenbasis {v2,...,vn} for T|_W.\n"
            "Then {v1,v2,...,vn} is an orthonormal eigenbasis for T on the whole space."
        ),
    },
    "svd": {
        "keywords": ["singular value decomposition", "every matrix has a singular value"],
        "statement": "Every m×n matrix A can be written as A = UΣVᵀ, with U, V orthogonal and Σ diagonal "
                      "with non-negative entries (the singular values).",
        "proof": (
            "AᵀA is symmetric positive semi-definite (⟨AᵀAx,x⟩=⟨Ax,Ax⟩=‖Ax‖²≥0), so by the Spectral "
            "Theorem it has an orthonormal eigenbasis v1,...,vn with eigenvalues λ1≥...≥λn≥0. "
            "Define singular values σ_i = √λ_i.\n"
            "For σ_i>0, define u_i = Av_i/σ_i. These are orthonormal: "
            "⟨u_i,u_j⟩ = ⟨Av_i,Av_j⟩/(σ_iσ_j) = ⟨AᵀAv_i,v_j⟩/(σ_iσ_j) = σ_i²⟨v_i,v_j⟩/(σ_iσ_j) = "
            "0 if i≠j, 1 if i=j.\n"
            "Extend {u_i} to a full orthonormal basis of the codomain if needed (using vectors "
            "orthogonal to all Av_i, which exist since im(A) has dimension = rank(A) = number of "
            "nonzero σ_i).\n"
            "Let U = [u1...um], V=[v1...vn], Σ = diag(σ1,...). Then AV = UΣ (check column by "
            "column: Av_i = σ_iu_i for σ_i>0, and Av_i=0=σ_iu_i when σ_i=0). "
            "Since V is orthogonal, A = UΣVᵀ.\n\n"
            "Geometric meaning: the singular values measure how much A stretches space along "
            "each of the orthogonal directions v_i, mapping them to orthogonal directions u_i."
        ),
    },
    "abel's theorem": {
        "keywords": ["abel's theorem", "abels theorem"],
        "statement": "If a power series Σaₙxⁿ has radius of convergence R and converges at x=R, "
                      "then its sum function is continuous from the left at x=R, i.e. "
                      "lim(x→R⁻) f(x) = Σaₙrⁿ.",
        "proof": (
            "(Sketch via Abel summation.) WLOG R=1. Let s_n = a0+a1+...+an and s=lim s_n "
            "(given to exist, since Σaₙ converges at x=1). For 0<x<1: "
            "f(x) = Σaₙxⁿ = (1-x)Σsₙxⁿ (Abel summation by parts, using aₙ=sₙ-s_{n-1}).\n"
            "Since (1-x)Σxⁿ = 1, we get f(x)-s = (1-x)Σ(sₙ-s)xⁿ.\n"
            "Given ε>0, choose N so |sₙ-s|<ε for n>N. Split the sum at N: the tail contributes "
            "at most (1-x)·ε·Σ_{n>N}xⁿ ≤ ε, while the first N+1 terms are a fixed polynomial in x "
            "multiplied by (1-x), which →0 as x→1⁻. So limsup|f(x)-s| ≤ ε for every ε>0, giving "
            "f(x)→s as x→1⁻.\n\n"
            "Application: Σ(-1)^{n+1}/n = 1-1/2+1/3-... converges (alternating series test) to "
            "ln2 by Abel's theorem applied to the known series f(x)=ln(1+x)=Σ(-1)^{n+1}xⁿ/n at x=1."
        ),
    },
    "newton-raphson convergence": {
        "keywords": ["newton-raphson", "quadratic convergence"],
        "statement": "Near a simple root r of f (f(r)=0, f'(r)≠0), Newton-Raphson iteration "
                      "x_{n+1}=x_n-f(x_n)/f'(x_n) converges quadratically.",
        "proof": (
            "By Taylor's theorem: 0 = f(r) = f(x_n) + f'(x_n)(r-x_n) + f''(ξ)(r-x_n)²/2 for some ξ "
            "between x_n and r.\n"
            "Divide by f'(x_n): 0 = f(x_n)/f'(x_n) + (r-x_n) + [f''(ξ)/(2f'(x_n))](r-x_n)².\n"
            "Rearranging: r - x_n + f(x_n)/f'(x_n) = -[f''(ξ)/(2f'(x_n))](r-x_n)².\n"
            "The left side is r - x_{n+1} (from the iteration formula). So:\n"
            "  r - x_{n+1} = -[f''(ξ)/(2f'(x_n))](r-x_n)²\n"
            "Taking absolute values: |e_{n+1}| = |f''(ξ)/(2f'(x_n))| · e_n², where e_n=r-x_n. "
            "This shows the error at step n+1 is proportional to the SQUARE of the error at step n "
            "— quadratic convergence — provided f'(x_n) stays bounded away from 0 near the root."
        ),
    },
    "simpson's rule error": {
        "keywords": ["simpson's 1/3", "simpson rule error", "simpson's rule"],
        "statement": "Simpson's 1/3 rule is exact for polynomials up to degree 3, with error "
                      "-(b-a)⁵f⁽⁴⁾(ξ)/2880 for smooth f.",
        "proof": (
            "Exactness for cubics: Simpson's rule approximates ∫ₐᵇf dx by fitting a quadratic "
            "through (a,f(a)), (m,f(m)), (b,f(b)) where m=(a+b)/2, giving "
            "(b-a)/6 · [f(a)+4f(m)+f(b)].\n"
            "For f(x)=1,x,x²,x³ (a basis for cubics), direct computation shows the formula "
            "matches ∫ₐᵇf dx exactly in each case (verify by symmetry about the midpoint for odd "
            "powers, and direct calculation for even powers) — and by linearity, exactness "
            "extends to every cubic.\n"
            "Error term: since Simpson's rule is exact for cubics but not quartics, the error "
            "for f is governed by f⁽⁴⁾. A careful derivation (via the Peano kernel or by "
            "constructing an auxiliary function and applying Rolle's theorem four times) gives "
            "the exact error -(b-a)⁵f⁽⁴⁾(ξ)/2880 for some ξ∈(a,b), showing why Simpson's rule "
            "is remarkably accurate even for smooth non-polynomial functions."
        ),
    },
    "baire category": {
        "keywords": ["baire category theorem"],
        "statement": "A complete metric space cannot be written as a countable union of nowhere "
                      "dense sets.",
        "proof": (
            "Suppose X = ∪Aₙ with each Aₙ nowhere dense (closure has empty interior). We construct "
            "a Cauchy sequence avoiding all Aₙ, giving a point not in any Aₙ — a contradiction.\n"
            "Since A1's closure has empty interior, X\\cl(A1) is open and nonempty, so pick a closed "
            "ball B1 ⊂ X\\cl(A1) with radius <1.\n"
            "Since A2's closure has empty interior, the interior of B1 is not contained in cl(A2), "
            "so pick a closed ball B2 ⊂ B1\\cl(A2) with radius <1/2.\n"
            "Continue inductively: Bₙ ⊂ B_{n-1}\\cl(Aₙ) with radius <1/n.\n"
            "The centers of Bₙ form a Cauchy sequence (nested balls with radius→0), which converges "
            "(by completeness) to some point x in every Bₙ (nested closed sets). "
            "Then x ∉ Aₙ for every n (since Bₙ∩Aₙ=∅), so x ∉ ∪Aₙ = X — contradiction, since x∈X.\n\n"
            "Application: ℝ = ∪{single points} would need uncountably many nowhere-dense sets — "
            "consistent, since a countable union of points (each nowhere dense) cannot fill ℝ, "
            "as this theorem predicts, and indeed ℚ (countable) is not all of ℝ."
        ),
    },
    "cantor intersection": {
        "keywords": ["cantor intersection", "cantor's intersection"],
        "statement": "In a complete metric space, a nested sequence of nonempty closed sets with "
                      "diameters → 0 has intersection exactly one point.",
        "proof": (
            "Let F1⊇F2⊇... be nonempty closed sets with diam(Fₙ)→0. Pick xₙ∈Fₙ for each n.\n"
            "For m,n≥N: both xₘ,xₙ∈F_N (by nesting), so d(xₘ,xₙ)≤diam(F_N)→0 as N→∞. So (xₙ) is "
            "Cauchy, and by completeness, xₙ→x for some x.\n"
            "For each fixed N, the tail (xₙ)_{n≥N} lies in the closed set F_N, so its limit x∈F_N "
            "(closed sets contain limits of sequences within them). This holds for every N, so "
            "x∈∩Fₙ.\n"
            "Uniqueness: if x,y∈∩Fₙ, then d(x,y)≤diam(Fₙ)→0, forcing d(x,y)=0, i.e. x=y."
        ),
    },
}


def find_proof(question: str) -> dict | None:
    """Returns the matching proof entry, or None if this doesn't match any
    theorem in the library (caller should give an honest 'not available'
    message rather than attempting to generate something)."""
    q = question.lower()
    for entry in PROOFS.values():
        if any(kw in q for kw in entry["keywords"]):
            return entry
    return None


def format_proof_answer(entry: dict) -> str:
    return f"Statement: {entry['statement']}\n\nProof:\n{entry['proof']}"
