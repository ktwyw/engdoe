# Theory notes

What each module rests on, what the validation suite checks, and where to read more.

## Two-level factorials and fractions (`factorial`, `fractional`, `screening`)

A 2ᵏ design in ±1 coding has an orthogonal model matrix (X′X = N·I), so every effect - the difference
between the mean response at + and at − - is estimated from all N runs with variance 4σ²/N, independently of
every other effect; Yates' algorithm computes all contrasts in k passes, and the regression coefficients are
half the effects. Without replication there is no error estimate; effect sparsity (Box and Meyer 1986) lets
the small effects play that role, formalised by Lenth's pseudo standard error (1989). A fraction 2ᵏ⁻ᵖ sets p
factors equal to interactions of the others; the products of the generators form the defining relation, and
multiplying any effect by its words gives the aliases. Resolution is the length of the shortest word;
minimum aberration (Fries and Hunter 1980) compares designs of the same resolution by their word-length
patterns. Folding over (reversing all signs, or one factor's) de-aliases main effects or one factor's
interactions. Plackett-Burman designs (1946) are Hadamard matrices with partial aliasing (every two-factor
interaction biases every main effect by ±1/3 in 12 runs); definitive screening designs (Jones and Nachtsheim
2011) fold a conference matrix so that main effects are orthogonal to each other, to all two-factor
interactions and to quadratic effects. *Box, Hunter & Hunter, Statistics for Experimenters (2005);
Montgomery, Design and Analysis of Experiments (2017); Wu & Hamada, Experiments (2009).*

## Blocking and ANOVA (`blocking`, `anova`, `power`)

Blocking removes a known nuisance variation from the error; in factorials it confounds the block effect with
chosen interactions (and their generalised interactions). Randomised complete blocks, Latin squares (two
nuisance factors), Graeco-Latin squares (three) and balanced incomplete blocks (λ, the number of times each
pair co-occurs) are the classical structures. Expected mean squares decide the denominator of each F test:
with random factors a main effect is tested against its interaction with the other random factor, and the
variance components follow by the method of moments (equal to REML for balanced data). Split plots have two
sizes of experimental unit and two error strata, the whole-plot factor being tested against the whole-plot
error. Multiple comparisons control the family-wise error: Tukey's HSD uses the studentized range,
Dunnett's procedure the joint distribution of correlated t statistics, Bonferroni a union bound; planned
contrasts need no correction. Power follows from the noncentral t (a single effect) and noncentral F (the
ANOVA), with the operating-characteristic curves of the textbooks. *Montgomery (2017), chapters 3-5, 7;
Hinkelmann & Kempthorne, Design and Analysis of Experiments.*

## Response surfaces, optimal and mixture designs (`rsm`, `optimal`, `mixture`, `sequential`)

A first-order model's gradient gives the path of steepest ascent; centre points test its adequacy through
the curvature contrast. Near an optimum the second-order model y = b₀ + x′b + x′Bx is fitted on a central
composite (Box and Wilson 1951) or Box-Behnken (1960) design; rotatability (equal prediction variance on
spheres) requires α = n_F^{1/4} and Σx⁴ = 3Σx²y². Canonical analysis locates the stationary point −B⁻¹b/2 and
classifies it by the eigenvalues of B; ridge analysis (Hoerl 1959) finds the constrained optimum on each
sphere through the Lagrange condition (B − μI)x = −b/2. Optimal designs maximise a function of the
information matrix - the determinant (D), the trace of its inverse (A), the average (I) or maximum (G)
prediction variance - by coordinate exchange (Meyer and Nachtsheim 1995); the equivalence theorem (Kiefer and
Wolfowitz 1960) links D and G, and the classical designs reappear as the optima for their models and
regions. Mixture experiments live on the simplex: Scheffé's canonical polynomials drop the intercept, the
simplex-lattice and centroid designs cover it, and bounds are handled by extreme vertices (McLean and
Anderson 1966) and pseudo-components; Cox's direction defines the trace plots. *Box & Draper, Response
Surfaces, Mixtures, and Ridge Analyses (2007); Myers, Montgomery & Anderson-Cook, Response Surface
Methodology (2016); Atkinson, Donev & Tobias, Optimum Experimental Designs (2007); Cornell, Experiments with
Mixtures (2002).*

## Robust design and computer experiments (`robustdesign`, `spacefilling`, `analysis`)

Taguchi's robust parameter design varies noise factors deliberately (crossed inner and outer arrays) and
summarises each control setting by a signal-to-noise ratio; the response-model alternative (Welch et al.
1990; Shoemaker, Tsui and Wu 1991) fits control × noise interactions in a single combined array and computes
the transmitted variance Σ(∂y/∂z_j)²σ²_j directly - cheaper and more informative. Computer experiments have no
noise, so designs fill the input space: Latin hypercubes (McKay, Beckman and Conover 1979) stratify every
coordinate, maximin exchange spreads them, and Sobol and Halton sequences fill the cube progressively with
discrepancy falling like (log n)ᵏ/n. Model selection for designed experiments respects effect hierarchy and
heredity (Hamada and Wu 1992); for unreplicated two-level designs Mallows' Cp with σ from Lenth's PSE is the
workable criterion, since AIC and BIC collapse when the saturated model fits exactly. *Wu & Hamada (2009);
Santner, Williams & Notz, The Design and Analysis of Computer Experiments (2018); Fang, Li & Sudjianto,
Design and Modeling for Computer Experiments (2006).*
