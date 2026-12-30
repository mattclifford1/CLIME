# CLIME — state of the research

Written 2026-08-07 by reconstructing the repo, the notebook outputs and the Overleaf
projects. Last code commit was **2024-06-06**; the work has been dormant since.

---

## 1. Where the project stands

Three threads, in order of maturity:

| Thread | Status | Overleaf | Code |
|---|---|---|---|
| **CIKM'23 — location-agnostic surrogates** | Published, DOI `10.1145/3583780.3615284` | `~/Repos/clime/papers/CIKM-2023-camera-ready` | complete, figures reproducible |
| **Logit-LIME** | Sketch (~1 page) + first real results, see §4 | `~/Repos/clime/papers/Logit-LIME` | implemented, working, operating regime now characterised |
| **aLIMEgn / aLIMEgnment** | Framing corrected, 8 predictions run, see §5 | `~/Repos/clime/papers/aLIMEgn` | `experiments/alimegn/`, 4 sweeps, 500 configurations |
| **CIKM'23 extended** | Complete (10 seeds, 0 failed jobs), written up, see §5a | `~/Repos/clime/papers/CIKM-2023-extra-datasets` | `experiments/cikm_extended/` |

`~/Repos/clime/papers/` is **empty** — that clone has no content. The paper you're
thinking of is `CIKM-2023-camera-ready`. `pre-cut-CIKM-2023-camera-ready` is *not* a
longer version: diffing the two shows only formatting, ORCIDs, copyright block and
light copy-editing. Two substantive things did change:

- pre-cut said the surrogate used *"ridge regression with lasso regularisation to
  enforce sparsity"*; camera-ready correctly says just **ridge regression**. The code
  agrees with camera-ready (`BLIMEY.py` uses `sklearn.linear_model.Ridge`, with a
  commented-out `Lasso` alternative).
- pre-cut noted that the query-point line *"remains linear in the first two principal
  components since PCA is a linear transformation"* — cut for space, worth restoring if
  the work is ever extended, because it justifies the 2D visualisation.

There is no unpublished material sitting in the pre-cut draft. If you want a longer
paper you are writing new content, not restoring cut content.

---

## 2. The setup

One configurable pipeline, one `opts` dict, string-keyed registries for every stage
(see `CLAUDE.md` for the mechanics). The scientific object of study is the gap between
two distributions:

- **X_s** — the data the surrogate is *trained* on: Gaussian samples drawn around the
  query point `q`, labelled by the black box `f(X_s)`, weighted by an exponential
  distance kernel `w_x`.
- **X_test** — the data the surrogate is *evaluated* on: the real test set, which
  follows the distribution `f` was trained on.

Standard LIME implicitly assumes these agree locally. The project's claim is that they
systematically don't, and that where they disagree is predictable from where `q` sits on
the decision surface.

The pipeline makes the mismatch controllable from both ends:

- `evaluation points` chooses **where** explainers are built — `between_class_means` (a
  line crossing the boundary, used for all paper figures), `grid` (a 20×20 PCA grid,
  400 explainers, added Dec 2023), `class_means`, `data_limits`, `all_test_points`.
- `evaluation data` chooses **what they are scored against** — `test data` (the paper's
  setting, the mismatched one) or `sample locally` (Gaussian samples around `q`, i.e.
  scoring the surrogate on its own training distribution).

That second switch is the experimental knob that makes the mismatch visible. It was
added late and has barely been used.

---

## 3. Published findings (CIKM'23)

**Finding 1 — fidelity depends on query-point location, and the dependence is
systematic.** Walking `q` along the line between class means, local fidelity of standard
LIME is high near the decision boundary and **degrades as `q` moves away from the
boundary into low-density regions of `X_test`** — specifically where `f` predicts one
class but nearby high-density test data belongs to the other. On Breast Cancer the drop
is from ~0.97 to ~0.54 (`experiments/figs/sampling/combined-Breast Cancer.png`).

This is counterintuitive in a way worth keeping in the pitch: those are exactly the
high-confidence regions where a user would *most* trust the explanation.

**Finding 2 — the cause is a train/eval distribution mismatch, not a modelling failure.**
Away from the boundary, `f(X_s)` is heavily class-imbalanced (nearly everything is
predicted as `q`'s class), while `X_test` in the same locality is not. The surrogate
optimises the wrong thing.

**Finding 3 — class-balanced sample weights recover most of the loss.** Replacing `w_x`
with `w_xc = w_x · w_c` where `w_c ∝ 1/n_c` over `f(X_s)` mostly flattens the fidelity
curve. Crucially this needs **no access to `X_test`** — the imbalance in the black box's
own predictions is enough signal to re-align the distributions.

**Finding 4 — when the classes are genuinely far apart, balancing costs nothing.** For
well-separated Gaussians (`μ = ±3`) the opposite class falls outside the locality kernel
entirely, `X_s` and `X_test` already agree, `w_c ≈ 1`, and the two methods coincide.
So the fix is safe to apply by default. This is a stronger result than the paper leans
on and could carry more weight in a longer write-up.

**The magnitude of the drop tracks local test-set density across the boundary.** Breast
Cancer shows the asymmetry clearly: the denser side of the boundary suffers less.

Not-yet-written observations sitting in the repo:

- `pics/random forest on moons showing cost sensitive sampling improves local and normal
  fidelity.png` — the fix helps **global** fidelity too, not only local. Never reported.
- `pics/rf balanced, sampled cost helps but class cost hurts slightly.png` — on a
  *balanced* random forest, sample-based costs (`w_c` from `f(X_s)`) help but
  data-based costs (`w_c` from the black box's training data) **hurt slightly**. This is
  the distinction between `'bLIMEy (cost sensitive sampled)'` and `'bLIMEy (cost
  sensitive class)'` and it is a genuinely interesting negative result: it says the
  useful signal is *local* class imbalance, not *global* class imbalance. `notes.txt`
  flags this as a research idea ("show other cost sensitive trained models where you
  need to do other things for LIME"). It was not followed up until E4 (§5, P7), which
  confirms it across 14 datasets: local `ŷ` class weights help in all four cells of
  {natural, undersampled training data} × {normal, balanced training}, global `y` class
  weights never help by median.

---

## 4. Thread 2 — Logit-LIME

**The argument** (from `Logit-LIME/main.tex`): LIME regresses on the black box's output
*probabilities* with a linear model. A linear model is unbounded, so it can predict
p < 0 or p > 1. It is the wrong hypothesis class for a probability. Train a properly
probabilistic surrogate instead.

**What is implemented.** Two surrogates, both selectable in the pipeline:

- `clime/models/logit_regression.py::logit_ridge` — ridge regression **in logit space**.
  Squashes `p` into `[1e-9, 1-1e-8]`, takes `log(p/(1-p))`, fits ridge, inverts with a
  sigmoid at predict time. Registry keys: `'bLIMEy (logit)'`, `'bLIMEy (logit and
  sample weights)'`.
- `clime/models/logistic_regression.py::logistic_regression` — sklearn logistic
  regression fitted on **rounded** probabilities, i.e. on the black box's hard class
  labels. Registry keys: `'bLIMEy (logistic regression)'`, `'bLIMEy (logistic regression
  and sample weights)'`. This is the "use the classes as input instead of the
  probabilities" variant the tex file suggests.

Supporting evaluation metrics were added at the same time and are the right ones for
this thread: `'Brier score'`, `'Brier score (local)'`, `'log loss'`, `'log loss
(local)'`. Accuracy-style fidelity can't distinguish a well-calibrated surrogate from a
badly-calibrated one that happens to threshold the same way, so these matter.

**Where it got to.** The last commit, `a895667` "logitLIME working" (2024-06-05), fixed
the inverse transform — it had been applying softmax over the wrong axis and stacking
the columns backwards; it now uses a sigmoid with `[1-p, p]` ordering. So the June 2024
state is: *the method finally produces correct probabilities*. The very next thing was a
comparison run, and then work stopped.

**The last run** is still saved in `experiments.ipynb`: Gaussian data (`μ = ±1`,
identity covariance, 200 per class, standardised), random forest (92% test accuracy),
three explainers — normal / cost-sensitive-sampled / logit — 400 grid query points,
**Brier score (local)**, evaluated on **locally sampled data**.

It is inconclusive, and for a mundane reason: all three score ≈ 0.02 while every plot
axis is hard-coded to `[0, 1]`. The bar chart shows three identical stubs and the
heatmaps are three flat purple squares. **The experiment ran; the plotting hid the
result.** Fixing the axis scaling (see §6) and re-running that exact cached config is
the cheapest next step in the whole repo — the numbers may well already separate.

**Known gap (now fixed).** `bLIMEy.get_explanation()` used to raise `IndexError` for the
logit surrogate (§6, B4). Fidelity metrics don't touch it, so the pipeline ran clean, but
feature importances — the actual explanation — could not be extracted. Fixed and tested.

### When is Logit-LIME actually better? (answered 2026-08-07)

Full study: 4 datasets x 7 black boxes x 3 surrogates x 2 metrics, 20 query points each,
run serially. **Written up as a paper in `~/Repos/clime/papers/Logit-LIME/` (10 pages,
compiles clean).** Headline: the June 2024 comparison used a random forest, which is close
to the worst possible choice.

**The decisive check.** If the black box *is* a logistic regression its log-odds are
exactly linear in `x`, so a ridge fit in logit space should recover it while a line fitted
to the sigmoid cannot. It does — by **12 797x** on Gaussian, 287x on Banknote, 17x on
Breast Cancer. The implementation is sound.

**The benefit is a property of the black box, not the explainer.**

| black box family | Logit-LIME better | median Brier ratio |
|---|---|---|
| logistic regression, MLP | **8/8** | **13.7x** |
| SVM, gradient boosting | 8/8 | 1.28x |
| random forest (raw, Platt, isotonic) | 6/12 | 0.93x |

**The predictor.** Fit a locality-weighted linear model to the black box's log-odds and to
its probabilities on the locally sampled points, and take the difference in weighted R².
This "log-odds linearity gap" Δ predicts the benefit: **Spearman ρ = 0.77, p = 2e-06,
n = 28**. Every configuration with Δ > 0.35 is a logistic regression or MLP, and all six
show a benefit (3.6x to 1.3e4). Δ needs only the black box, so it can be computed *before*
choosing a surrogate.

Caveat worth keeping: a large Δ implies a large benefit, but not the converse. Pima
Indian Diabetes + logistic regression has Δ = 0.16 yet a huge measured ratio, because
Logit-LIME recovers that black box essentially exactly (3e-09) and the ratio's denominator
collapses. Δ measures how much *worse* probability space is, not how good logit space can
get.

**Saturation is NOT the mechanism** — the discriminating experiment. Platt-calibrating a
random forest takes saturation from **65.9% to 0.0%** while leaving Δ at ~0.04 and the
benefit at 1.5x (slightly *worse* than uncalibrated). Across the sweep saturation has no
relationship with benefit at all (**ρ = −0.13, p = 0.5**). Platt scaling composes a sigmoid
with the forest's unchanged piecewise-constant score, so `logit p` stays a step function
of `x`. This is the cleanest result in the study.

**Where the benefit lives.** Concentrated in the **transition region near the decision
boundary**, zero in the tails — the opposite of my initial guess. Saturated tails are easy
for both surrogates because the black box is locally flat there; the difficulty is where
the probability surface actually curves.

**Unexpected: the two proper scoring rules disagree, informatively.** The hard-label
variant (`bLIMEy (logistic regression)`, which thresholds the black box's probabilities)
attains the **best local Brier score in 16/28** configurations — more than either other
surrogate, median 24% better. But it is best on **KL in only 9/28**, with a median
divergence **4.2x** the better of the others and a worst case eight orders of magnitude
out. It is *well ranked and badly calibrated*: fitting to hard labels throws away the
black box's uncertainty, squared error forgives confident-and-right, KL punishes
confident-and-wrong without limit. Practical upshot: **report Brier and KL together — a
disagreement between their rankings is a cheap detector of an overconfident surrogate.**

### The pre-registered test (registered 2026-08-07, before running)

Everything above is a *post-hoc* correlation over seven black boxes, which invites the
objection that Δ is a curve fit to the models I happened to try. So before running
anything I wrote `experiments/logit_lime/PREREGISTRATION.md`: black boxes grouped by the
analytic form of their log-odds — a property of each model's *definition*, derivable
without running it — plus four falsifiable statements and an explicit list of what would
falsify the account.

| group | black boxes | log-odds in `x` | predicted |
|---|---|---|---|
| **A** | logistic, **LDA** | exactly linear | largest Δ, largest benefit |
| **B** | **QDA**, **Gaussian NB** | quadratic | clear but inexact benefit |
| **C** | MLP, SVM | smooth, non-polynomial | modest |
| **D** | **decision tree**, RF, **kNN** | piecewise constant | Δ ≈ 0, no benefit |
| **E** | RF + Platt, RF + isotonic | piecewise constant, calibrated | as D |

Bold = never run before the prediction was registered, so their results cannot have
informed the grouping. Gradient boosting was deliberately left unassigned.

Statement 3 is the one carrying real information. The competing intuition — that what
helps is *smoothness* rather than *linearity* — predicts QDA and naive Bayes join group A.
If they had, Δ would be the wrong diagnostic and would need redefining around smoothness.

Scale: 14 datasets × 12 black boxes × 3 surrogates × 2 metrics, run serially, with
sampling seeded per query point (B10). Two further sweeps accompany it: kernel width over
seven scales spanning LIME's default, and five seeds for error bars.

#### Outcome (168/168 configurations, 0 failures)

| group | n | median Δ | median benefit | better |
|---|---|---|---|---|
| **A** linear | 28 | +0.382 | **1384.4×** | 28/28 |
| **B** quadratic | 28 | +0.136 | 0.97× | 11/28 |
| **C** smooth | 28 | +0.066 | 1.16× | 25/28 |
| **D** piecewise constant | 42 | +0.000 | 0.76× | 6/42 |
| **E** calibrated forest | 28 | +0.025 | 1.01× | 14/28 |
| gradient boosting | 14 | +0.082 | 1.07× | 10/14 |

**Three of the four statements confirmed, one refuted.**

1. **LDA lands in group A — CONFIRMED.** Δ = +0.362, benefit 98×. Note Δ only just clears
   the registered threshold of 0.35; the benefit clears its threshold by an order of
   magnitude.
2. **Decision tree and kNN land in group D — CONFIRMED.** Tree Δ = +0.000, benefit 0.79×;
   kNN Δ = −0.051, benefit 0.64×. Both *below* break-even: logit-space fitting actively
   harms piecewise-constant black boxes, which is sharper than the registered "no benefit".
3. **QDA and naive Bayes strictly between A and D — CONFIRMED as registered**, on both Δ
   (+0.136, between +0.382 and +0.000) and benefit (0.97×, between 1394× and 0.76×). But
   read the substance, not the letter: group B's median benefit is *below 1.0*. It passes
   the ordering test while delivering no practical benefit at all. The competing
   smoothness account is still refuted — B is nowhere near A — but "intermediate" here
   means "indistinguishable from no effect".
4. **Ordering A > B > C > D — NOT CONFIRMED.** C (1.16×) overtakes B (0.97×), and far more
   consistently (25/28 vs 11/28). The registered reasoning — that quadratic log-odds are
   "closer to linear" than a smooth non-polynomial — was wrong. In practice a trained MLP
   often learns near-linear log-odds on real data, while QDA's quadratic term is large and
   its probabilities saturate hard.

**What survives.** The binary distinction — *exactly linear* log-odds versus everything
else — is enormous and perfectly consistent (28/28, three orders of magnitude). The graded
ordering among the non-linear families is not supported. Δ still predicts the benefit
across the whole set (Spearman ρ = **+0.735**, p = 3e-29, n = 165), so the continuous
diagnostic works where the discrete taxonomy does not.

**The saturation control got stronger, and changed sign** — but read it carefully.
ρ = **−0.364**, p = 1.2e-06 (was −0.13, p = 0.5 at n = 28). Four pieces of evidence, in
descending order of how much weight they carry:

1. **The Platt manipulation** (the only causal one): holding the model family fixed,
   calibration removes saturation entirely (65% → 0%) while leaving Δ unchanged (+0.043 →
   +0.041) and the benefit unchanged (1.56× → 1.34×, if anything slightly worse).
2. **Counterexamples**: groups C, E and gradient boosting all have ~0% median saturation
   and still show no substantial benefit (1.16×, 1.01×, 1.07×). If saturation were what
   blocked logit-space fitting, these should have benefited.
3. **Δ is not a saturation proxy**: sat vs Δ is ρ = −0.116, p = 0.14 — essentially
   independent. Δ's association with benefit barely moves when saturation is partialled
   out (0.735 → 0.75, i.e. not diminished at all).
4. **The aggregate correlation** is the wrong sign for the saturation account
   (ρ = −0.364, p = 1.2e-06).

**Methodology correction (2026-08-10): which configurations count as degenerate.**
`analyse.degenerate` originally excluded only configurations whose Δ was *NaN*. That is
not enough. When a black box's probabilities differ only in their last bits, R²_p is
finite but the clipped logit target is garbage, giving finite-but-meaningless Δ values —
Ionosphere/Gaussian NB reports −179 on one library stack and −108 on another with an
*identical* advantage of 1.5e11 either way. Both R² are bounded above by 1, so any
|Δ| > 1 means the logit fit was decided by where the probabilities were clipped. Excluding
those as well takes the registered-grid correlation from **ρ = 0.698 to ρ = 0.735**
(n = 165): the pathological points were suppressing it.

An intermediate version of this rule excluded on *saturation* instead, and that was wrong
in an instructive way. A decision tree saturates every sampled point — every leaf value is
exactly 0 or 1 — yet the target still varies across the neighbourhood, so R²_p is well
defined and Δ is a genuine 0.000. Excluding on saturation removed 14 of the 15 decision
tree configurations, i.e. most of the evidence that logit space actively *harms*
piecewise-constant black boxes. Saturation is not degeneracy.

**Do not overclaim point 4 as a mechanism.** Within groups the sign of the
saturation–benefit relationship is inconsistent: A −0.40, B −0.00, C **+0.46**, D +0.19,
E −0.74. The aggregate negative is driven by between-family structure (the saturating
families happen to be the non-benefiting ones), not by saturation acting on the benefit.
The defensible claim is the *negative* one — saturation does not explain which black boxes
benefit — and it rests on 1 and 2, not on the correlation.

**Three degenerate configurations** — Ionosphere|QDA, Ionosphere|Gaussian NB, Direct
Marketing|Gaussian NB — are saturated at 99.5–100%: the black box returns exactly 0 or 1 across
the entire neighbourhood, so the probability target has zero variance and Δ is undefined.
They are excluded from the gap correlation and reported separately, never imputed. A
related artefact affects near-degenerate cases: R²_logit is then set by where probabilities
were clipped, producing values as low as −180, which is why the figures clamp their axes
and report the count clamped.

**Scoring rules still disagree** at scale: by Brier the hard-label variant wins 70/168 vs
logit's 65; by KL logit wins 83/168 vs hard-label's 56. Same pattern as at n = 28.

#### Kernel width sweep (140/140, 0 failures)

The locality kernel width `k = scale * sqrt(D)` sets what "local" means for the surrogate's
training weights *and* for the evaluation metric, so the obvious objection is that the
whole effect is an artefact of LIME's default scale of 0.75. It is not.

| scale | Logistic | LDA | MLP | Random Forest | GBoost |
|---|---|---|---|---|---|
| 0.15 | 8.4 | 3.3 | 4.6 | 0.76 | 1.05 |
| 0.3 | 1890 | 703 | 6.0 | 0.82 | 1.18 |
| 0.5 | **51807** | **28495** | 4.5 | 0.83 | 1.22 |
| 0.75 *(default)* | 6862 | 815 | 3.9 | 0.82 | 1.23 |
| 1.25 | 605 | 77 | 3.7 | 0.81 | 1.23 |
| 2.0 | 320 | 35 | 3.6 | 0.81 | 1.24 |
| 3.0 | 265 | 27 | 3.5 | 0.81 | 1.25 |

**The ranking is stable from scale 0.3 upwards**, over a twentyfold range, so the
conclusions do not depend on `k`. The single exception is the narrowest width: at 0.15 the
linear models collapse to 8.4x (Logistic) and 3.3x (LDA), which puts LDA below the MLP's
4.6x. That is the only order change anywhere in the sweep — an earlier version of this note
claimed there were none.

The magnitude does. Half of the registered expectation held: at very small widths the
advantage collapses (5e4 → 8x for logistic), because a smooth function is approximately
linear in *both* spaces over a small enough neighbourhood. The other half was wrong — I
expected the advantage to keep growing at large widths as the neighbourhood came to span
the whole sigmoid. Instead it peaks near scale 0.5 and declines, presumably because a wide
neighbourhood eventually exceeds the region over which the log-odds are linear at all.

Consequence worth stating: **LIME's default of 0.75 is not a favourable choice for this
effect** — 0.5 gives a larger one. Useful to say explicitly, since it forecloses the
suspicion that the default was chosen to flatter the result.

#### Repeated trials (5 seeds × 5 datasets × 8 black boxes)

Every number above is a single train/test split. Re-running a subset under seeds
42, 1, 2, 3, 4 (a separate process each, because `run_pipeline` caches on the options dict
alone and would otherwise return the previous seed's result):

| model | median | min seed | max seed | benefit sign unstable |
|---|---|---|---|---|
| Logistic | 2945.26 | 451.50 | 12565.14 | 0/5 |
| LDA | 1190.22 | 70.70 | 5343.53 | 0/5 |
| Gaussian NB | 4.79 | 1.57 | 6.40 | 2/5 |
| MLP | 3.67 | 2.91 | 5.03 | 1/5 |
| QDA | 0.99 | 0.98 | 1.10 | 1/5 |
| Random Forest | 0.89 | 0.78 | 1.05 | 2/5 |
| Decision Tree | 0.87 | 0.79 | 0.88 | 1/5 |
| kNN | 0.78 | 0.56 | 0.83 | 1/5 |

**The group A / everything-else split is seed-stable.** Logistic and LDA never once drop
below break-even on any dataset under any seed; every group D model stays below 1 on
median. The across-seed relative spread is 27–53% for group A, but that is on a quantity
spanning four orders of magnitude — on a log scale it is small.

**Near break-even the sign is not stable.** For QDA, random forest, decision tree and kNN
the min-to-max seed range straddles 1.0 on 1–2 of 5 datasets. Any claim of the form "model
X benefits slightly" at ratios of 0.9–1.3 is within seed noise and should not be made.

**A caveat that qualifies statement 4.** On this 5-dataset subset Gaussian NB (4.79x)
*beats* MLP (3.67x) — i.e. B > C, the opposite of the full 14-dataset result. The subset
includes the synthetic Gaussian data, where equal covariances make naive Bayes's log-odds
linear and flatter group B. So the B-vs-C ordering flips with dataset selection. This
does not rescue statement 4 — it failed on the pre-registered 14-dataset set, and that
is the result — but it does show the failure is "B and C are too close to order", not
"C is reliably better than B".

### Exploratory extension (added 2026-08-09, AFTER the registered test)

Kept in `results_extended.json`, deliberately **not** merged into
`results_taxonomy.json`. Datasets and models chosen after seeing the registered results
cannot be folded back into the registered claim without destroying what registering was
for. Report the two separately.

**15 further datasets**, exported from `~/Repos/lib/toy_datasets`. That package pins
numpy ≥2.3.5 / sklearn ≥1.7.2 and cannot share a process with this env, so
`experiments/logit_lime/sweeps/export_toy_datasets.py` runs under its venv and writes `.npz`
that `clime/data/loaders/exported_npz.py` registers automatically. The grid widens from
2–60 features to **2–279** (Arrhythmia) and from roughly balanced to a **4.9% minority
class** (Stroke Prediction, Thyroid Sick).

**4 further black boxes**, in `clime/models/constructed_log_odds.py`. These exist because
of *why* statement 4 failed: group membership was argued from model family rather than
measured, and the two came apart — QDA is quadratic but also saturates at 68%, while a
trained MLP is nominally "smooth" yet often learns near-linear log-odds. Each new model is
a logistic regression on a fixed feature map, so its log-odds geometry is imposed by
construction with saturation controlled separately:

| model | log-odds | why |
|---|---|---|
| Polynomial Logistic (deg 2) | exactly quadratic | the clean group B member QDA was not |
| RBF Logistic (Nystroem) | smooth, non-polynomial | group C by construction |
| Bagged Logistic | each member exactly linear, the average of their *probabilities* is not | tests family vs resulting geometry |
| Nearest Class Mean | exactly linear, yet ~80% saturated | **linearity and saturation predict opposite outcomes — separates the two accounts within one model** |

`projection_models` was the original source for Nearest Class Mean but needs sklearn ≥1.6;
reimplemented natively in ~15 lines instead. Its other models duplicate ones already here.

#### Outcome (464 configurations, 0 failures)

| group | n | median Δ | median benefit | better |
|---|---|---|---|---|
| **A** linear | 87 | +0.282 | **6739×** | **87/87** |
| **B** quadratic | 87 | +0.150 | 0.93× | 30/87 |
| **C** smooth | 87 | +0.027 | 1.07× | 68/87 |
| **D** piecewise constant | 87 | −0.008 | 0.76× | 9/87 |
| **E** calibrated forest | 58 | +0.014 | 0.99× | 26/58 |
| gradient boosting | 58 | +0.109 | 1.27× | 47/58 |

Δ vs benefit: ρ = **+0.664**, p = 7.9e-58, n = 444. Saturation vs benefit: ρ = −0.312.

**1. The exactly-linear claim is now very strong.** Three black boxes have exactly linear
log-odds — logistic, LDA and Nearest Class Mean. Across 29 datasets spanning 2–279 features
and a 4.9%–50% minority class, each is better in **29/29**, worst case 1.10×. Group A as a
whole: **87/87, no exceptions.**

**2. Quadratic log-odds give nothing, even with saturation controlled.** This settles why
registered statement 3's "intermediate" reading was too generous. QDA could be dismissed as
confounded — it saturates at 58.7%. Polynomial Logistic has log-odds *exactly quadratic by
construction* and saturates at only **8.6%**, and it still shows **0.97×, better on 13/29**:

| | log-odds | saturation | benefit | better |
|---|---|---|---|---|
| Polynomial Logistic (deg 2) | exactly quadratic | 8.6% | 0.97× | 13/29 |
| QDA | quadratic | 58.7% | 0.95× | 8/27 |

So the taxonomy really does collapse to **binary**: exactly linear, or nothing. Quadratic is
already too far. The graded ordering was wrong not just in the B/C order but in premise.

**3. Saturation does not decide *whether* it helps, but strongly decides *how much*.**
This refines — and partly corrects — the earlier "saturation is not the mechanism" claim.
Nearest Class Mean has exactly linear log-odds on every dataset, and its saturation varies
by dataset, so it is a within-model control:

| Nearest Class Mean | n | median saturation | median benefit | better |
|---|---|---|---|---|
| low saturation | 19 | 1.0% | **280 009×** | 19/19 |
| high saturation | 10 | 67.7% | **2.6×** | 10/10 |

Saturation never flips the sign — 10/10 still benefit at 68% saturation — but it costs
**five orders of magnitude** of benefit. Both accounts were partly right: linearity
determines *whether* logit space helps, saturation modulates *how much*. The paper's
current wording is too binary and needs this.

**4. Bagged Logistic degrades gracefully.** Each member has exactly linear log-odds, but
bagging averages probabilities, so the ensemble's log-odds are not linear. Result: 24.9×,
**29/29** — a real benefit, three orders of magnitude below its own components. Δ tracks
this (+0.192, between group A's +0.282 and group C's +0.027), which is evidence Δ measures
a genuine continuum rather than a family label.

**5. Degenerate configurations are systematic, not incidental.** 18 of 464 (plus 2 that
cannot be fitted at all): QDA or Gaussian naive Bayes at ~100% saturation, plus six of the
seven Arrhythmia configurations, the widest dataset in the grid. On real tabular data those two
models routinely return hard 0/1 over an entire neighbourhood, which makes Δ undefined.
Worth stating as a limitation of the diagnostic rather than a curiosity.

#### Explanation agreement on the extended grid (added 2026-09-12)

`sweeps/sweep_explanations_extended.py` repeats the agreement measurement on the
exploratory grid: 29 datasets × 16 black boxes, 462 of 464 configurations, of which 334 are
on datasets with ≥ 6 features (below that a rank correlation takes only a handful of values
and a top-3 overlap is always 1.0). Exploratory and kept in its own file, like every other
extended result.

| grid | n (≥ 6 features) | top-1 agree | rank ρ | sign | disagree at > 1 point in 4 |
|---|---|---|---|---|---|
| registered | 108 | 74.9% | 0.843 | 0.99 | 44/108 |
| extended | 334 | 76.9% | 0.860 | 0.99 | 116/334 |

**The registered picture holds at three times the size.** Nothing qualitative changes: the
two surrogates still disagree about the single most important feature at roughly one query
point in four, while agreeing on direction almost always.

**By group.** Agreement is lowest on quadratic log-odds (B: top-1 0.65, and the only group
whose sign agreement falls below 0.99, at 0.97) and highest on smooth and calibrated black
boxes (C and E: 0.81). Piecewise-constant (D) sits between at 0.77 — worth holding next to
the fact that D has no explanation ground truth at all, so "they mostly agree" there is not
evidence that either is right.

**Dimension correlates but does not control.** ρ = −0.32 between feature count and top-1
agreement (p = 2e-09), yet Sonar (60f) agrees at 0.41 and Breast Cancer (30f) at 0.48 while
Stroke Prediction (10f) reaches 0.98 and Thyroid Sick (28f) 0.88.

**Correction: the write-up was quoting pre-upgrade numbers.** Until 2026-09-12 the paper's
agreement paragraph read 75.6% / rank ρ 0.846 / 42 of 108 / sign 0.98 / Breast Cancer 0.54 /
ρ(features, top-1) = −0.29. Those reproduce *exactly* from
`results/archive/sklearn1.1.3/results_explanations.json`, i.e. they are pre-2026-08-10-stack
numbers; the current run gives 74.9% / 0.843 / 44 of 108 / 0.99 / 0.50 / −0.30. The paper now
quotes the current run. This was the one hand-written paragraph carrying stale numbers,
because `make_paper.sh` regenerates the tables and figures but not prose — worth checking
the other hand-written numbers if the stack moves again.

#### Ground truth: which surrogate is actually right? (87 configurations)

Everything else measures fidelity or agreement. For the three black boxes with exactly
linear log-odds the *true* local feature importances are known — they are the model's own
coefficients — so the surrogates can be scored against truth instead of each other.

| surrogate | rank ρ | top-1 | cosine |
|---|---|---|---|
| standard LIME | 0.872 | 0.80 | 0.913 |
| **Logit-LIME** | **0.930** | **0.87** | **0.947** |
| logistic-regression LIME | 0.839 | 0.79 | 0.918 |

Paired against standard LIME: cosine better on **85/87** (Wilcoxon p = 3e-15), rank ρ on
59/87 with 27 ties (p = 6e-13), top-1 on 27/87 with 57 ties (p = 1e-4).

**Two corrections to earlier readings of the partial data.**

- On n = 3 the hard-label surrogate looked like the *best* at recovering true coefficients,
  which suggested calibration and explanation quality were separate axes. At n = 87 it is
  the **worst** on rank ρ (0.839) and top-1 (0.79). It wins only on Nearest Class Mean. The
  n = 3 observation did not generalise; there is no "well-oriented but badly calibrated"
  story to tell.
- "Standard LIME never identifies the true top feature" was a single configuration
  (Breast Cancer + logistic, 0.00 vs Logit-LIME's 0.70), not a general result. Overall
  standard LIME gets it right 80% of the time. The advantage is consistent and significant
  but usually modest.

**A limitation the ground truth exposes:** above 60 features *neither* surrogate recovers
the true most important feature (top-1 ≈ 0.0 for both, n = 3). Local feature-ranking
recovery in high dimensions is hard regardless of the space fitted in.

**The same result as an image (added 2026-09-17).** `Digits 3 vs 8` — 8×8 raw pixels, 64
features, registered in `clime/data/loaders/sklearn_toy.py` — is the only dataset here whose
features have a spatial layout, so an explanation can be drawn as an image instead of a bar
chart (`experiments/logit_lime/figures/fig_digits.py`, paper Figure 8). With a logistic
black box the coefficients are the ground truth exactly as above: mean cosine over 20 query
points is **0.905 standard against 0.997 Logit-LIME**, with Logit-LIME closer at **20/20**.

Worth knowing before drawing any saliency figure: at a cosine of 0.91 the two explanations
look *alike* side by side, and comparing them by eye does not resolve the difference. The
signed error maps do — mean absolute error against the truth differs by a factor of nine
(0.115 against 0.013, as a fraction of the largest true weight; largest single-pixel error
0.336 against 0.151). An argument for scoring explanations against a ground truth wherever
one exists rather than presenting a picture of them.

Note also that at 64 features vector recovery is still good (cosine 0.905/0.997) at a
feature count where top-1 recovery is already unreliable elsewhere in the grid. The
collapse recorded just above is a top-1 phenomenon on the three very high-dimensional
configurations (Arrhythmia, 279 features), not a general failure of vector recovery above
60 features.

**Does the effect survive the interpretable-domain transform? (added 2026-09-17)** The
paper fits every surrogate in the raw feature space and lists this as future work.
`sweeps/sweep_patches.py` answers it with LIME's actual image pipeline: 2×2 patches over the
8×8 digit, so the surrogate sees **16 binary indicators** rather than 64 pixels
(`figures/fig_patches.py`, paper Figure 9). Both image results now sit in one paper
subsection, "Images: pixels and the interpretable domain".

The question is answerable because the ground truth survives the transform in closed form.
With `x(z) = b + Σⱼ zⱼ(qⱼ − bⱼ)`, a black box with linear log-odds satisfies
`logit f(x(z)) = const + Σⱼ zⱼ γⱼ` where `γⱼ = Σ_{i∈patch j} βᵢ(qᵢ − bᵢ)` — *exactly* linear
in z, so γ is the true patch importance rather than an estimate of one.

| black box | cos standard | cos Logit-LIME | top-1 std/logit | KL std/logit | saturated |
|---|---|---|---|---|---|
| Logistic | 0.997 | **1.000** | 1.00 / 1.00 | 4.2e-2 / 6.7e-8 | 0.0% |
| LDA | 0.990 | **1.000** | 0.85 / 1.00 | 1.1e-1 / 5.3e-3 | 0.9% |
| Nearest Class Mean | 0.960 | **1.000** | 0.70 / 0.95 | 5.6e-2 / 9.9e-3 | 4.4% |

Logit-LIME is closer at **20/20** query images in all three. The effect survives the
transform.

**The caveat has to stay attached to that table.** Logit-LIME's hypothesis class contains
the patch truth *exactly*, so cosine 1.000 is close to a tautology — it is the group A
argument carried into a new space, not an independent result. What is informative is
standard LIME's error in the same space (top-1 0.70 on Nearest Class Mean) and the fidelity
gap (KL 6×10⁵ on logistic regression). Scope: one dataset, because Digits 3 vs 8 is the only
registered dataset with a spatial layout to cut up; three black boxes, because they are the
ones with a truth; 20 real test images rather than the class-means line, since a patch
explanation is a statement about an actual image.

**Two numerical traps, recorded because both nearly produced wrong numbers.**

- The first validator reported residuals of **~11 log-odds units** for LDA and NCM and read
  like a refutation of the whole identity. It was float64 saturation: turning patches off
  swings the log-odds by ~40, and `predict_proba` pins to exactly 0 or 1 long before that,
  capping any measurable logit at ±27.6. On unsaturated z the identity holds. Validate on
  the points where the quantity is representable, and record the fraction where it is not.
- The residual that remains (5.8e-5 LDA, 7.9e-5 NCM, against 2.1e-12 for logistic) is
  **rounding in `predict_proba`, not deviation**: recomputed from LDA's exact
  `decision_function` it is **8.05e-15**. At p = 1 − 1.15e-12 float64 has ~4 significant
  digits left in (1−p), and `logit` reads all of them.

**What this means for the paper.** Not "our surrogate is better" — that dies on random
forests. It is *"the right surrogate depends on the black box's local log-odds geometry,
and here is a cheap diagnostic that tells you which to use"*. That framing explains the
random forest result rather than being embarrassed by it, mirrors the CIKM contribution
("don't be location agnostic" → "don't be black-box agnostic"), and connects to aLIMEgn,
which is likewise about aligning to properties of the black box rather than the data.

#### Gradient ground truth: the same question for 11 black boxes (added 2026-08-14)

`coef_` is the true local importance vector only where the log-odds are exactly linear.
The **local** generalisation is `g(q) = d/dx logit f(q)` — what a linear surrogate should
recover at `q` — which exists for any differentiable black box and equals `coef_` when the
log-odds are linear. `experiments/logit_lime/common/gradients.py` derives it in closed form
for 11 of the registered black boxes; `sweeps/validate_gradients.py` checks each against
central finite differences (all 11 agree in direction to 1e-7 at every unsaturated point).

Both surrogates are scored fairly against it: `∇p = p(1-p)·∇logit p`, a **positive**
multiple, so the two spaces differ on the target's length and not its direction, and
cosine / rank ρ / top-1 are all scale-invariant.

Closed form rather than finite differences because **11.3% of query points are saturated**,
where a difference quotient of `logit f` is identically zero; 2 of the 154 configurations
are saturated at all 20 points. Working from the parameters, all 154 yield a usable truth
at every query point. In 45 of them the gradient is constant in `x` (= `coef_`), and the
scores reproduce the 87-configuration coefficient sweep exactly — it is the same
measurement, extended.

**Result (14 datasets × 11 black boxes, `results_gradient_truth.json`):** Logit-LIME's
explanation is closer to the truth in **140/153** configurations (Wilcoxon p = 2e-19);
mean cosine 0.889 vs 0.851, rank ρ 0.813 vs 0.744, top-1 0.77 vs 0.69.

**The new result is where the wins are.** Group B has a median Brier advantage of 0.97×
(no fidelity benefit at all) yet its *explanation* improves on 50/55; group C, at 1.16×,
on 35/42. **Fitting in logit space gives a better explanation of a quadratic or smooth
black box without giving a better prediction of it.** A surrogate can trade slope against
intercept to repair its probabilities over the neighbourhood while leaving the slope — the
explanation — wrong. The scoring rule integrates over the neighbourhood; the explanation is
a derivative at its centre.

**Groups D and E have no ground truth at all.** Piecewise-constant log-odds are flat almost
everywhere and undefined on the splits, so `g` is zero or non-existent. Worth stating as a
result: "which surrogate is right on a random forest?" has no answer, because the local
linear behaviour LIME claims to approximate is not there to approximate. Tree
`feature_importances_` is not a substitute — it is global, unsigned and constant in `x`,
so scoring a local explanation against it would reward ignoring locality.

#### Does fidelity predict a correct explanation? (the proxy, checked at last)

The study measures Brier/KL; users read importances. `sweep_gradient_truth.py` records both
from the *same* surrogate at the *same* query point, so the assumption can be tested.
Three parts, two favourable:

| | KL | Brier |
|---|---|---|
| **level** — ρ(log score, cosine), pooled over surrogates and 3,080 points | **−0.45** | −0.40 |
| **direction** — fidelity names the same winner as the truth | 115/153 (75%) | 108/153 (71%) |
| **magnitude** — ρ(fidelity gain, explanation gain), paired | −0.29 | −0.18 |

*Corrected 2026-10-02.* The level row used to read −0.42 and −0.38, and the full grid's −0.11
in the write-up came from the same code. `analyse_gradient_truth.pooled` filtered the
scores and the cosines for NaN separately and then truncated both to a common length. From
the first NaN cosine onward (23 points for standard LIME, 27 for Logit-LIME, almost all of
them zero coefficient vectors),
each score was paired with a neighbouring point's cosine. Paired per point, as
`fig_fidelity_explanation.py` always did, the values are −0.45 and −0.40 on the registered
grid and −0.23 and −0.17 on the full one. The conclusions are unchanged.

A proper scoring rule is a sound instrument for **ranking** two surrogates and a poor one
for **sizing** the difference: the four-to-seven-order-of-magnitude fidelity wins are the
exactly-linear black boxes, where the standard surrogate's explanation was already nearly
right, so the largest fidelity gains come with the *smallest* explanation gains. KL beats
Brier on every part of this test — another reason to prefer it.

#### What a 0.5 threshold cannot see (registered 2026-09-18, third registration)

The draft dismissed thresholded fidelity in two sentences. Making that argument properly
changed it. **The obvious version of the claim is false and the data already on disk
refuted it**: pooled over query points, test-data fidelity tracks cosine-to-truth *at least
as closely* as KL does (ρ = +0.41 vs −0.28 over 154 configurations), and when it separates
two surrogates it names the better explanation more often than KL (75% vs 65%). We
registered that the two would agree within 0.1 and they did not — in fidelity's favour.
Anyone repeating this should not start from "fidelity is uninformative".

What is true is sharper and narrower. Three separate things, and keeping them separate is
the point:

1. **Blindness is exact, and it is blindness to the right quantity.** `sweep_instruments.py`
   builds surrogates whose error is prescribed rather than fitted (`common/surrogates.py`)
   and moves one property at a time. Multiplying a surrogate's whole log-odds by *c* leaves
   `{g = ½}` fixed, so fidelity's range over a 100× change in confidence is **exactly zero**,
   at every query point, in 2 and in 30 dimensions. Confidence at a fixed boundary is
   precisely the axis Logit-LIME moves on. The cheap repairs fail too, and differently:
   thresholding at *f(q)* is exactly blind to the *slope* instead (range 0 there, 0.51
   under sharpening), and Spearman of the probabilities is blind to both up to
   floating-point ties.

   *A plan-level prediction was wrong here and the correction is the better result.* The
   plan said fidelity would be flat in the slope. It is not: scaling the slope while
   holding *g(q) = f(q)* slides the surrogate's boundary, which a threshold can see. The
   invariance needs the intercept scaled too.

2. **On the grid it ties rather than misleads.** Fidelity returns an identical number for
   the two surrogates at 41% of the query points where their explanations differ (KL: 0%).
   At 19% of points all three surrogates score exactly 1.000 on the local sample, and at
   20% of those (19% before B20) their cosines still span more than 0.2. Compression is not monotone: a
   Brier ratio of 100–1,000 buys +0.035 of agreement, above 1,000 buys +0.018.

3. **Where it does answer it is systematically wrong about which surrogate to use.** This is
   the load-bearing empirical result, because it is not rare. Test-data fidelity crowns the
   hard-label surrogate in 80/154 configurations; KL crowns Logit-LIME in 106. The
   hard-label surrogate has the *lowest* mean cosine (0.843 vs 0.891) and top-1 (0.66 vs
   0.77) of the three. An instrument that discards confidence rewards the surrogate that is
   overconfident (§ hard-label), and that surrogate explains worst.

**Blind test (70 configurations, 5 extended-grid black boxes, run after registering):**
P5 ties ≥ 30% — held (41.4%, KL 0.0%). P6 hard-label crowned in ≥ 40% with the lowest mean
cosine — held (51.4%, cosine 0.837). P7 fidelity's level ρ within 0.1 of KL's — **failed**
(+0.440 vs −0.211), in the direction of fidelity being the better tracker.

**The base rate.** The null explainer (`sweep_null.py`): g ≡ the locality-weighted mean of
f over the neighbourhood — the constant minimising the local Brier score, so not a straw
man — with the zero vector as its explanation. P8 (mean local fidelity ≥ 0.90) **failed**:
it is 0.838 (0.837 before B20), and ≥ 0.90 in only 18% of configurations. The mean is the
wrong summary though — it scores a *perfect* 1.000 at 12% of query points, a perfect mean
over all 20 points in 10 of 168 configurations (7 of 168 in the test-data cell, 8 before
B20), and beats or ties standard LIME at 46% of the 1,680 points with a gradient truth (44%
over all 168 configurations) (P9 held). P10 (KL ranks it worst at > 95%) **failed** at 37%, and the reason is worth more
than the prediction was: **the hard-label surrogate is worse than saying nothing, under KL,
at 45% of query points** (standard LIME 12%, Logit-LIME 18%). KL contains log g and prices
a confident error without limit. Fidelity crowns that surrogate; KL puts it below a
constant.

**Two things that surprised us, both kept in the write-up.**

- *Every* dramatic candidate for the worked example is an RBF SVM whose decision function
  turns round inside the neighbourhood. A surrogate pointing "the wrong way" there may be
  fitting a second, genuine boundary of the black box, while the gradient at q — the ground
  truth by definition — is the unrepresentative thing. `analysis/select_example.py` plots
  the transect and rejects all of them. Do not use such a point as an illustration.
- At saturated query points, *no* probability-space instrument separates the surrogates.
  Breast Cancer|MLP point 1 (f(q) = 0.0000), across all 5 seeds: test-data fidelity
  identical to 4 dp every time, Brier ratio 0.91–5.5× (favouring the *worse* surrogate in
  3 of 5), and yet Δcosine +0.40 to +0.52 consistently in Logit-LIME's favour. Proper
  scoring rules are better instruments than a threshold, not oracles. On group B they are
  near a coin flip (Brier 47%, KL 51%, against fidelity's 62%).
  `analysis/check_example.py` reports the case-1 and case-3 shapes separately for exactly
  this reason: a saturated candidate "fails" case 3 because Brier is blind there too, and
  reporting only that would read as "does not replicate" when it replicates 5/5 and shows
  something else.

#### The explanation-targeted surrogate (registered 2026-08-14, before running)

The open question above — whether targeting `g(q)` directly beats fitting `f` over a
neighbourhood — was registered as four predictions in `PREREGISTRATION.md` (second
registration) and then run as `sweeps/sweep_taylor.py`. The surrogate is the first-order
expansion of the log-odds, `logit g(x) = logit f(q) + g(q)·(x-q)`, in two versions:
**analytic** (needs the black box's parameters — an oracle, whose cosine to the truth is
1 *by construction* and is never a finding) and **finite difference** (2d black-box
queries, so a real method).

| prediction | outcome |
|---|---|
| 1. Group A: no trade | **confirmed** — Taylor better on 41/42, median 2.4e10× better KL. The expansion *is* the black box; the fitted surrogate carries finite-sample error |
| 2. Groups B, C: trade in the registered direction | **confirmed** (the risky one) — worse KL on 53/56 (B, median 1.8×) and 41/42 (C, median 3.0×), with a perfect explanation |
| 3. FD tracks analytic except under saturation | **confirmed** — cosine 0.9994 unsaturated vs 0.9560 saturated; collapses entirely at 7.7% of points |
| 4. No prediction for D/E | n/a — no gradient exists |

Prediction 2 is the point: it would have refuted the slope-for-intercept account had Taylor
won on both axes. **The fitted surrogates are buying their fidelity with explanation error,
and the price is a factor of 2–3 in divergence.**

**The practical finding.** The finite-difference version needs exactly what LIME needs, and
beats standard LIME on explanation accuracy in **152/152** configurations and Logit-LIME in
**150/152** (p ≈ 1e-25): cosine 0.996 vs 0.851/0.883, top-1 0.92 vs 0.69/0.76, using **40
black-box queries against LIME's 10,000**.

Not a replacement for LIME, and worth stating plainly in the paper: it is a numerical
gradient (gradient saliency is an existing literature), its fidelity is worse than
Logit-LIME's, it describes only an infinitesimal neighbourhood, it fails outright in the
7.7% of saturated neighbourhoods where LIME still returns something, and it does nothing
for groups D/E. What it establishes is the shape of the problem: if what the user reads is
a local slope, then 10,000 samples through a kernel and a regularised regression is an
indirect and measurably lossy way to estimate it.

#### What a probability coefficient claims (registered 2026-09-18, fourth registration)

A separate question from fidelity, and deliberately kept separate in the write-up
(`sections/03-motivation.tex`, `sec:reading`): not how well the surrogate reproduces the
black box, but what the *number the user is handed* asserts. Standard LIME reports a
probability per unit feature. Its surrogate is a linear model of a probability, so it **is**
a probability only inside a slab of half-width `(1-g(q))/||beta||` about its own boundary.
Whether that matters is an empirical question about how the slab compares with the
neighbourhood the surrogate was fitted on, and `sweeps/sweep_range.py` answers it over the
registered 168.

**The illustration** (`figures/fig_reading.py`, `analysis/table_reading.py`) is Gaussian |
Logistic at query point 11 — the same neighbourhood as Figure 1, f(q) = 0.85. There the
standard surrogate's output leaves [0,1] at 0.82 sd from q, which is 0.78 of the kernel
width; 15% of the kernel-weighted mass of its **own training sample** is where its unclipped
output exceeds 1. It starts from g(q) = 0.68 where f(q) = 0.85, and it is a chord, not a
tangent (0.43 against 0.96 at the boundary point). Along the query line the black box's
log-odds are exactly linear — the true importance vector never moves — yet the standard
||beta|| falls 789x while Logit-LIME's moves by 7%.

**On the grid** (3,360 query points): median 13.6% of the training mass outside [0,1],
reach < k at 80.8% of points. Two registered clauses failed, and the reason is the better
result: **the defect is a function of the black box's confidence, not a constant.** Median
mass by |logit f(q)|: 0.007 (< 1), 0.051 (1–2), 0.090 (2–4), **0.235 (> 4)**; Spearman
+0.57. Where a model never commits, ||beta|| is small, the slab is wide and the reading
survives. The reading breaks exactly where a confident prediction is the reason someone
asked for an explanation.

**The counterfactual.** For group A, where the truth is analytic and constant, the flip
distance a coefficient implies is right at the boundary and degrades with confidence:
Spearman +0.88 against |logit f(q)| over 459 points, within 10% of the truth at 34% of them
against Logit-LIME's 85%, overstating by 1.26x at the median and 4.50x at the 90th
percentile. On the illustration configuration it is exact at f(q) = 0.58 (-0.10 vs -0.11)
and says 10.6 sd when 2.5 suffice at f(q) = 0.999.

**What failed.** P1b (mass < 0.02 at fewer than 15% of points; it is 24%) and P3a (standard
span >= 5x in >= 90% of group A; it is 35%). P3a turns on two choices the registration made
itself: eight of the 28 group A configurations are a linear model on data it cannot separate
(Abalone Gender, Circles, Credit Scoring 1, Direct Marketing), where f spans less than 0.5
over the whole query line; and excluding saturated points — done to protect Logit-LIME from
`logit_ridge`'s squash bound — removes the confident points where the standard coefficient
collapses. Over all points the group A medians are 10.3x against 1.01x. P4b missed narrowly
(85% against 90%). All of this is in `PREREGISTRATION.md` under the fourth registration.

**Do not conflate this with the fidelity argument.** Leaving [0,1] is *not* why Logit-LIME
wins on Brier: the SVM column of Figure 1 leaves [0,1] just as badly and gains 1.4x. The
reading is well posed everywhere; the fit is only as good as the log-odds are linear.

**Kernel-width dependence is real and was registered in advance.** Mass stays in 0.083–0.282
over a twentyfold range of k. The one cell where it vanishes is the 2-D Gaussian at the
narrowest kernel (reach < k at 0% of points), because a narrow kernel makes the chord
approach the tangent, whose slab is wider in units of k. That is the mechanism, not an
exception.

### The diagnostic replaced, and a 71-dataset grid (fifth registration, 2026-09-19)

Plan: `experiments/logit_lime/PLAN_diagnostic_and_datasets.md`. Predictions and outcome:
`PREREGISTRATION.md`, fifth registration. Scored by `analysis/assess_fifth.py`.

**Δ is replaced by R²_logit.** Subtracting R²_p removed information: given R²_logit, a
better probability-space fit predicts a *smaller* advantage (partial ρ −0.45 registered,
−0.31 extended). Tested blind on 42 new datasets: ρ 0.83 against Δ's 0.76 (difference
0.07, dataset bootstrap [0.01, 0.12]); the rule R²_logit > 0.95 has precision 0.99 but
recall 0.55. The registered Δ test is still reported in Δ, as written.

**The diagnostic is not "from the black box alone".** R²_logit is the in-sample fit of an
unregularised Logit-LIME. The genuinely black-box-only version is the dispersion of
grad logit f over the neighbourhood (no fit): ρ −0.82 against R²_logit's 0.83 on the 688
differentiable configurations. The in-sample Brier ratio of the two OLS fits ranks the
advantage at ρ 0.99, so there is little left to predict once both fits are made.

**R²_logit measures the clipped target.** ρ with the advantage is 0.55 / 0.75 / 0.80 / 0.82
at clip 1e-3 / 1e-6 / 1e-9 / 1e-12 (registered < 0.05 movement; failed). In saturated
neighbourhoods an exactly-linear black box scores R²_logit 0.3–0.5, and Logit-LIME's gain
there is also modest (1.4–10×), because it fits the same clipped target. Compute it at the
surrogate's own clip.

**Every "degenerate" |Δ| > 1 configuration was rounding noise.** `sweep.weighted_r2` tests
`ss_tot > 0`, which a constant target passes because its weighted mean carries rounding
error; R² is then a ratio of two rounding errors (−303 at one Arrhythmia point; Ionosphere
naive Bayes moves between −108 and −115 across identical runs). `sweep.guarded_r2` returns
nan there. Exclusions on the extended grid fall from 18 to 11, and most of Arrhythmia comes
back. The registered keys in `sweep.diagnostic_detail` are unchanged; the guarded values are
extra keys.

**The full grid** (`sweeps/full_grid.py`: 71 datasets × 16 black boxes; 24-member Gaussian
family, 9-member make_classification family, 9 new real datasets). Held: group A better in
213/213; linear-by-construction beats quadratic-by-construction in 12/12 Gaussian cells;
ρ(R²_logit, advantage) 0.76–0.88 on every family, dimension band, covariance rank, seed
and query-point placement; ridge α changes no sign below 100. Weak: kernel scale 0.15
(ρ 0.35, group A wins 60%), minority < 15% (ρ 0.61). Failed as registered: "dimension does
not break explanations" (N8) — with 5 informative features Logit-LIME's top-1 is 1.00 up to
d = 200, but with d/2 informative it falls to 0.20, tracking saturation (55–75% of points).

**α = 1 understates the effect.** Group A median advantage is 1.1e4× at α = 0.1 and
1.4e3× at α = 1: the logit target is ~20× the scale of the probability target, so the same
penalty shrinks Logit-LIME far more.

**Reproducibility.** `sweeps/parallel.py` (one dataset per process, one BLAS thread each)
reproduces serial runs to 1e-15 for standard LIME and Logit-LIME. The lbfgs-fitted
hard-label surrogate and polynomial-logistic black box differ by up to 7e-3 on wide data
depending on BLAS thread count; they stop at their iteration cap.

**toy_datasets bug, not fixed here.** Its `GaussianGenerator` re-seeds before each class, so
class 1 is an exact translate of class 0. The Gaussian family is generated in
`export_toy_datasets.py` instead.


### The same model class, fitted by cross-entropy (sixth registration, 2026-10-02)

Predictions and outcome: `PREREGISTRATION.md`, sixth registration. Sweep:
`sweeps/sweep_soft_logistic.py` (`run_full.py soft_logistic`), the new surrogate alone over
the full grid. Analysis: `analysis/analyse_soft_logistic.py`, which joins it to the stored
standard, Logit-LIME and hard-label results; the join is checked to 0.0. Write-up:
`sec:softlabel`.

**What it is.** `bLIMEy (soft-label logistic regression)` (`clime/models/soft_logistic_regression.py`)
is a logistic regression fitted to the black box's probabilities: each sampled point enters
twice, weighted w·p as class 1 and w·(1−p) as class 0, so the fit minimises the weighted
cross-entropy against p, the KL projection onto the sigmoid-linear class. C = 0.5 is the
nominal match to ridge α = 1. It is not a LIME baseline. It is Logit-LIME's own model class
and log-odds reading, with a different loss and no clip. It differs from the existing
`bLIMEy (logistic regression)`, which is fitted to `round(p)`, the black box's classes.

**Outcome.** 31 registered configurations had been seen (28 in the review probe, 3 Moons
configurations in a smoke test that printed the surrogate's own scores); the test is the
other 137.

| | registered | blind registered (137) | rest of the full grid (960) |
|---|---|---|---|
| S1 better Brier than standard LIME | ≥ 90%, group D > 1× | 84%, group D 1.06× — **refuted** | 94%, 1.09× |
| S2 better KL than Logit-LIME | ≥ 70% | 78% | 82% |
| S3 Logit-LIME's wins are group A | ≥ 60% | 68% | 68% |
| S4 better KL than hard-label | ≥ 90% | 89% — **missed** | 93% |
| S5 explanation: ≥ Logit-LIME − 0.02, beats standard in ≥ 85% (differentiable black boxes: 135 blind registered, 614 on the 57 other datasets) | | 0.872 vs 0.885 / 0.852; 59% — **refuted** | 0.853 vs 0.890 / 0.845; 66% |
| S6 ρ(R²_logit, its advantage) | ≥ 0.5 | 0.64 | 0.73 |
| S7 ρ(saturation, its KL edge over Logit-LIME) | ≥ +0.3 | +0.68 | +0.68 |

**What it says.**

- *The group D harm is Logit-LIME's loss, not logit space.* Blind group D: Logit-LIME
  0.75× (better in 4/29), the soft-label fit 1.06× (24/29), and lower KL than Logit-LIME in
  29/29 by a median 2.9× (170/171 on the full grid). With the 13 seen configurations, 1.10×
  and 37/42. Least squares chases a step function's log-odds of ±20 at the clip, while
  cross-entropy treats a saturated probability as a confident label.
- *What "saturation decides how much" measured is largely the clip* (S7).
- *Where Logit-LIME wins, the log-odds are linear and the penalty decides* (S3). On group A
  both fits contain the black box. At C = 0.5 against α = 1 the soft-label fit is the more
  shrunk; at C = 50 it is a median 4,000× better on group A, and it beats Logit-LIME at
  α = 0.01 on KL in 91% of the registered grid. The group A ratios are about constants.
- *S1's failure is near break-even.* Of the 22 blind configurations where it is not better
  than standard LIME, 3 are numerically exact for both it and standard LIME (Circles with
  logistic and LDA, standard LIME at 3.3×10⁻¹² against 1.9×10⁻¹⁰ for the soft-label fit;
  Direct Marketing with naive Bayes, 0 for both). The hard-label surrogate is not exact on
  the two Circles configurations (0.22); on Direct Marketing it is 0 too. The other 19
  are within 0.885–1.0×, on Credit Scoring 1, Abalone Gender, Direct Marketing, Circles and
  Iris.
- *The explanation result is the informative failure* (S5). Mean cosine is within 0.02 of
  Logit-LIME's, but it beats standard LIME's explanation in only 59%. In 38% the two
  cosines are within 1e-3, and it beats Logit-LIME's in 19% (Logit-LIME beats standard
  LIME's in 90%). Without Bayes Optimal, whose `predict_proba` rows fail to sum to 1 in high
  dimensions (an open bug, below), the shares are 61% and 69% and the verdict stands. The
  estimating equations explain it. Cross-entropy is stationary at
  Σ w (p − σ(g)) x = 0, a residual in probability units like standard LIME's
  Σ w (p − g) x = 0, whereas Logit-LIME's Σ w (logit p̃ − g) x = 0 weighs the tails. The best
  model of the neighbourhood is not the best slope at q, the same trade as the Taylor
  surrogate.
- *Fidelity, unregistered:* test-data fidelity rates it above standard LIME in 80% of
  registered configurations but crowns it in only 24/168. It crowns the hard-label surrogate
  in 94. KL crowns it in 111.

**Correction to the review.** `LOGIT-LIME-REVIEW.md` §2.1 reported 32/32 wins over standard
LIME and 26/32 over Logit-LIME from a probe on four datasets. The registered run reproduces
both on those 32 configurations at tol = 1e-8. What did not hold is the generalisation: on
the 137 blind registered configurations it beats standard LIME in 84%.

**Practical consequence.** To model the neighbourhood, fit the sigmoid surrogate by
cross-entropy. For the coefficients a user reads, Logit-LIME's least squares in logit space
recovered the gradient best here. Both report log-odds.

---

### A threshold move (toy example and sweep, 2026-11-20, exploratory)

`figures/fig_threshold.py`, `sweeps/sweep_threshold.py`, method paper Section 4.1. Moving
a black box's decision threshold adds a constant to its log-odds (`common/threshold.py`)
and leaves the gradient of the log-odds alone.

- Linear toy (`common/toy.py`: a logistic regression with weights 2.64 and 0.87), one
  confident negative: standard LIME's coefficients grow 4.3-fold at threshold 0.1 and
  10.9-fold at 0.01; Logit-LIME reports the weights each time. (3.8 and 10.7 until
  2026-11-27, read at the nearest threshold of the sweep rather than at 0.1 and 0.01.) LIME's direction stays
  right (ratio 0.31 to 0.32 against 0.33): its slope is the neighbourhood's mean of
  p(1-p) times the weights, so its size mixes the contribution with where the threshold is.
- Two explanations cannot be compared across the move (`figures/fig_threshold_compare.py`):
  for a confident negative A and a confident positive B, LIME's x0 coefficient is 7.0
  times larger at B as trained and 33 times larger at A at threshold 0.01, reversing at
  0.17; as trained, x1 at B outranks x0 at A. Logit-LIME reports the weights at both.
- Along the query line at threshold 0.01 LIME's size changes by 0.011x to 27x. Logit-LIME
  by 0.94x to 1.00x, leaving 1 only where the shifted probabilities pass its clip.
- Curved toy (QDA, quadratic log-odds; `figures/fig_threshold_curved.py`): the gradient at
  the query point is (8.9, 4.6). Standard LIME ranks x1 first at threshold 0.99 and x0
  first at 0.01, flipping near 0.6; Logit-LIME ranks x0 first throughout (cosine with the
  gradient at least 0.997), though its x0 coefficient falls from 8.5 to 7.0 at 0.99 where
  part of the neighbourhood is below its clip.
- Registered 14 datasets x 11 differentiable black boxes: LIME's size changes by a median
  1.77x (to 0.1 or 0.9) and 3.86x (to 0.01 or 0.99) and its top feature changes at 13%
  and 22% of query points; Logit-LIME 1.00x, 2% and 3%.
- Bayes Optimal returns (0, 0) at some sampled points on Sonar and Credit Scoring (B21);
  the shifted model reads those as p = 0.

### Fewer samples (toy example and sweep, 2026-11-20, exploratory)

`figures/fig_samples.py`, `sweeps/sweep_samples.py`, method paper Section 4.2.

- Linear toy, same query point: on 30 samples standard LIME's explanation is a median 5.9
  degrees from the weights and Logit-LIME's 0.7; LIME needs 3,000 samples to reach that
  and 100,000 (0.10) to pass Logit-LIME on 100 (0.15).
- 42 exactly-linear black boxes (Logistic, LDA, Nearest Class Mean on the 14 registered
  datasets): mean cosine with the weights, Logit-LIME 0.946 on 1,000 samples against LIME
  0.938 on 10,000, and 0.974 on 10,000 against 0.973 on 100,000. About a tenth of the
  samples, less than the thirtieth found at 200:20 in `cikm_extended`.
- Logit-LIME's lowest are Nearest Class Mean on Breast Cancer and Sonar (0.63, 0.64),
  where 70% and 45% of query points are saturated past its clip.

The toy examples are collected in `papers/Logit-LIME-motivation-example`, a standalone
motivation built from the same figures.

### Binning against the target (2026-12-17, exploratory)

`sweeps/sweep_binning.py`, `figures/fig_binning.py`, `results/binning_readings.json`. The official
`lime` package on logistic regressions, 11 datasets, 50 test points each, scored by rank correlation
with the model's own log-odds terms (the truth of Rahnama et al. 2024).

- Numeric features only (6 datasets): raw features 0.984 on the probability and 0.995 on the
  log-odds; binned, LIME's default, 0.765 and 0.771. Binning costs the ranking and the target hardly matters to it.
- With categorical features (5 datasets): 0.85 on either target raw, 0.74 and 0.76 binned, where
  Rahnama et al. report 0.01 over their 14. Their numeric features alone score 0.98 and 0.99 raw.
- Shifting the log-odds by log 10 and log 100 cuts the probability explanation to 0.48 and 0.20 of its
  size (raw) or 0.56 and 0.29 (binned). The log-odds explanation does not move, binned or not.

### Binning against the CIKM experiment (2026-12-19, replicated 2026-12-29, binned runs repeated 2026-12-30)

`experiments/binning/`: the published CIKM protocol with the features (raw or quartile bins) and the
sampling (around the query or from the data) switched separately, with and without class weights.
`run_switches_extended.py` is the run to cite: 17 datasets at 110:110 and 21 at 200:20, six model
families, five seeds, 1,140 models, none failed. `run_switches.py` is the first check on one seed and
four configurations; three of its readings did not hold on the larger run. Notes in
`../papers/LIME-binning`. Intervals are 1.96 standard errors over datasets.

Until 2026-12-30 `Bins.sample` returned a tied value (a yes-or-no or mostly-zero feature) just above
itself, in the next bin, so that feature had a zero coefficient whenever the query sat on the tied
value (three quarters of Spambase's coefficients). Only the variants with bins sampled from the data
were affected; they were rerun and the numbers below are from the rerun. The sampler now asserts every
value lies in its bin. The lime package 0.2.0.1 has its own quirk there: it hands the model 0 for a
tied value, which is wrong on standardised data; these runs keep the value.

At 110:110:
- CLIME is 0.054 ± 0.021 above LIME at the ends of the line, higher on 16 of 17 datasets.
- A class mix that changes along the line belongs to sampling around the query (5% of line points
  one-sided, under 1% in one class). Sampled from the data no sample is one-sided.
- Raw features sampled from the data are 0.059 ± 0.027 above LIME at the ends and level with CLIME
  (+0.004 ± 0.019); class weights on top add 0.02.
- The lime package default (bins, sampled from the data): class weights move the score by 0.016 ± 0.013,
  and fidelity is 0.74 at the ends and 0.69 in the middle, lower in the middle on 13 of 17 datasets.
- Sampled from the data, raw features are 0.11 ± 0.04 above bins at test points, on 15 of 17. LIME
  sampled around the query is 0.06 ± 0.04 above the default.
- With the default, 84% of a coefficient's variation across test points is decided by its own
  feature's bin (50% with bins sampled around the query, 20% with raw features).

At 200:20:
- Sampled from the data, the sample is one-sided at every query for 43 to 46% of the models (MLP and
  SVM most, logistic regression and gradient boosting least). With a balanced reference set it is
  still one-sided at 36 to 37% of query points against 48 to 50% (`run_reference_control.py`).
- The published score is 0.95 to 0.98 for every unweighted variant and cannot see the failure: among
  the test points the model calls minority, the default's surrogate agrees with the model on 8% and
  LIME on 14%.
- Class weights raise those to 47% and 46%. Fidelity averaged over the model's two classes rises by
  0.153 ± 0.027 for the default and 0.143 ± 0.018 for LIME, on all 21 datasets for both.
  The published score falls by 0.055 ± 0.016 for the default; CLIME is level with LIME on it
  (+0.002 ± 0.021). At 110:110 the weights add 0.017 to the default.
- The class-wise scores leave out the 16% of query points whose model puts every test point in one
  class, and the default's sample is exactly one class at 20% of query points.

`check_garreau.py`: binned LIME on the 11 logistic regressions of `sweep_binning.py` against the gap
between bin means that Garreau and von Luxburg's linear result predicts. Fitted to the log-odds:
cosine 0.99, size ratio 0.99, rank 0.95, unchanged by a shift of log 100. Against the model's own
terms the rank is 0.78, so most of the "cost of binning" above is the truth measuring another quantity.

`run_cut.py` (2026-12-30): the extension's matched-cut test on all four designs, same models and
samples. The unweighted surrogate cut where it calls the weighted surrogate's share of its sample
class 1 gets the whole of the weights' gain for the default at 200:20 (0.153 of 0.153, difference
0.000 ± 0.009, AUC +0.001) and 0.132 of 0.143 for LIME; at 110:110, 0.036 of 0.043 for LIME. The cut
with the best balanced accuracy on the sample adds 0.219 and 0.205 with the unweighted coefficients.
The weighted coefficients have cosine 0.88 to 0.94 with the unweighted ones and are 1.6 to 2.2 times
the size. A surrogate fitted to the log-odds and cut at zero adds 0.093 for LIME (0.31 on logistic
regression, 0.22 on MLPs, at most 0.03 elsewhere) and 0.034 for the default.

`run_additive.py` (2026-12-30): the default against an exact truth on models whose log-odds is a sum
of one term per feature (logistic regression, boosted stumps, Gaussian naive Bayes; 570 models). The
truth is each term's mean in the query's bin minus its mean in the other bins. Cosine with it, at
110:110 and 200:20: fitted to the model's log-odds 0.99 and 0.99; to the probability 0.93 and 0.87;
to the probability with class weights 0.93 and 0.80 (−0.062 ± 0.016 at 200:20, lower on 19 of 21
datasets, higher on none); to the log-odds recovered from the clipped probability 0.95 and 0.92, the
loss being naive Bayes (0.85 and 0.75), whose probabilities saturate. Rank correlation does not
favour the log-odds on naive Bayes (0.73 against 0.82). Models with interactions are not covered.

## 5. Thread 3 — aLIMEgn

Framing note from June 2024. **Coded and run on 2026-09-12/13, rerun from an empty cache
on 2026-10-02 after B19** — see `experiments/alimegn/` (eight registered predictions in
`PREREGISTRATION.md`, four sweeps, 500 configurations) and the write-up in
`~/Repos/clime/papers/aLIMEgn/`. The outcome is summarised at the end of this section.

**The reframing.** The CIKM paper's contribution generalises. Sampling `X_g` should not
target `P(X, y)` — the distribution that trained the black box — it should target
`P(X, ŷ)`, the distribution of the black box's *own* predictions. Those coincide only
when `f` has learned the data well. They diverge under weak labels, under-training,
distribution shift, or plain underfitting, and in exactly those cases sampling from
`P(X, y)` (the standard advice, e.g. Kleinlein et al. BMVC'22) gives you a surrogate
aligned to the wrong target. The CIKM class-balancing trick is then reinterpreted as one
concrete way of using `ŷ` to align `X_g` with `P(X, ŷ)` without access to either
distribution.

That's a cleaner and more general story than the CIKM framing, and it subsumes it.

**Matt's own open questions**, verbatim from the tex (1 and 2 are now answered below;
3 is still open):

1. Is `X_g` aligned to `P(X, y)` or just `P(X)`?
2. Should `g` be evaluated on test data drawn from `P(X, ŷ)` rather than `P(X, y)`?
3. `y` is a label in `{±1}` but `ŷ` is a probability in `[0, 1]` — does that asymmetry
   matter to the reasoning?

**Questions 1 and 2 were answered by reading the pipeline, not by experiment, and the
answers changed what there was to measure.** What follows corrects what this section used
to say.

1. `X_g` is aligned to `P(X)`. A surrogate's training labels always come from `f`, so
   "train on `P(X, ŷ)`" is automatic for the label half in *every* LIME variant. The only
   free choices are the `X`-marginal and the sample weights. (Kleinlein et al. match
   `P(X)` too — natural image statistics — not `P(X, y)`.)
2. **Every fidelity metric here already scores against `ŷ`.** `fidelity`, `Brier` and `KL`
   all compare `g` to `f`; none looks at `y`. So `evaluation data` (`'test data'` vs
   `'sample locally'`) is *not* the `P(X,y)` vs `P(X,ŷ)` contrast this section previously
   claimed — it contrasts two `X`-marginals, both labelled by `f`. That is worth measuring
   (it is E2, now done) but it is a different claim.

`y` vs `ŷ` can therefore only enter through class-conditional quantities — class weights
taken from labels or from predictions — and through a black box degraded far enough that
the two differ.

**What the experiments found** (full numbers in the Overleaf write-up; fidelity figures are
after B20, which changed how fidelity reads the SVM black boxes' class):

- **The CIKM'23 collapse belongs to the evaluation marginal.** Standard LIME's local
  fidelity varies 1.9× more along the line when scored on the test set than when scored on
  the distribution it was trained on (median 0.170 against 0.089, larger on test data in
  61/84; registered as ≥5×, so confirmed in direction, not in magnitude). Among the 66
  configurations that collapse at all (test-set variation above 0.1) it is 0.27 against
  0.10, 2.8×, smaller locally in 58/66.
- **Class weighting is a correction to that mismatch**: +0.041 fidelity on test data
  against +0.004 on the surrogate's own marginal, worst query point 0.72 → 0.92. In local
  KL every scheme that repairs the test-set score makes the own-marginal score worse (the
  CIKM scheme is better on its own marginal in only 2/84) — the trade is the signature of a
  marginal correction.
- **An explicit density ratio beats it**, using no labels: better local KL than the CIKM
  class trick in 69/84 configurations, worst query point 0.94. The effect is covariate
  shift, and the class trick is a crude proxy for the correction (rank agreement between
  the two weightings is only ρ ≈ 0.22–0.30, below the registered 0.3 away from the
  boundary).
- **The `y` vs `ŷ` axis is small**: ~3% in KL at 40% label noise, nothing under
  underfitting or imbalance, sign seed-unstable in 11/36 repeated configurations. It is
  concentrated in the piecewise-constant black box (random forest +0.037 at 40% noise,
  logistic +0.001).
- **Degrading the black box destroys the effect rather than exposing it** — the opposite
  of the framing's expectation. The marginal effect falls monotonically with label noise
  (variation 0.35 → 0.12, ρ = −0.44, p = 2e-06) and the gain from class weighting falls
  with it (+0.111 → +0.002). What is being corrected is the black box's *own* confident,
  one-sided predictions away from the boundary, and a badly fitted black box makes far fewer
  of them (neighbourhoods over 95% one class at 11% of query points at 40% noise, against
  32% clean).
- **No reversal on the truth objective** (registered as P4): `ŷ`-derived weights are better
  than `y`-derived ones at agreeing with the true labels too (129/210 vs 58/210), so the
  two objectives are not in tension.
- **Local class imbalance is the signal, global imbalance is not** (E4, registered as P7).
  Over 14 datasets × 3 model families × {natural, undersampled training data} × {normal,
  balanced training}, class weights from `ŷ` on the surrogate's own sample gain +0.027 to
  +0.041 local fidelity on test data in every cell. Class weights from `y` over the training
  set never gain by median (−0.0018 to −0.00004), and where they do anything they mostly
  hurt: on natural data they cost a median 0.018 on the five datasets whose classes are
  1.7–2:1 (worse in 27/30) and nothing on the 14:1 and 7:1 costcla sets, where the local
  scheme does nothing either. Undersampling class
  0 raises the ratio on 12 of 14 datasets, to a median of 5; the global weights then move
  the surrogate both ways — better in 14 and 16 of 42, worse in 24 and 24 — with worse
  local KL and a lower worst point. A global weight is the same at every query point, so it
  cannot follow which class a neighbourhood is short of. Measured on nearby training points
  instead of the surrogate's sample, local class weights are worth only +0.004 (from `y`)
  to +0.007 (from `ŷ`): what matters is measuring on the sample, not the label source.
- **Balanced training does not shrink the gain** (P8, refuted): it makes the sampled
  neighbourhoods less one-sided (0.313 → 0.283 on natural data, 0.304 → 0.265 undersampled)
  but the gain from `ŷ` class weights is +0.030 against a normally trained black box and
  +0.036 against a balance-trained one
  (smaller in 31/84, p = 0.25). One-sidedness alone does not set the size of the gain.
- **Methodological note.** With LIME's default kernel width, a locality-weighted score over
  the test set is barely local: the effective sample size is 69% of the test set (median
  over 14 datasets, up to 91%). "Local fidelity on test data" — CIKM'23's own instrument —
  is closer to a global score than the name suggests.

Question 3 also connects the two open threads: it is the same probability-vs-label
distinction that motivates Logit-LIME. **Logit-LIME and aLIMEgn are arguably one paper**
— "what should the surrogate be trained on, and against what should it be scored" —
rather than two.

---

## 5a. Thread 4 — CIKM'23 extended (finished 2026-11-18)

The CIKM'23 protocol on 22 datasets, six model families (thesis `projection_models`) and
three class ratios, 10 seeds, with threshold placement on the black box and on the
surrogate. Every number below is in `experiments/cikm_extended/results/numbers.txt`;
the write-up is `../papers/CIKM-2023-extra-datasets`.

- **The published gain replicates on balanced data.** 110:110: fidelity 0.81 → 0.85
  (+0.043 ± 0.007), higher on 15 of 17 datasets, none lower, all six families.
- **It fades with imbalance on the published score.** Own ratio: +0.029 on the line
  (12 higher, 5 level, 5 lower), +0.004 ± 0.005 at test points. 200:20: −0.003 on the
  line and −0.019 at test points (lower on 18 of 21).
- **The failure moves into the rare class.** LIME's balanced fidelity at 200:20 is 0.56;
  CLIME raises balanced fidelity in every setting (+0.076, +0.146, +0.158 at 110:110,
  own ratio, 200:20) on every dataset at own ratio and 200:20.
- **Where:** the gain is confined to query points whose sample is a trace to a fifth the
  other class. Samples under 1% the other class are 5%, 18% and 44% of line points at
  110:110, own ratio and 200:20. The "local" test score has an effective size of
  74–80% of the test set at the default kernel.
- **CLIME is mostly a threshold move.** Cutting LIME's surrogate at CLIME's positive
  rate gives +0.040 of CLIME's +0.045 fidelity at 110:110, and +0.148 of +0.160 balanced
  fidelity at 200:20, with LIME's coefficients. AUC moves by about 0.01.
- **Correcting the black box lowers LIME's fidelity.** 200:20, test-point queries:
  re-thresholding on validation data takes balanced accuracy 0.58 → 0.69, one-sided
  samples 46% → 7% and LIME's fidelity 0.97 → 0.76. A high fidelity for an imbalanced
  model is a sign of a one-class model.
- **Deltas on the black box:** the count-based minimax placements match validation
  re-thresholding with no held-out data (balanced accuracy 0.68–0.69 against 0.69);
  the published method moves the threshold in 57% of fits (0.62).
- **Ratio sweep (4:1 to 40:1, 13 datasets):** one-sided samples 17% → 81% and LIME's
  fidelity 0.89 → 0.99 for the plain model; 9–12% one-sided once re-thresholded.
- **Kernel width:** the published gap grows with the kernel (0.93 against 0.94 at a
  third of the default, 0.87 against 0.92 at four times it); a narrow kernel hides the
  failure from the score, not from the surrogate.
- **Deltas on the surrogate's cut (19 methods, RF and logistic, 2 seeds):** count-based
  and shape-aware methods move the cut at about 80% of line points and reach CLIME's
  balanced fidelity; none matches the kernel-weighted balanced-accuracy cut.

Robustness: 97 of the 600 main-run splits have a standardised test value beyond 50
training SDs, which stretches the sampling covariance; dropping them moves no headline
difference by more than 0.013 (`check_outliers.py`). 19 of 2.4 million explanations
failed, all in one such split, through B24.

### The explanation scored itself (explanations run, 2026-11-18)

Six surrogates on one neighbourhood sample (LIME, CLIME, Logit-LIME, Logit-CLIME, soft-label
logistic with each weighting), 5 seeds, 270 thousand explanations. Eight predictions were
committed first (`experiments/cikm_extended/PREREGISTRATION.md`): 1, 3, 4 and 7 hold, 2 and
5 in part, 6 and 8 fail.

- **Fidelity is not a property of the explanation.** With LIME's coefficients fixed, moving
  the cut takes balanced fidelity from 0.50 to 0.72 and fidelity from 0.21 to 0.97 at
  200:20 (line). So the cut-versus-fit split above is a demonstration, not a method.
- **CLIME is further from the black box's gradient than LIME** (cosine with the log-odds
  gradient at the query point; logistic regression, SVM, MLP): −0.068 at 200:20, −0.049 at
  own ratio, −0.028 at 110:110, ahead on no dataset. Logit-LIME is +0.028, +0.035, +0.011
  against LIME.
- **CLIME is less stable** across two draws of the neighbourhood: 0.79 against 0.89 at
  200:20.
- **A threshold move on the black box** (a constant shift in log-odds, so no gradient
  changes): LIME's coefficients grow ×2.2 and its top feature changes at 20% of query
  points; CLIME's at 43%; Logit-LIME's at 2%. Class weighting and SMOTE change the gradient
  itself (median cosine 0.89 and 0.88 with the plain model's).
- **Losses:** on the surrogate's own samples each weighting wins its own loss in every
  setting; on the test set CLIME wins both at 110:110. At 200:20 CLIME's Brier skill over
  a constant is 0.16 (LIME 0.60), and Logit-LIME's class-balanced skill is −0.04.
- **Which score follows the cosine with the gradient** (exploratory): fidelity least
  (Spearman +0.39 at 200:20), AUC and class-balanced Brier most (+0.70, +0.68).
- **Failed prediction, explained (`check_logistic.py`, 5 seeds, 2026-11-18):** on logistic
  regression LIME's mean cosine with the gradient is 0.96 at 200:20, not above 0.99; 12 of
  21 datasets are above 0.99 and the lowest is 0.75. The cause is too few samples, not the
  kernel: 100,000 samples give 0.988 (16 datasets above 0.99), while a wider kernel
  is worse (0.957 at twice the width, 0.916 with none). The ridge penalty costs 0.008 at
  LIME's width (0.992 on an exactly linear target) and removing it is far worse (0.63).
  Over 300 to 100,000 samples (`figures/samples.pdf`) LIME goes 0.890 to 0.988; Logit-LIME
  on 300 samples (0.961) is level with LIME on 10,000 (0.964), CLIME is behind LIME at
  every size, and what LIME still misses on 100,000 is the wide datasets.

- **Images (`run_images.py`, `explain_images.py`, 2026-11-19; predictions in
  `PREREGISTRATION_IMAGES.md`).** CIFAR-10 one class against the rest, ResNet-20 from scratch,
  16 patches, the logit stored on all 65,536 masks of 30 query images per network, so each
  surrogate's fit on every mask and the exact Shapley values are known. 60 plain networks:
  - At 5000:50 every mask is one class at 94% of query images, and there CLIME equals LIME.
  - At 4000:4000 CLIME wins balanced fidelity (0.81 against 0.67) and is further from the
    Shapley values (−0.027), less stable and further from its own exact fit.
  - Logit-LIME is closest to both truths at every ratio (+0.036, +0.045, +0.027 on LIME in
    cosine with Shapley). Most of that gap is the target: fitted to every mask LIME reaches
    0.951 and Logit-LIME 0.980.
  - Logit-LIME on 300 masks is about where LIME is on 1,000; CLIME needs about 3,000.
  - A prior shift at 5000:50 multiplies LIME's coefficients by 70 and changes its top patch
    at 9% of images (median cosine 0.998); Logit-LIME and the truths do not move.
  - Of seven predictions five hold and two hold in part: the top patch changes at 9%, not
    10%, and the logit's lead in samples does not grow with imbalance.
  - Rebalanced training on both networks at 5000:500 and 5000:50 (class weighted,
    logit-adjusted loss, oversampled; 40 networks each), and a control: the plain network
    retrained on the same data from another seed. The control's Shapley values already have
    median cosine 0.23 (ResNet-20) and 0.55 (ResNet-18) with the plain network's at
    5000:50, so the truth moves because the network was retrained. Paired against the
    control in mean cosine, the logit-adjusted loss and oversampling add between
    −0.034 ± 0.052 and +0.022 ± 0.016 over the eight settings. Class weighting adds
    −0.045 and −0.078 on the ResNet-20 and −0.296 ± 0.082 and −0.419 ± 0.072 on the
    ResNet-18, where it does not fit its training images (ROC AUC 0.978 and 0.795 against
    1.000; test 0.938 and 0.717 against 0.976 and 0.909): another model, so another
    explanation. Oversampling hardly corrects the network (balanced accuracy 0.54 from
    0.52 and 0.63 from 0.63 at 5000:50). Every surrogate follows the network
    (`tables/images_rebalanced.tex`, `figures/images_retrained.pdf`).
  - **A patch explanation describes one training run.** Seed against seed, median cosine of
    the Shapley values at 4000:4000, 5000:500, 5000:50: ResNet-20 from scratch 0.71, 0.50,
    0.23; fine-tuned ResNet-18 0.84, 0.78, 0.55.
  - On the logit-adjusted networks, where CLIME has two classes to weight, it is again
    further from the Shapley values than LIME (−0.027; −0.058 on the ResNet-18) and
    Logit-LIME closer (+0.017; +0.035).
  - Fine-tuned ImageNet ResNet-18 (60 networks): the logit surrogate's lead is larger and
    grows with imbalance (+0.060, +0.060, +0.143 on LIME in cosine with Shapley; 0.92
    against 0.78 at 5000:50), Logit-LIME on 300 masks matches LIME on 3,000 at 5000:50,
    and CLIME is worse than LIME at every ratio. The prior shift changes LIME's top patch
    at 16% of images and CLIME's at 25%, and leaves 45% of neighbourhoods one-sided
    against the ResNet-20's 60%. Predictions 5 and 6, which held only in part on the
    ResNet-20, hold in full on this network.
  - KernelSHAP (the `shap` package, feature selection off, same 1,000 runs; added after
    the results above, no prediction registered). On the probability it is no closer to
    the Shapley values of the logit than LIME (−0.014, −0.006, −0.001 on the ResNet-20;
    −0.023, −0.026, −0.044 on the ResNet-18), and a prior shift at 5000:50 grows its
    coefficients 69-fold and changes its top patch at 15% of images. The exact Shapley
    values of the probability have cosine 0.75 with those of the logit on the ResNet-18
    at 5000:50. On the logit it estimates the Shapley truth itself (0.99 on 1,000 masks),
    does not move, matches Logit-LIME against the leave-one-out effects on the ResNet-20
    and leads on the ResNet-18 (0.65, 0.63, 0.59 against 0.58, 0.55, 0.54). The output
    explained matters, not the explainer.

Not done: a ground truth for the tree models and k-NN.

---

## 6. Bugs and rough edges

All verified by running the code, not by reading it. Ordered by how much they'd cost you.

> **B1–B14 were all fixed on 2026-08-07** and each has a regression test. B10 was found
> while verifying the others and was fixed last, once it became clear the pre-registered
> taxonomy experiment could not be run on top of nondeterministic sampling.
>
> The fixes were checked against a before/after snapshot of the paper's configurations
> run in serial mode. **All four Gaussian configurations are bit-identical**, and both
> Breast Cancer configurations produce the *same set* of query points. See "Effect on
> published results" at the end of this section.

### B1 — the package doesn't install. `setup.py`, `clime/data/*` — **FIXED**

Three files are named `__init__,py` — **comma instead of dot**:

```
clime/data/loaders/__init__,py
clime/data/utils/__init__,py
clime/data/tests/__init__,py
```

Editable installs survive by accident (PEP 420 namespace packages). `find_packages()`
does not, so `clime.data.loaders` and `clime.data.utils` are **absent from a built
wheel** — confirmed by building one. Anyone doing a real install gets
`ModuleNotFoundError` on `import clime`.

This means **the Colab badge in `README.md` is dead**, because cell 1 of the notebook
runs `pip install git+https://github.com/mattclifford1/CLIME` on Colab. It has been
broken since the loaders were split out (`7482111`, June 2023) — i.e. for the entire
period after the paper was submitted.

**Fixed** by renaming to `__init__.py`. `find_packages()` now reports
`clime.data.loaders`, `clime.data.utils` and `clime.data.tests`, and they appear in a
built wheel. The Colab badge is still commented out in the README until the fix is
pushed to GitHub, since Colab installs from the remote.

### B2 — `'Logistic balanced training'` trains anti-balanced. `clime/data/utils/costs.py` — **FIXED**

`get_instance_class_weights` builds `Y = concat(y, 1-y)`, putting the class-1 indicator
in column 0, then dots it with `class_weights = [w_class0, w_class1]`. The weights come
out **swapped**. Measured on 8:2 data:

```
class weights [w0, w1] = [1.0, 4.0]
instance weight for y=0  -> 4.0     # majority gets the minority's weight
instance weight for y=1  -> 1.0
```

So the model up-weights the majority class. Only `logistic_balanced_training` reaches
this path; `random_forest_balanced_training` and `SVM_balanced_training` pass sklearn's
`class_weight='balanced'` instead and are correct — note `random_forest.train()` has a
`balanced_training` branch that is dead code, since its wrapper never sets the flag.
Inconsistent and misleading either way.

**Fixed** by rewriting `get_instance_class_weights` on top of sklearn's
`compute_sample_weight('balanced', y)`, which removes the hand-rolled label matrix
entirely. All three balanced-training wrappers now go through the same
`balanced_training=True` path; because the weights are numerically identical to
sklearn's `class_weight='balanced'`, Random Forest and SVM predictions are unchanged
(verified). The visible effect is on `'Logistic balanced training'`: on 300:60 Gaussian
data the black box's **balanced accuracy rises from 0.833 to 0.905** while overall
accuracy is flat (0.944 → 0.942) — exactly the trade balancing is meant to make.
Tests: `clime/data/tests/test_costs.py`.

### B3 — class-balanced fidelity metrics truncate their weights. `clime/evaluation/faithfulness.py` — **FIXED**

`weights = data['y'].copy()` inherits `int64` from the labels, then float weights are
assigned into it and silently floor. Measured on 7:3 data: minority weight `2.333` is
stored as `2`.

Affects `'fidelity (class balanced)'` and `'fidelity (local and balanced)'`. Not used in
any paper figure (those use `'fidelity (local)'`), but any result using them is wrong.

**Fixed** — weights are now built in a fresh float array. On imbalanced (300:60) data
`'fidelity (class balanced)'` moves from 0.7255 to 0.6638. On balanced data there is no
change, since every weight is 1.0 either way.
Test: `test_class_weights_are_not_truncated`.

### B4 — `get_explanation()` fails for the logit surrogate. `clime/explainer/BLIMEY.py` — **FIXED**

```
normal        -> [-0.187, -0.209]
logit         -> IndexError: too many indices for array: array is 1-dimensional
logistic reg  -> [2.764, 2.888]
```

`logit_ridge.fit` targets a 1-D `y[:, 1]`, so `coef_` is 1-D and `coef_[0, :]` blows up.
Blocks all feature-importance work on Logit-LIME.

**Fixed** with `np.atleast_2d(self.surrogate_model.coef_)[0, :]`. All explainers now
return one finite importance per feature. Note the surrogates' coefficients live on
**different scales** (probability, logit, log-odds) — they are not directly comparable
and a longer write-up needs to say how it normalises them.
Test: `clime/explainer/test_explanations.py`.

### B5 — every plot is hard-clipped to [0, 1]. `clime/utils/plots.py` — **FIXED**

`_heatmap_interpolate` clips `zi` to `[0,1]` with `vmin=0, vmax=1`;
`plot_multiple_bar_dicts` and `plot_line_graphs` default `ylims=[0,1]` and only ever
expand. Correct for fidelity/accuracy, actively destructive for Brier score (~0.02,
invisible) and log loss (unbounded, clipped away). **This is what made the June 2024
Logit-LIME comparison look like a null result.**

**Fixed** by adding `clime.evaluation.METRIC_RANGES`, which declares a fixed display
range for bounded metrics (fidelity → `(0, 1)`, spearman → `(-1, 1)`) and `None` for
unbounded ones (Brier, log loss, KL). Line, bar and heatmap plots look the metric up and
either pin the axis or scale it to the data. Subplots showing the *same* metric still
share a scale, so comparisons between explainers stay honest.

The mutable `ylims=[0, 1]` defaults were a second, worse bug: Python reuses that list
across calls, so one plot with a score of 5.0 permanently rescaled every later plot in
the session. All such defaults are now `None`.
Tests: `clime/utils/test_utils.py`.

### B6 — a metric key is unreachable. `clime/evaluation/__init__.py` — **FIXED**

```python
'fidelity (query probs)':       query_probs_fidelity,
'fidelity (local query probs)': query_probs_fidelity,   # should be query_probs_local_fidelity
```

`query_probs_local_fidelity` is defined, exported, and never callable from the pipeline.
Selecting the "local" variant silently runs the global one. These metrics implement the
"classes = above/below the query point's probability" idea (also in
`'bLIMEy (cost sensitive sampled - probs)'`, via
`costs.weights_based_on_class_either_side_of_prob`) — an unwritten-up variant that
redefines the class split relative to `q` instead of at 0.5. Worth revisiting under the
aLIMEgn framing.

**Fixed** — the key now points at `query_probs_local_fidelity`. Selecting it changes the
score materially (0.854 → 0.680 on the Gaussian config), confirming the two metrics were
never the same thing.
Test: `test_local_query_probs_metric_is_actually_local`.

### B7 — `get_points_between_class_means` normalises by the wrong quantity. `clime/evaluation/key_points.py` — **FIXED**

`gradients /= np.sum(gradients)` divides the mean-difference vector by the **sum of its
components**, not its norm. If the components roughly cancel — which happens whenever the
class means differ in opposite directions across features — the denominator approaches
zero and the query-point line's scale explodes. Constructed a case with exactly
cancelling components: **every query point comes back `nan`**.

**Fixed** with `np.linalg.norm(gradients)`, plus an explicit exception when the two class
means coincide. Two things worth knowing:

- The normalisation constant **cancels out** of the resulting query points (scaling
  `gradients` by `c` scales the `min_`/`max_` solve by `1/c`), so the line is unchanged
  wherever the old code didn't blow up. Verified to 1e-16.
- `np.sum(gradients)` could be **negative**, which silently *reversed the direction* of
  the line. The orientation is now canonical: always class 0 → class 1. Breast Cancer is
  one of the datasets whose line was reversed — see "Effect on published results".

Tests: `test_between_class_means_survives_cancelling_means`, `..._line_spans_the_data`,
`..._identical_means_raises`.

### B8 — dead / stale code — **FIXED**

- `clime/pipeline/multiple_runs.py::get_avg` reads `opts['class samples']`; the key has
  been `opts['data params']['class_samples']` since the June 2023 refactor. It raises
  `KeyError` on any current config. `clime/main.py` calls it, so **`clime/main.py` is
  broken**. `todo.txt` has flagged this for over two years.
- `clime/evaluation/average_score.py::get_avg_score` is imported but never registered;
  its `explainer_generator(clf, data_dict, query_point=...)` call signature no longer
  matches `explainer_generator.__call__(clf, train_data, test_data, query_point)`. It
  would fail if wired back in.
- `clime/explainer/LIME.py::LIME` (the reference implementation) references an
  unimported `clime` and a commented-out `LimeTabularExplainer` import.
- `clime/models/QDA.py` is commented out of the registry.
- `Untitled.ipynb` is a scratchpad from the July 2023 logit derivation. Superseded by
  `logit_regression.py`. Safe to delete.
- `.ipynb_checkpoints/` and `__pycache__/` are on disk but correctly gitignored — they
  are stale build artefacts from 2023 and can be cleared.

**Fixed** — deleted `multiple_runs.py`, `average_score.py`, `main.py`, `Untitled.ipynb`,
the unfinished reference `LIME` class and `.ipynb_checkpoints/`, and dropped the now-dead
imports from `clime/pipeline/__init__.py` and `clime/evaluation/__init__.py`. `QDA.py` is
left in place — it is a real model that just needs re-enabling, not dead code.

### B9 — `freezeargs` mutates its caller's dict — **FIXED**

`recursive_freeze` assigns `value[k] = recursive_freeze(v)` into the original dict before
wrapping it. Callers' `opts` come back with `frozendict`/`tuple` values. Combined with
`@cache`, this makes stale results after a code edit easy to get in a notebook (restart
the kernel when comparing before/after a change).

**Fixed** — `recursive_freeze` now builds new containers instead of freezing in place, so
callers keep their plain dicts. The cache still cannot see code changes, so restarting the
kernel when comparing before/after an edit is still necessary.
Tests: `test_freezeargs_does_not_mutate_the_caller`, `test_freezeargs_result_is_hashable`.

### B10 — results are not reproducible with `parallel_eval=True` — **FIXED**

Found while verifying the fixes above. Running the *same* configuration with the *same*
code twice gives different numbers:

```
Gaussian | bLIMEy (cost sensitive sampled)        max|Δ| = 2.2e-03
Breast Cancer | bLIMEy (normal)                   max|Δ| = 5.6e-03
logistic-balanced-training                        max|Δ| = 3.6e-03
logit-explainer                                   max|Δ| = 6.3e-04
```

`bLIMEy._sample_locally` draws its 10 000 samples from the **global** numpy RNG, which is
seeded once at `import clime`. Results therefore depend on how many draws happened
before — and under `multiprocessing`, on which worker handles which query point.

A single serial sweep is deterministic, but the scope is narrower than that sounds: the
same configuration run from a differently structured script drifts at the third decimal,
because the preceding draws differ. `key_points.get_local_points` has the same problem, so
`evaluation data: 'sample locally'` **and the Logit-LIME diagnostic** are both affected
(measured: saturation 65.9% vs 65.6%, gap 0.044 vs 0.042 for the same configuration).

The effect is small (~1e-3, well below the effects the paper reports, which are ~0.1–0.4)
so **no conclusion in the paper is at risk**. But the exact figures cannot be regenerated,
and it makes small effects — precisely the regime the Logit-LIME comparison lives in —
impossible to distinguish from noise.

**Fixed on 2026-08-07**, as part of the pre-registered taxonomy experiment — a study whose
effects sit at the same order of magnitude as this noise cannot be run on top of it.

`clime/utils/seeding.py::rng_from_point` derives a generator deterministically from the
query point itself, so the draw no longer depends on scheduling or on how many draws came
before. `hashlib.sha256` rather than `hash()`, which is salted per process and would break
reproducibility across runs:

```python
digest = hashlib.sha256(point.tobytes() + str(salt).encode()).digest()[:8]
rng = np.random.default_rng((int(clime.RANDOM_SEED) + int.from_bytes(digest, 'big')) % (2**63))
```

Both draw sites use it: `BLIMEY._sample_locally` (`salt='surrogate training sample'`) and
`key_points.get_local_points` (`salt='local evaluation sample'`). **The two salts must
differ.** With a shared salt both sites derive the same generator from the same query
point and return the *same points*, so every surrogate would be evaluated on its own
training sample and every fidelity score would be optimistic.

This re-bases the exact figures in the repo, as anticipated — the shifts are ~1e-3, two
orders of magnitude below the effects the paper reports, so no conclusion changed.
Tests: `test_sampling_is_reproducible_regardless_of_order`,
`test_different_salts_give_different_draws`, `test_different_query_points_give_different_draws`.

A related trap surfaced with it: `freezeargs` wraps the cached function without carrying
`cache_clear` across, because `functools.cache` exposes it on the object rather than in
`__dict__`, so `@wraps` does not copy it. There was no way to invalidate the pipeline cache
when something *outside* the options dict changed — which the kernel-width sweep needs, as
the kernel width is a module constant, not an option. Fixed by explicit passthrough, with
`test_freezeargs_preserves_cache_control`.

### B15 — the explainers described opposite classes — **FIXED**

Found by comparing explanations rather than fidelity. `get_explanation()` took row 0 of
`coef_` for every surrogate, but the layouts differ:

| explainer | `coef_` | row 0 is |
|---|---|---|
| `bLIMEy (normal)` | (2, D), one row per class | **class 0** |
| `bLIMEy (logit)` | (D,), regresses class 1 alone | **class 1** |
| `bLIMEy (logistic regression)` | (1, D) | **class 1** |

So standard LIME reported class-0 importances and the others class-1 — **every feature's
sign inverted between them**. On Gaussian/logistic: `[-0.224, -0.255]` against
`[+2.63, +2.94]`. Any comparison of explanations across explainers was silently reversed.

The earlier B4 fix (`np.atleast_2d(coef_)[0, :]`) made the logit surrogate *run* without
noticing the two layouts disagree about what row 0 holds. Now `[-1, :]`, which is class 1
under both. **No previously reported number changed** — every result in the paper comes
from `predict_proba`, not from coefficients, which is exactly why it survived so long.
Tests: `test_explanations_all_describe_the_same_class`,
`test_logit_surrogate_recovers_a_logistic_black_box`.

### B16 — the locality kernel underflows to all-zero weights — **FIXED**

Exposed by adding datasets with large raw feature magnitudes (Heart Failure ~8e5), but
**latent since before them**: the pre-existing Credit Scoring 1 (~6e4) has the same
property. The kernel width is `0.75*sqrt(D)` in *raw feature units*, so when the data is
not standardised every distance dwarfs it, `exp(-d^2/k^2)` underflows to zero for every
sample, and sklearn raises `ZeroDivisionError: Weights sum to zero` from inside
`Ridge.fit`. It only surfaced now because the pipeline permutation test does not
standardise, and no previously registered dataset had a large enough scale.

`weights_based_on_distance` now falls back to uniform weights with a warning when the
whole kernel underflows — an all-zero kernel carries no locality information, so uniform
is the honest fallback. The real fix for a caller hitting this is to standardise; all
sweeps in this study do. Tests:
`test_distance_weights_survive_an_unstandardised_feature_scale`,
`test_distance_weights_are_unchanged_on_a_normal_scale`.

### B17 — the scikit-learn 1.2.2 incompatibility — **DIAGNOSED AND FIXED, stack upgraded**

> **Upgraded on 2026-08-10** to python 3.13 / scikit-learn 1.9.0 / numpy 2.4.6 / scipy
> 1.18.0, and everything re-run. The diagnosis below was the first of **six** latent bugs,
> all of them real defects that 1.1.3 never exercised:
>
> 1. six model classes never stored their `data` init argument (the diagnosis below)
> 2. `random_forest` accepted `fit_intercept`, copy-pasted from the logistic model and
>    silently ignored — a forest has no intercept. Removed.
> 3. `bagged_logistic` used `base_estimator=`, renamed to `estimator=` in sklearn 1.2 and
>    removed in 1.4
> 4. the synthetic loaders passed `n_samples=[n, n]` as a **list**; sklearn's parameter
>    validation accepts an int or a tuple and rejects a list
> 5. Sonar, Abalone Gender and Ionosphere returned `y` as `dtype=object`; sklearn now
>    reports "Unknown label type: unknown". Fixed centrally in `check_data_dict` so every
>    loader is covered, and only when the values are genuinely integral
> 6. LDA and QDA **raise** on rank-deficient covariance where 1.1.3 silently fitted an
>    ill-defined model. Both now fall back to regularisation (LDA to `lsqr` with automatic
>    shrinkage, QDA to an escalating `reg_param`), so wide datasets such as Arrhythmia
>    still produce results
>
> Items 2, 4 and 5 were pre-existing defects unrelated to the upgrade. Item 6 means some
> old QDA and naive Bayes numbers came from a regime scikit-learn now refuses to compute —
> the 14 "degenerate" configurations were the visible part of that.
>
> **QDA is now simply unavailable on Arrhythmia** (279 features, 144 samples in the
> smaller class). sklearn checks the rank of the empirical covariance *before* applying
> `reg_param`, so no amount of regularisation helps — the escalating fallback fails at
> every level and the configuration is recorded as an error. On 1.1.3 it produced a
> result: 100% saturation and an advantage of 0.00, i.e. garbage. Refusing is the more
> honest outcome, but note the consequence — the new results have one fewer QDA
> configuration than the old ones, and it is not a like-for-like row.
>
> `astropy`, `python-picard` and `adjustText` were dropped: imported nowhere in the repo.

`todo.txt` has carried "fix incompatibilty with scikit-learn==1.2.2" since 2023 with no
diagnosis. It is one bug, and it is not subtle once seen:

```
AttributeError: 'logistic' object has no attribute 'data'
  sklearn/base.py in _validate_params -> get_params -> getattr(self, key)
```

Eight model classes **subclass** sklearn estimators and add a `data` argument to
`__init__` — `logistic`, `random_forest`, `SVM`, `QDA`, `MLP_simple`, `gradient_boosting`,
`logistic_regression`, `logit_ridge`. sklearn's `BaseEstimator.get_params()` reads the
`__init__` signature and does `getattr(self, name)` for every parameter it finds, so it
looks for `self.data`, which is consumed by `train()` and never stored.

This is a real violation of sklearn's estimator contract — `__init__` parameters must be
stored unmodified under the same name — that 1.1.3 simply never exercised. **sklearn 1.2
began calling `_validate_params()` from `fit()`**, and `_validate_params` calls
`get_params`. Nothing about our maths changed; a latent API violation started being
checked.

**How deep does it go?** Not deep. Neutralising only `get_params` (a diagnostic monkey
patch, not a fix) is enough to run the full pipeline under **scikit-learn 1.9.0 and numpy
2.4.6** on python 3.13. `fat-forensics`, `lime` and `shap` all install and import on that
stack too. So "we cannot upgrade" is false as an engineering claim.

**The real reason not to upgrade is that it moves the numbers.** Same configuration,
pinned versus modern:

```
pinned  (sklearn 1.1.3, numpy 1.24): 0.00304427 0.00296552 0.0032939  0.00368762
modern  (sklearn 1.9.0, numpy 2.4 ): 0.00304353 0.00297267 0.00327164 0.00365696
max abs diff 3.8e-05    max relative diff 1.0e-02
```

A 1% relative shift is harmless against the effects the paper reports (ratios of 1.5x to
10^5), but it is *not* zero, and re-basing means re-running all 1,491 configurations and
re-checking every number in the paper. That is a deliberate choice to make between
projects, not something to do incidentally.

**If you do upgrade**, the fix is to stop subclassing and use composition — a model that
*has* an sklearn estimator rather than *is* one. `clime/models/log_odds_families.py::_sklearn_model`
already does exactly this and needs no change; the eight older classes are the work.

### B11 — `log loss` is cross-entropy, not KL — **FIXED**

`log_loss_score` computes the cross entropy `H(y, p)` between the black box's
probabilities and the surrogate's. Its minimum is `H(y)`, not zero, and that floor is
often most of the number. Measured on the logistic black box: floor **0.111 of a reported
0.132 — 84%**, compressing a genuine 24 500x difference between surrogates into an
apparent 1.19x.

**Fixed** by adding proper KL divergence metrics — `'KL divergence'` and
`'KL divergence (local)'` — which are zero exactly when the surrogate reproduces the black
box. `'log loss'` is kept (the cross entropy is sometimes what you want) but its docstring
now states the floor. The pre-existing `'KL'` key was renamed
`'mutual information (RBIG)'`, which is what `rbig_kl` actually computes — it estimates
mutual information via RBIG, not a divergence, and having it sit next to a real KL metric
under the name "KL" was misleading.

### B12 — the logistic-regression surrogate crashes far from the boundary — **FIXED**

`bLIMEy (logistic regression)` thresholds the black box's probabilities and fits sklearn's
`LogisticRegression`. Away from the decision boundary the black box predicts a single
class over the whole neighbourhood, and sklearn raises
`ValueError: This solver needs samples of at least 2 classes`. This **took down the entire
experiment sweep** partway through.

The failure regime is exactly the one this project studies: high-confidence regions far
from the boundary. `pytest` missed it because the existing fixtures happen to place every
query point where both classes appear locally.

**Fixed** — the surrogate now detects the single-class case and falls back to a constant
predictor (zero coefficients, constant probability) instead of raising.
Test: `test_explainer_builds_far_from_the_boundary`, parameterised over every registered
explainer.

### B13 — query-probability weighting produces all-zero weights — **FIXED**

Found by the test written for B12. `bLIMEy (cost sensitive sampled - probs)` weights
samples by which side of the *query point's* probability they fall on. In a saturated
neighbourhood every sample sits at the same probability as the query point, so nothing
lies to either side, every weight comes out zero, and the ridge fit dies with
`ZeroDivisionError: Weights sum to zero`.

(The proximate cause is that `np.round(0.5)` is `0` under banker's rounding, so exact ties
are assigned to *neither* side rather than one.)

**Fixed** — `weights_based_on_class_either_side_of_prob` now detects the degenerate case,
warns, and falls back to uniform weights. The tie-assignment rule is left alone
deliberately: changing it would alter the semantics of an existing metric.

### B14 — the SVM black box is badly misconfigured — **FIXED**

`clime/models/svm.py` hard-coded `gamma=2`, an extremely wide RBF kernel for standardised
data with more than a couple of features. Measured test accuracy:

```
Breast Cancer   0.626      (majority class rate ~0.63)
Pima Diabetes   0.654      (majority class rate ~0.65)
Banknote        0.998
Gaussian        0.920
```

So on the two higher-dimensional datasets the SVM was at chance, emitting a near-constant
probability (~0.63, s.d. 0.0005 within a neighbourhood). Any result using the SVM on those
datasets was meaningless — both surrogates trivially fit a constant.

**Fixed** to sklearn's default `gamma='scale'`. Accuracies become 0.925 / 0.957 / 1.000 /
0.779. Does not affect any published figure: the CIKM paper uses a random forest.

### Effect on published results

Before/after snapshots of the paper's configurations, run in **serial** mode so the
comparison isn't confounded by B10:

| configuration | before | after | verdict |
|---|---|---|---|
| Gaussian μ=±1, standard `w_x` | 0.949500 | 0.949500 | identical |
| Gaussian μ=±1, class balanced `w_xc` | 0.976112 | 0.976112 | identical |
| Gaussian μ=±3, standard `w_x` | 0.999992 | 0.999992 | identical |
| Gaussian μ=±3, class balanced `w_xc` | 0.999992 | 0.999992 | identical |
| Breast Cancer, standard `w_x` | 0.839371 | 0.834625 | same query points, order reversed |
| Breast Cancer, class balanced `w_xc` | 0.962554 | 0.963615 | same query points, order reversed |

All four synthetic configurations are bit-identical. For Breast Cancer the *set* of query
points is identical (max difference 0.0) but B7 reversed the traversal direction, so
query point 0 is now the one that used to be 19. Because the surrogate at each point draws
from the shared global RNG (B10), visiting them in the other order shifts each score by
~5e-3 — the same magnitude as B10's run-to-run noise, and two orders of magnitude below
the ~0.4 fidelity drop the paper reports.

**If you regenerate Figure 3(a) (Breast Cancer), its x-axis will be mirrored** relative to
the published version. The curve's content is unchanged. The published PNGs in
`experiments/figs/sampling/` have not been touched.

### B18 — feature names never reached the test split. `clime/data/processing/downsample_data.py` — **FIXED**

Found on 2026-08-14 while building the worked explanation example for the Logit-LIME paper
(§4), which needs to name the features it lists.

`proportional_split` copies a key into the test split only when its value is a numpy array
with one row per instance. `feature_names` is a list, so **every** loader that sets it
before splitting — Banknote, Wheat Seeds, Abalone Gender, Sonar, Diabetes, the costcla
loaders, the `.npz` exports and Iris, i.e. all of them — kept its names in `train_data` and
lost them from `test_data`, where `check_data_dict` then filled in `feature 0 … feature n`.
Explanations are labelled from the *test* split, so the names were never visible where they
were wanted, and the failure is silent: generic names look like a dataset that simply has
none. `description` and any non-per-instance `costs` were dropped the same way.

Fixed centrally rather than per loader: `proportional_split` now carries every key that is
*not* a per-instance array into the test split as well, copied rather than shared. Breast
Cancer and Wine were additionally discarding sklearn's names outright, and now pass them
through like the other loaders.

Nothing numerical changes — feature names take no part in any fit — but the Logit-LIME
paper's Table 3 lists *worst texture*, *radius error* and so on rather than *feature 21*,
*feature 10*. Tests: `test_both_splits_describe_the_same_features` (over every registered
dataset), `test_named_datasets_keep_their_names`.

### B19 — `'bLIMEy (cost sensitive class)'` weighted by the test split's class balance. `clime/explainer/BLIMEY.py` — **FIXED**

Found on 2026-10-02 while reviewing the aLIMEgn sweeps (`ALIMEGN-REVIEW.md`, A1).

`class_weight_data` is documented, in the registry comment and in
`clime/explainer/README.md`, as weighting each sampled point by the inverse class frequency
of the black box's **training** data. `bLIMEy` never stored the training split: the pipeline
passes `train_data`, `bLIMEy.__init__` swallowed it in `**kwargs`, and the weights were
computed from `self.test_data`, the only data dict it kept.

`proportional_split` gives both splits the same class proportions, so on unmodified data
the two balances agree to within rounding and nothing visible happened. They part company as
soon as the training split is rebalanced, which is exactly the case the scheme exists for:
on Gaussian data with class 0 undersampled to 20% the training set is 40:200 and the weights
should be [5, 1]; the test set is still 200:200, and the weights applied were [1, 1].

Fixed: `bLIMEy` takes `train_data` and `class_weight_data` reads it, raising rather than
substituting the test split when it is absent. Tests:
`test_data_class_weights_come_from_the_training_split` (which also checks that the test
split's balance plays no part) and `test_data_class_weights_refuse_to_guess_the_training_split`.
Both fail on the old code.

**Effect.** The CIKM paper does not use this scheme, and Logit-LIME does not either. In
aLIMEgn every sweep was rerun from an empty cache; the other five weighting schemes came
out bit-identical, and the global scheme moved by at most 0.05 in local fidelity on natural data, where the two
splits share a balance. The grid sweep, on balanced synthetic data, was bit-identical.
Where it mattered is the undersampled cells, which decide P7. There the global scheme had
been a near no-op (better than standard LIME in 9/42 in both cells, median −0.0001 and
−0.0005); with the training balance it applies weights of median 5:1 and moves the
surrogate both ways (better in 15/42 and 18/42, median −0.0018 and −0.0010, local KL worse;
after B20 changed the SVM rows, 14/42 and 16/42, median −0.0012 and −0.0018). P7's verdict
is unchanged, but it is now a test: before, the global column applied the natural test-split
balance in every cell, so undersampling never reached it.
On degraded black boxes the global scheme improves 29/210 rather than 19/210.


### B20 — fidelity compared the surrogate with `SVC.predict`, not with the probabilities it was fitted to. `clime/evaluation/faithfulness.py` — **FIXED**

Found on 2026-10-02 in the Logit-LIME review (`LOGIT-LIME-REVIEW.md`, R7).

`_get_preds` took the black box's class from `black_box_model.predict(X)`. For an `SVC` with
`probability=True`, `predict` is the sign of the decision function, while `predict_proba`
comes from a Platt model that sklearn fits by internal cross-validation. The two disagree,
by an amount that depends on the dataset. On 2,000-point local samples it is 0.5% of points
on Pima, 1.2% on Breast Cancer, 1.7% on Banknote, 2.4% on Gaussian, 6% on Ionosphere and 18%
on Abalone Gender, and 57% at one Abalone query point (means over the 20 query points of
`predict != argmax(predict_proba)` on `get_local_points(test, q, 2000)`). Every surrogate is fitted to
`predict_proba`, and the paper defines fidelity through f(x) − ½. A surrogate that
reproduced the SVM's probabilities exactly therefore scored below 1.

Fixed: `black_box_class(model, X)` is the argmax of `predict_proba`, and `_get_preds` uses
it. The argmax, rather than p ≥ ½, keeps sklearn's tie rule. Checked on 6 datasets × all 20
registered black boxes, 61,664 points each: `predict` equals the argmax exactly for 18 of
the 20, so every fidelity number for those is bit-identical. `p ≥ ½` would also have moved
the two random forests, which have exact 0.5 vote fractions (230 and 210 points), and Bayes
Optimal, whose unnormalised rows (B21) can put p1 below ½ for the argmax class. Only
`'SVM'` and `'SVM balanced training'` move, with model balancer `'none'` or
`'boundary adjust'`. Under `'probability adjust'` every black box moves, because that
wrapper's `predict` is the unadjusted class and its `predict_proba` the reweighted one. No
stored result uses it. Tests:
`test_fidelity_reads_the_black_box_probabilities_not_predict`,
`test_black_box_class_keeps_sklearns_tie_rule` and
`test_black_box_class_matches_predict_where_sklearn_agrees`.

**Effect.** The CIKM paper uses a random forest and is unchanged. aLIMEgn's SVM rows (the
marginal and balance sweeps) were recomputed by that thread; no registered verdict moved
(see B19 and §5). In Logit-LIME only the SVM rows of four files change, recomputed
by `experiments/logit_lime/sweeps/patch_b20_svm_fidelity.py`. Pre-fix copies are in
`results/archive/pre-B20/`, and Brier and KL reproduce exactly in every recomputed row.

| SVM rows | configurations | mean change in config-mean fidelity, test / local | points moved, test / local | Logit-LIME vs standard sign flips, test / local |
|---|---|---|---|---|
| registered | 14 | +0.007 / +0.012 (largest 0.08 / 0.15) | 50% / 56% | 1 / 2 |
| full grid | 71 | +0.002 / +0.007 | 58% / 48% | 3 / 6 |

Numbers in the write-up that moved: the CIKM-protocol count, 102 → 103 of 168 (p 7e-8 →
5e-8), and 858 → 859 of 1,201 on the full grid; configurations where Brier and fidelity
disagree on sign, 52 → 51; local-sample fidelity p 0.55 → 0.47; and the null explainer,
mean local fidelity 0.837 → 0.838, perfect mean *test-data* fidelity in 8 → 7 configurations
(Credit Scoring 1 | SVM drops out; the local-sample count stays at 10), ≥ standard LIME at 46.0% → 45.8% of the 1,680 points with a gradient truth. In the prose, the share of all-perfect points whose cosines span more than 0.2 goes 19% → 20%. In the tables: the
fidelity-proxy table's local-sample row, tracks +0.28 → +0.27, blind 19.0% → 19.2%, crowns
24/50/80 → 23/51/80; its test-data blind share 13.8% → 13.1%; and the 2×2 table's group C
fidelity difference, local / test, +0.0020 / +0.0060 → +0.0028 / +0.0072. The third registration's
blind 70 configurations contain no SVM, so P5–P7 are unchanged; P8–P10 keep their verdicts.

Not changed, and worth knowing: `bLIMEy._sample_locally` still sets
`sampled_data['y'] = black_box_model.predict(X)`, which the CIKM class weights count, while
the instance weights use `np.round(p)`. For the SVM the two disagree. That belongs to the
aLIMEgn thread, which has flagged it.


### B21 — Bayes Optimal returns unnormalised probabilities in high dimensions. `clime/models/bayes_optimal.py` — **OPEN**

Found on 2026-10-02 by the review of the soft-label sweep. `Guassian_class_conditional.predict_proba`
normalises the two class densities with `sklearn.preprocessing.normalize(norm='l1')`. When
both densities underflow, which happens far from both means in high dimensions, `normalize`
leaves any row whose l1 norm is below 10·eps unscaled, so the rows no longer sum to 1, or
they are [0, 0]. A surrogate that models column 1 alone then predicts p0 = 1 − p1 ≈ 1
against a "black box" of ≈ 0, which gives a Brier score near 1 and a negative KL.

Scope, measured on the soft-label sweep: 24 Bayes Optimal configurations of the full grid
have Brier > 0.3 or negative KL, 3 of them on registered datasets (Sonar, Ionosphere, Direct
Marketing) and the rest on wide data (Arrhythmia, Digits, SPECTF, MakeClf d ≥ 30, Gauss
d30, …). The stored standard LIME and Logit-LIME rows for those configurations are equally
meaningless: in `results_gradient_truth_full.json`, Logit-LIME's mean local Brier is 0.94–1 there (1 − 2e-9
where every point is affected).
Every Bayes Optimal number is affected where this happens: the gradient-truth table's
Bayes optimal row, group B's counts that include it, the third registration's blind
extension (P5–P7), the fifth registration's N5, and the Taylor and fidelity sweeps. The
sixth registration's S5 verdict does not depend on it (61% without Bayes Optimal, against a
registered 85%).

Fix, not applied here: compute in log space,
`softmax(column_stack([multivariate_normal.logpdf(X, m, c) for m, c in ...]), axis=1)`.
This matches the old output to 2e-16 on rows that were already normalised. Then rerun the
Bayes Optimal rows of every file that holds them and recheck the numbers listed above.

### B22 — top-1 scores an all-zero explanation as naming feature 0. `experiments/logit_lime/sweeps/sweep_gradient_truth.py` — **OPEN**

`top1 = argmax(|c|) == argmax(|truth|)` with c all zeros (the one-class fallback of the
hard-label surrogate, B12) returns feature 0, so the point counts as a hit whenever feature
0 is the true top feature. Cosine and rank ρ are also NaN at these points. The counts below
are points with a NaN cosine, which for standard LIME include 1 registered and 22 full-grid
points whose coefficients are not zero but whose cosine underflowed. The soft-label
sweep records NaN there; `sweep_taylor.py` records 0.0, a miss. Effect on the stored
gradient-truth results, mean over configurations as stored → with those points excluded:

| | NaN-cosine points | standard | Logit-LIME | hard-label |
|---|---|---|---|---|
| registered (154) | 23 / 27 / 212 | 0.689 → 0.693 | 0.768 → 0.765 | 0.658 → 0.675 |
| full grid | 205 / 233 / 2,052 | 0.637 → 0.643 | 0.759 → 0.760 | 0.574 → 0.635 |

On the registered grid the hard-label surrogate stays the lowest of the three, so its
ranking holds, but the write-up's pooled "top-1 0.66 against 0.77" changes either way: 0.64
against 0.76 counting those points as misses, 0.69 against 0.77 excluding them (standard
LIME 0.69 too). Pick one convention, NaN or a
miss, apply it in `sweep_gradient_truth.py` and `sweep_taylor.py`, and regenerate.


### B23 — two synthetic test sets are not independent of the training set. `clime/data/loaders/sklearn_synthetic.py`, `clime/data/loaders/gaussian.py` — **OPEN**

Found on 2026-10-02 by the audit of the Logit-LIME write-up's setup section.

- **Blobs.** `_generic_loader` bumps the seed for the test draw except when the loader is
  `make_blobs`, so Blobs' test set is its training set, row for row.
- **Gaussian.** `get_gaussian` seeds class c with `RANDOM_SEED + c` and adds 1 for the test
  draw. Class 0's test seed is therefore class 1's training seed, and with identity
  covariance both classes draw the same standard normals. Class 0's test points are class
  1's training points translated by mean₀ − mean₁ = −[2, 2]. Class 1's test draw is fresh.

Moons and Circles are drawn independently. Each Gaussian test class is still a valid sample
from its class distribution, so the test set has the right distribution. What is lost is
independence from the training draw. That matters most for the black box's own test
accuracy, which is optimistic for these two datasets. It matters less for the explainer
metrics. The `'test data'` fidelity and Brier cells compare a surrogate with the black box
on these points, and the query points sit on the test set's class-mean line. The
local-sample metrics behind every main Logit-LIME result are drawn around q. Not fixed:
giving each class its own test seed (e.g. `RANDOM_SEED + label + n_classes`) and bumping the
Blobs seed would change every Gaussian and Blobs number, so it needs a deliberate rerun.

### B24 — class-balanced weights give zero weight to a sample scored exactly 0.5. `clime/explainer/BLIMEY.py` — **OPEN**

Found on 2026-11-17 by the extended CIKM experiments. `_get_sampled_weights` takes each
sample's class as `np.round(p(y|x))`, and numpy rounds 0.5 to 0 in both columns, so the
sample's class-weight is zero and it drops out of the `cost sensitive sampled` and `cost
sensitive class` fits. Everywhere else the class is the argmax (`black_box_class`, B20).
With a 100-tree forest 0.2% to 0.7% of a neighbourhood sample sits at exactly 0.5 on Breast
Cancer, Banknote and Pima (at most 1.3% at one query point). If every sample ties, as when
a black box's moved threshold lands on a vote level, `Ridge.fit` raises "Sample weights must
contain at least one non-zero number"; `clime/models/threshold.py` places a moved threshold
a hair past its value so that it cannot create ties. Not fixed: using the argmax would move
every published `cost sensitive` number for vote-based black boxes in the third decimal.

---

## 7. Suggested next experiments

Roughly in cost order. The first two are hours, not days.

**E1 — Logit-LIME's operating regime.** ***Done — see §4, and the paper in
`~/Repos/clime/papers/Logit-LIME/`.*** Remaining follow-ups, in order of value:
(a) test the Δ diagnostic on black boxes outside the seven used here, and establish a
threshold rather than the eyeballed 0.35;
(b) sweep the locality kernel width `k`, which defines "local" for both the surrogate's
training data and the evaluation metric and so partly determines the effect being
measured — this is the obvious reviewer question;
(c) test whether the effect survives an interpretable-domain transform, where the
surrogate operates on binary indicators rather than raw features;
(d) more seeds and splits — everything so far is a single split per configuration.

**E2, E3 — ***done 2026-09-12***, see §5 and `experiments/alimegn/`.** Both were run, with
six predictions registered first. E2's framing was wrong as written below (the toggle
contrasts two `X`-marginals, not `P(X,y)` against `P(X,ŷ)`) and is corrected in §5; E3's
prediction was refuted in an informative direction — degrading the black box *shrinks* the
effect. E4 is done too, by `sweep_balance.py` (P7, P8), including the balanced-vs-imbalanced
black box comparison it asks for: `cost sensitive sampled` (ŷ, local) beats `cost sensitive
class` (y, global) in all four cells, and the global scheme is the only one of six whose
median effect on degraded black boxes is negative (better in 29/210). See §5. The original
text follows.

**E2 — the aLIMEgn evaluation-target sweep.** Fix the black box and the query points,
toggle `evaluation data` between `'test data'` and `'sample locally'`, and sweep across
the `between_class_means` line. This directly answers aLIMEgn open question 2. Expected
signature: the two evaluations agree near the boundary and diverge in the tails, with
standard LIME collapsing only under `'test data'` — which would demonstrate that the
CIKM finding *is* a `P(X,y)` vs `P(X,ŷ)` misalignment, and not a property of LIME.
Everything needed is already implemented.

**E3 — degrade the black box on purpose.** aLIMEgn's whole premise is `P(X,ŷ) ≠ P(X,y)`.
Force the gap: label noise on the training set, an underfit model (`MLP_simple` with few
iterations, or a depth-limited forest), or class-imbalanced training data. Then repeat
E2. Prediction: the worse `f` is, the more the two evaluation targets diverge, and the
more the `ŷ`-derived class weights beat `y`-derived ones. This is the experiment that
turns the framing note into a paper, and it needs one new dataset wrapper (label noise)
plus one model config.

**E4 — settle sampled vs data class costs.** Turn
`pics/rf balanced, sampled cost helps but class cost hurts slightly.png` into a real
result: `'bLIMEy (cost sensitive sampled)'` vs `'bLIMEy (cost sensitive class)'` vs
`'bLIMEy (normal)'`, across all UCI datasets, both balanced and imbalanced black boxes.
B2 is fixed, so the balanced-training models now actually balance (this changed Logistic
balanced training's balanced accuracy from 0.833 to 0.905 on 300:60 data), making this
comparison meaningful for the first time. A clean "local imbalance is the signal, global imbalance is not" result strengthens both
threads.

**E5 — grid heatmaps for the paper's datasets.** `evaluation points: grid` exists and was
never used for a figure; every published plot is the 1-D line. A 2-D fidelity map over
the PCA plane, overlaid on the decision surface, would show *where* the mismatch lives
rather than just that it exists along one transect. 400 explainers per config, so
budget compute — but the `@cache` and `parallel_eval` machinery is already there. This is
the strongest new *figure* available for a longer version of the CIKM paper.

**E6 — beyond the exponential kernel.** The `k = 0.75·√|D|` kernel width is inherited
from LIME's defaults and is doing a lot of unexamined work: it defines "local" for both
`X_s` and the evaluation metric simultaneously, so it partly determines the effect being
measured. Sweeping it would answer the obvious reviewer question ("isn't this just a
badly chosen kernel width?"). There is a `todo.txt` entry for a "param for weight of
LIME balancer" that never got done — same family of ablation.

**E7 — a non-tabular domain.** Everything is tabular with no interpretable-domain
transform, which the paper explicitly notes as a simplification. Whether the location
effect survives an interpretable domain (superpixels, bag-of-words) is the biggest
open generality question, and the most work.

---

## 8. Suggested code changes

**Done on 2026-08-07** (see §6 for detail):

1. ~~B1 — rename the three `__init__,py` files~~ — done, wheel verified.
2. ~~B5 — metric-aware plot limits~~ — done via `clime.evaluation.METRIC_RANGES`.
3. ~~B4 — `get_explanation()` for logit surrogates~~ — done.
4. ~~B2, B3, B6, B7 — correctness fixes with regression tests~~ — done. The suite went
   from 7 tests that only assert runs *complete* to 50, including numerical assertions on
   known inputs. B2 and B3 would both have been caught by these.
5. ~~Delete dead code~~ — done: `main.py`, `multiple_runs.py`, `average_score.py`, the
   reference `LIME` class, `Untitled.ipynb`, `.ipynb_checkpoints/`.

Also done since: B11 (KL divergence metrics), B12 (logistic-regression surrogate crashing
far from the boundary), B13 (all-zero query-probability weights), B14 (SVM `gamma=2`),
plus three new models in the registry — gradient boosting and Platt/isotonic-calibrated
random forests — which the calibration control needed.

B10 (deterministic sampling) was fixed after those, together with the `freezeargs`
`cache_clear` passthrough it exposed.

**Still open**, roughly in order of value:

1. **Persist results.** `run_pipeline` caches in-process only; every notebook restart
   re-runs everything, and a 400-point grid sweep is expensive. A `joblib.Memory` cache
   keyed on the frozen `opts` would make E5 comfortable and make results reproducible
   across sessions. Now safe to do: before B10 was fixed this would have frozen whichever
   draw you happened to get.
2. **A headless experiment runner.** `experiments/*.py` each hard-code a full `opts` dict
   and duplicate ~40 lines. A YAML/JSON config plus one runner script would make the
   sweeps in §7 tractable and, more importantly, make the exact configuration behind
   each figure recoverable — right now the only record of the last experiment is
   widget state serialised inside a notebook. `experiments/logit_lime/sweeps/sweep.py` is a
   first step: a resumable, checkpointing sweep over `(dataset, model, explainer,
   metric)`, but its configuration is still Python constants rather than a config file.
3. **Pin the environment properly.** `requirements.txt` pins only sklearn; numpy,
   scipy and matplotlib float. Given the known sklearn 1.2.2 breakage, a lockfile (or at
   least an `environment.yml` capturing the working conda env) would protect the
   published results. Also: the sklearn incompatibility itself is worth 30 minutes to
   diagnose — being stuck on a 2022 release will get more painful, not less.
4. **Push B1 and un-comment the Colab badge.** The badge installs from GitHub, so it
   stays broken until the rename is pushed.
