# Model Card: hgb-adaptive-v3

## hgb-adaptive-v3 (deployed)

**One model for everything.** The chatbot and hidden-test scoring both use
`hgb-adaptive-v3`. It scores partial applications, so the chatbot stops once
more answers are unlikely to change the decision (3.7 questions on average
instead of 8). A test file has every answer and is scored with all six.

**Model.** Target-encoded scikit-learn HistGradientBoosting (pincode shrunk
toward its 5-, 4-, 3- and 2-digit areas, vehicle model toward its make, plus
frequency features), trained on all 108,403 labelled records plus three
copies of each with 1–5 random questions hidden. Details and the development
history are in the candidate section below.

**Decision rule.** DECLINED if `probability_declined >= 0.11475`, the highest
cutoff reaching 40% DECLINED recall on out-of-fold scores with all answers.

**Expected performance on unseen data** (nested 5-fold profile-grouped
cross-validation, all answers; mean, then range over folds):

| Measure | Mean | Range |
|---|---:|---:|
| Accuracy | 86.0% | 85.6–86.6% |
| DECLINED precision | 16.8% | 16.3–17.4% |
| DECLINED recall | 41.9% | 40.0–45.6% |
| DECLINED F1 | 0.240 | 0.235–0.250 |
| APPROVED precision / recall | 96.5% / 88.5% | |
| Average precision / ROC AUC | 0.172 / 0.776 | 0.168–0.176 / 0.772–0.784 |

In the chatbot (1,000 held-out applicants per fold): 3.73 questions, the same
decision as with all six answers for 99.0%, accuracy 86.1%.

**Why not the highest-scoring model.** `catboost-minimal-v3` (below) ranks
declines slightly better (AP 0.181 against 0.170 on the same folds) but needs
every answer, so the chatbot would ask eight questions. The comparison of all
candidates is `compare_all_models`.

**Explanations.** Each decision's audit record lists the answers that moved its
score, measured by withdrawing one answer at a time.

**Reproduce.** `python -m abc_credit.modeling.package_catboost_adaptive_v3
--all-data --classifier hgb`

## catboost-minimal-v3 (fixed-questionnaire model, not deployed)

**What changed from v2.** Same features, settings and decision rule. v3 is
trained on **all 108,403 labelled records** (v2 used the 70% training
partition), and its cutoff comes from out-of-fold predictions over all records.

**Decision rule.** DECLINED if `probability_declined >= 0.11275` (the highest
cutoff reaching 40% DECLINED recall out of fold). Other settings: 30% recall at
0.1386, 50% at 0.0916, 60% at 0.0737.

**Expected performance on unseen data.** Nested 5-fold profile-grouped
cross-validation over all records; in each fold the cutoff was chosen from the
training rows only, then the unseen fold was scored.

| Measure | Mean | Min | Max |
|---|---:|---:|---:|
| Accuracy | 87.2% | 86.7% | 88.2% |
| DECLINED precision | 18.1% | 17.0% | 18.7% |
| DECLINED recall | 40.8% | 37.1% | 43.3% |
| DECLINED F1 | 0.250 | 0.237 | 0.258 |
| APPROVED precision / recall | 96.5% / 89.7% | | |
| Average precision / ROC AUC | 0.183 / 0.783 | 0.171 / 0.774 | 0.195 / 0.797 |

Each fold's model trained on 80% of the data; the packaged model trains on all
of it, so these figures are a conservative estimate for a test set from the
same population.

**Branching questionnaire.** The chatbot asks a follow-up chosen by the
active-loan answer (occupation if none, monthly income if any). Six follow-up
designs were cross-validated (`compare_branching_questions`); none improved
average precision and income made it worse (−0.0018, 95% interval −0.0032 to
−0.0003). The follow-ups are therefore stored but not model inputs.

**Reproduce.** `python -m abc_credit.modeling.package_catboost_branching
--design six_questions --version catboost-minimal-v3 --output
models/catboost_minimal_v3`

## catboost-minimal-v2 (development model)

**Purpose.** Estimate the probability that the historical ABC Credit decision
for a two-wheeler loan application was DECLINED. The label is a historical
decision, not repayment behaviour. Academic prototype; not for real lending.

**Model.** CatBoost classifier (600 iterations, depth 4, learning rate 0.05,
L2 10, seed 42, no class weights, no separate calibration). Inputs are ten
fields obtained from six applicant questions: age, pincode, vehicle,
loan amount and vehicle price, plus Active-loan status. The backend
derives LTV, `Final_Tier` and the vehicle fields (see `model_contract_minimal.md`).
Implied vehicle value and pincode prefixes of 2, 3, 4 and 5 digits are built
inside the model. Gender, ID, Decision, net salary, qualification, employment
type and resident type are not used.

**Decision rule.** DECLINED if `probability_declined >= 0.11018`. This is the
cutoff that reaches 40% DECLINED recall on held-out training predictions (three
profile-grouped folds), chosen to weight DECLINED recall as the brief asks. It
was not tuned on validation. Other settings: 30% recall at 0.1361, 50% at
0.0900, 60% at 0.0735.

**Development validation (16,260 applications, 854 historical declines).**

| Measure | Value |
|---|---|
| Accuracy (always-approve baseline: 94.75%) | 86.64% |
| Balanced accuracy / macro F1 | 64.3% / 0.5815 |
| APPROVED precision / recall / F1 | 96.37% / 89.26% / 0.927 |
| DECLINED precision / recall / F1 | 16.88% / 39.34% / 0.236 |
| Average precision / AUC / Brier | 0.1827 / 0.7766 / 0.0464 |
| Confusion matrix (APPROVED, DECLINED) | [[13751, 1655], [518, 336]] |

**Internal test (16,261 applications, 855 historical declines).** Scored once
with the packaged model and the locked cutoff. This partition was not used to
fit, tune or choose the cutoff
(`python -m abc_credit.modeling.evaluate_internal_test`).

| Measure | Value |
|---|---|
| Accuracy (always-approve baseline: 94.74%) | 86.97% |
| Balanced accuracy / macro F1 | 65.5% / 0.590 |
| APPROVED precision / recall / F1 | 96.49% / 89.50% / 0.929 |
| DECLINED precision / recall / F1 | 17.95% / 41.40% / 0.250 |
| Average precision / AUC | 0.1742 / 0.7905 |
| Confusion matrix (APPROVED, DECLINED) | [[13788, 1618], [501, 354]] |

Accuracy is below the always-approve baseline because approvals are 94.75% of
the data and the cutoff deliberately flags about 12% of applications. For this
reason the report also uses balanced accuracy, per-class precision and recall,
and ranking metrics (AP, AUC). 3.1% of validation rows share an applicant
profile with a training row; on the rest, DECLINED recall is 38.73% and
precision 16.50%.

**Why six questions.** In profile-grouped training folds, CatBoost with all 14
fields scored AP 0.1702; the six-question set scored 0.1676 (difference
-0.0027, 95% interval -0.0054 to -0.0002) with 0.4% more false flags. Dropping
net salary, employment type, qualification and resident type changed nothing
measurable. A field set built around income and employment (age, loan amount,
LTV, net salary, employment type, Active-loan status) scored AP 0.1451, and removing
pincode costs the most of any single field.

**Why the pincode hierarchy (v2 over v1).** Adding 2-, 4- and 5-digit prefixes
gained +0.0070 AP in grouped training folds (95% interval +0.0035 to +0.0106)
and +0.0024 on validation (interval -0.0039 to +0.0091, not significant).

**Experiments that did not help.** Seed averaging, tuned CatBoost settings,
extra relative features, monotone LTV, LightGBM and XGBoost, a CatBoost +
LightGBM blend (+0.006 AP in grouped folds, no gain on validation), neural
networks, EBM, stacking, class weights, balanced undersampling, and calibration
all landed within AP 0.15 to 0.177. The information in the fields, not the
algorithm, limits performance.

**Subgroups (validation).** Predicted decline rate: women 12.1%, men 12.3%.
DECLINED recall: women 38.2%, men 39.7%; resident type R 17.1% against 40.5%
for type O (791 applications). Fairness has not been established. Pincode is
the second-strongest signal and can act as a proxy for community traits.

**Explanations.** `explain_application` returns the main factors raising and
lowering a score using CatBoost SHAP values, without raw values. They describe
how the model scored the application relative to a typical one. They are not
causes or advice.

**Active-loan status.** In one paired synthetic example supplied by the model
owner, decline probability was 0.9536% with an active loan and 1.1358% with no
active loan. The SHAP contributions were −0.1103 and +0.1032, respectively.
The observed historical decline rates were 4.20% and 6.18%. These are
associations in historical decisions, not causal lending conclusions. Testing
across many applications and folds and an ablation without the feature remain
pending; the feature-retention decision is not final.

**Timing.** Single-application inference, warm, including input normalization:
median 47.2 ms, p95 58.4 ms (30 warm runs on the project laptop).
Excludes startup, network and API overhead.

**Dependencies.** catboost, joblib, scikit-learn, pandas, numpy. Loading needs
the project source. Install with `uv sync` so versions match `uv.lock`.

**Limitations.** Labels are historical decisions; the data has no repayment
outcomes, installment amounts or bureau information. About 60% of historical
declines are missed, and about 5 in 6 flagged applications were historically
approved. Validation data was reused during development. The internal test
partition was scored only once with this model, but an earlier candidate's
score on it was inspected, so the hidden test set is the only fully independent
check.

## Candidate: catboost-adaptive-v3 (dynamic questions)

**Purpose.** Same target as v2, but able to score an application with some
questions unanswered, so the chatbot can ask fewer, answer-dependent questions.

**Model.** CatBoost (900 iterations, depth 5, learning rate 0.05, L2 10) on
the v2 fields plus vehicle price (recovered for training rows as
`Loan_Amount / (LTV / 100)`); LTV and 2–5 digit pincode prefixes are built
inside the pipeline, plus a count of answered questions. Trained with
**answer masking**: every training application appears once complete and
three more times with 1–5 random questions hidden.

**Decision rule.** Same procedure as v2: the highest cutoff reaching 40%
DECLINED recall on held-out, profile-grouped training predictions with all
six answers.

**Dynamic questioning.** See `docs/conversation/conversation_flow.md`. The
stopping tolerance is the one with the fewest simulated questions whose
decisions agree with the six-answer decision on ≥ 99% of validation
applications.

**Results (`hgb-adaptive-v3`, retrained 2 Dec 2026 on all 108,403 labelled
records, like `catboost-minimal-v3`).** CatBoost was not available in the
training environment, so the artifact uses the same pipeline with a
target-encoded scikit-learn `HistGradientBoostingClassifier`
(`--classifier hgb`): pincode decline rates shrink toward their 5-, 4-, 3- and
2-digit area rates (vehicle models toward their make), plus how common each
pincode, area and model is. Cutoff 0.11475 from out-of-fold scores (40%
DECLINED recall). Report: `reports/modeling/hgb_adaptive_v3_report.md`.

Expected unseen performance, nested 5-fold profile-grouped cross-validation
(the `catboost-minimal-v3` procedure); 1,000 held-out applicants per fold run
through the simulated chatbot:

| | Adaptive chatbot | hgb-adaptive-v3, all six answers | catboost-minimal-v3 (eight questions) |
|---|---|---|---|
| Questions (screens) per applicant | 3.73 (2–6) | 6 | 8 |
| Same decision as six answers | 99.0% | 100% | — |
| Accuracy | 86.1% | 86.0% | 87.2% |
| DECLINED recall | 39.0% (42.3% six answers, same applicants) | 41.9% | 40.8% |
| DECLINED precision | 18.1% | 16.8% | — |

Development comparisons on the original validation split: hierarchical +
frequency encoding AP 0.178 (flat 0.174; v2 CatBoost 0.183); answer masking
costs nothing (0.171 without). Stop tolerance: 3% / 5% / 8% gave 3.89 / 3.68 /
3.34 questions with 99.7% / 99.3% / 98.2% agreement; 5% is packaged, and
`ABC_ADAPTIVE_MAX_FLIP_RISK=0.03` trades ~0.2 more questions for decisions
closer to six answers. In the adaptive flow the vehicle is one screen (all
models, grouped by type; no type question). Giving the vehicle question a
small cost in close calls (`--vehicle-cost 2 --cost-weight 0.03`) asks fewer
questions overall with identical decisions: 3.73 in the nested estimate
against 3.86 without it (two outer folds measured).
Age is always asked (18–60 policy); dropping it would save ~0.65 questions.

**Next step.** On a machine with CatBoost, run the script with
`--all-data` and the default `--classifier catboost`; it should recover
catboost-minimal-v3-level accuracy while keeping the dynamic questions. The backend prefers `catboost_adaptive_v3`
over `hgb_adaptive_v3` automatically when both exist.

## Superseded candidate: catboost-pincode-prefix-v1

Kept for the record. It was replaced by `catboost-minimal-v2` above, and its
figures (cutoff 0.2015, 138 of 854 declines caught) do not describe the
deployed model.


- Purpose: Predict historical `APPROVED` or `DECLINED` decisions for the academic prototype.
- Model: CatBoostClassifier with 600 iterations, depth 4, learning rate 0.05, L2 regularization 10, and random seed 42.
- Excluded predictors: `Gender`, `ID`, and `Decision`.
- The model uses no class weighting or separate probability calibration.

### Feature processing

- **Pincode:** Supply the original six-digit string, preserving leading zeros. The pipeline trims surrounding whitespace and converts valid pincodes to their first three digits. It treats invalid or missing values as missing.
- **Loan-to-value ratio (LTV):** The pipeline replaces zero or missing LTV with the training median and adds a missing-or-zero indicator.
- **Implied vehicle value:** The pipeline calculates `Loan_Amount / (original LTV / 100)` when the original LTV is greater than zero and at most 100. Otherwise, the feature remains missing. This value is an estimate derived from the application fields.

### Data and artifacts

| Partition | Applications |
|---|---:|
| Training | 75,882 |
| Development validation | 16,260 |
| Internal test | 16,261 |

Preprocessing was fitted on the training partition. The packaging run did not evaluate the internal test partition.

- Local artifact: `models/catboost_pincode_prefix_v1/decision_model.joblib`
- Package metadata: `models/catboost_pincode_prefix_v1/metadata.json`
- See [the model contract](model_contract.md) for input and output definitions.

The trained artifact stays outside Git and is shared through the team's private handoff process.

### Decision threshold

The packaged threshold is `0.2014630886001852`. The model predicts `DECLINED` when `probability_declined` is at least that threshold and `APPROVED` otherwise.

The threshold was selected on development validation by minimizing an illustrative cost of 5 per missed historical decline and 1 per historical approval flagged as a decline. These weights represent assumed costs of disagreeing with historical decisions.

### Development validation results

| Metric | Result |
|---|---:|
| Accuracy | 93.41% |
| Decline precision | 27.94% |
| Decline recall | 16.16% |
| Decline F1 | 0.2047 |
| Average precision | 0.1790 |
| Brier score | 0.04647 |
| Illustrative 5:1 cost | 3,936 |

| Historical decision | Predicted APPROVED | Predicted DECLINED |
|---|---:|---:|
| APPROVED | 15,050 | 356 |
| DECLINED | 716 | 138 |

At approximately 40% recall, both pincode variants caught 342 historical declines. The prefix model flagged 1,615 historical approvals, compared with 1,901 for the exact-pincode model.

### Local inference timing

| Measure | Time |
|---|---:|
| Median single-application latency | 22.92 ms |
| 95th-percentile single-application latency | 23.78 ms |

Measured over 50 warm local runs, including input normalization and excluding startup, network, and API overhead.

### Verification and limitations

The saved artifact passed the serialization and inference checks. Ruff and all 66 existing project tests passed before the focused pincode regression test was added.

At the packaged threshold, the model caught 138 of 854 historical declines and missed 716. The validation partition was reused during development, and the internal test partition was inspected in earlier work. Performance on the instructor's hidden dataset remains unknown.

The model estimates historical decline decisions. Repayment and default outcomes are outside its scope. Fairness remains unverified.

### Exact-pincode model reference

The table below records earlier development results for `catboost-vehicle-value-v1`.

| Development validation setting | Declines caught (of 854) | Historical approvals flagged | Illustrative 5:1 cost |
|---|---:|---:|---:|
| Exact-pincode packaged threshold (`0.1969780084859722`) | 124 | 326 | 3,976 |
| Approximately 20% recall | 171 | 586 | 4,001 |
| Approximately 40% recall | 342 | 1,901 | 4,461 |
