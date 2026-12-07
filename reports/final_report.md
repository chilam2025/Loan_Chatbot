# ABC Credit Loan Approval Chatbot: Final Report

This is the short report the project brief asks for (§9). Detail and evidence sit
in the linked documents:
[data findings](phase_a_findings.md),
[data analysis and model development](modeling/data_analysis_report.md) and the
[model card](../docs/model/model_card.md).

**Summary.** The chatbot asks **as few questions as each applicant needs**.
One model, `hgb-adaptive-v3`, chooses each next question from the answers so
far and stops once further answers are unlikely to change the decision.
Applicants answer **3.7 questions on average (2 to 6)** instead of 8, and the
decision matches asking everything for 99% of them. The chatbot collects **no
identity details** (no name, phone number, PAN or documents) and returns
**Approve or Decline**. The same model, with the same cutoff, scores the hidden
test set.

| Target | Value |
|---|---|
| Questions per applicant | **3.7 on average** (2–6); all answers would be 6 |
| Completion time (X) | **2 minutes** |
| Decision time (Y) | **1.5 seconds**; measured median 486 ms, 95th percentile 916 ms |
| Expected accuracy on unseen data | **86.0%** (five unseen folds: 85.6–86.6%) |
| Expected DECLINED recall on unseen data | **41.9%** |

## 1. Fields kept and why

### The question flow

The conversation is adaptive: which question comes next, and when to stop,
depend on the answers so far.

```
Start ─→ after each answer the model asks:
         "could the unanswered questions still change the decision?"
           ├─ yes → ask the question most likely to settle it
           │        (age, PIN code, vehicle, on-road price, loan amount, active loans)
           └─ no, at least 2 answered, and age known → stop → review → decision
```

- **How the model decides to stop.** After each answer it takes 96
  plausible completions of the application, drawn from similar training
  applications (same area, similar age, and so on). If at most 5% of them
  would get a different decision, it stops.
- **How it picks the next question.** It asks the question that leaves the
  least chance of a changed decision, looking two questions ahead, because some
  answers only matter together (the loan amount means little until the price is
  known). The vehicle list counts as a slightly longer question in close calls.
- **Age is always asked** (in whatever position), because the 18–60 rule is an
  eligibility check, not a model judgement.
- **The vehicle is one screen.** All 87 models are shown in one list grouped by
  type (motorcycle, scooter, moped, electric).
- **Validation still adapts.** The loan amount cannot exceed the on-road price,
  whichever is asked first, and ages outside 18–60 are refused.

How many questions applicants answered, in nested cross-validation (5,000
held-out applicants run through the chatbot):

| Questions answered | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|
| Share of applicants | 21% | 25% | 25% | 16% | 12% |

For **99.0%** of them the early decision was the same as the decision with all
six answers.

**The fixed branching flow is kept as a fallback.** With
`ABC_ADAPTIVE_QUESTIONS=off` the chatbot asks eight questions instead: vehicle
type narrows the vehicle list, and the active-loan answer chooses the last
question (occupation if no active loan, monthly income if there is one). The
same two follow-ups can be added to the adaptive flow with
`ABC_SANCTION_FOLLOW_UPS=on`. They are stored for the sanction stage and never
scored (see below), so they are off by default to keep the chat short.

### What the model uses

| Asked of the applicant | Model features derived from it |
|---|---|
| Age | `Age` |
| Six-digit PIN code | `Pincode` (as 2–5 digit prefixes), `Final_Tier` (looked up) |
| Vehicle model (one list, grouped by type) | `Model_Description`, `Make_Code`, `Model_Variant`, `Product_Code` (looked up) |
| On-road vehicle price | `Vehicle_Price` |
| Loan amount | `Loan_Amount`, and `LTV` = loan ÷ price × 100 |
| Any active loans? | `PAST_LOANS_ACTIVE` |
| Occupation *or* monthly income (optional follow-up) | Not scored: stored for the sanction stage (see below) |

At most six answers supply all the model's inputs. The backend derives the
rest, so the applicant is never asked for them. Unanswered questions are
passed to the model as unknown. For historical records, which hold `LTV` but
not the price, the price is recovered as loan ÷ (LTV ÷ 100).

**Why these inputs.** The brief notes that too many questions discourage
applicants. In profile-grouped training folds, a model with all 14 candidate
fields scored average precision (AP) 0.1702, and the six core questions scored
0.1676. The difference is −0.0027 (95% interval −0.0054 to −0.0002), about 0.4%
more false flags. The adaptive flow then asks only the core questions that
matter for each applicant.

**Why the follow-up answers are not scored.** Before adding the branch, every
candidate design was tested with 5-fold cross-validation over 92,142 records
(`compare_branching_questions`):

| Follow-up design | AP | Change vs core questions (95% interval) |
|---|---:|---|
| Core questions only | 0.1823 | — |
| Occupation, asked of everyone | 0.1823 | 0.0000 (−0.0017 to +0.0017) |
| Occupation if no active loan | 0.1811 | −0.0012 (−0.0028 to +0.0001) |
| Occupation if no loan, income if active loan | 0.1805 | −0.0018 (−0.0032 to −0.0003) |
| Occupation if no loan, residence type if active loan | 0.1814 | −0.0009 (−0.0025 to +0.0006) |
| Occupation if no loan, qualification if active loan | 0.1811 | −0.0012 (−0.0028 to +0.0004) |
| Occupation and income, asked of everyone | 0.1816 | −0.0007 (−0.0023 to +0.0008) |

No follow-up improved the model, and income made it measurably worse. So the
decision uses only the core answers, and the follow-up answers are stored with
the application for ABC Credit's team to use at the sanction stage, for
example when checking affordability. The applicant is told this.

**Dropped fields:**
- **Qualification and resident type** made no measurable difference and are
  not asked.
- **Gender** is excluded on fairness grounds.
- **ID** is a reference number, not a predictor.

**Not collected at all:** phone number, PAN, Aadhaar and income documents. The
model doesn't use them. Identity checks (KYC) belong after an approval in
principle, at the sanction stage. Collecting them earlier would add time and
personal data for no change in the decision.

## 2. Data issues and how they were handled

The data has 108,423 rows and 17 columns. One empty row has no label and is
excluded. 94.74% of applications are APPROVED and 5.26% DECLINED.

| Issue | Handling |
|---|---|
| Class imbalance (5.26% declines) | Metrics focus on DECLINED recall and precision, and the threshold is chosen for recall (§4). Class weights and undersampling were tested and did not help. |
| Missing values (≤ 28 per field) | Training-fitted median and mode imputation with missing-value indicators. Missing income is kept distinct from zero income. |
| 1,105 ages above the 18–60 policy | Retained in training: the brief gives no rule, and capping would distort the data. The chatbot enforces 18–60 for new applicants. |
| 626 zero-income records | Retained. 421 of the 433 such records in the training split are students, so zero income is plausible. |
| 65 zero-LTV records | Retained. Zero LTV gives no vehicle price, so the price is treated as unknown for those records. |
| 8 identical inputs with conflicting labels; 11 repeated inputs | Removed before splitting, leaving 108,403 records. |
| High cardinality (13,999 pincodes, 87 vehicle models) | Target encoding: each pincode's decline rate, shrunk toward its 5-, 4-, 3- and 2-digit area's rate when it has few records (a vehicle model toward its make), plus how common each is. Encodings are computed out of fold, so an application's own label never feeds its encoding. |
| Unseen categories at prediction time | The pipeline treats them as unknown instead of failing. |
| Mis-encoded dash in 4 vehicle names | Exact source values are kept for the model. Applicants see cleaned labels. |

All learned preprocessing is fitted on the training split only.

## 3. Model choice

The model is **`hgb-adaptive-v3`**: scikit-learn's HistGradientBoosting
classifier (800 iterations, learning rate 0.05, 15 leaves, at least 80
applications per leaf) on target-encoded fields (§2). It is trained on all
108,403 labelled records **plus three copies of each with 1–5 random
questions hidden**. That teaches it to score an application with some
questions unanswered, which is what lets the chatbot stop early.

**Comparison with the alternatives.** All models below were trained on the same
five profile-grouped folds over all labelled records and scored only on
applicants they had not seen (`compare_all_models`). Accuracy and precision
are compared at equal DECLINED recall (40%):

| Model | Average precision | ROC AUC | Accuracy* | DECLINED precision* | Can stop early? |
|---|---:|---:|---:|---:|---|
| CatBoost (`catboost-minimal-v3`) | **0.181** | **0.783** | **87.5%** | **18.3%** | No |
| Random forest | 0.174 | 0.779 | 87.1% | 17.8% | No |
| Autoencoder features + gradient boosting | 0.172 | 0.780 | 87.4% | 18.2% | No |
| **`hgb-adaptive-v3` (deployed)** | **0.170** | **0.776** | **86.8%** | **17.2%** | **Yes** |
| Gradient boosting, target-encoded | 0.170 | 0.777 | 87.1% | 17.7% | No |
| Logistic regression | 0.169 | 0.777 | 86.9% | 17.4% | No |
| Extra trees | 0.163 | 0.765 | 86.4% | 16.7% | No |
| Autoencoder, anomaly score | 0.055 | 0.518 | 60.9% | 5.5% | No |
| Approve everyone | 0.053 | 0.500 | 94.7% | 0% | — |

\*At each model's own cutoff for 40% DECLINED recall. Approve-everyone catches
no declines. Charts: `reports/generated/model_comparison/` (precision-recall and
ROC curves, average precision by fold, metrics at equal recall).

**Autoencoders.** Both common uses were tried, as the sponsor suggested. An
autoencoder trained only on approved applications, scoring how badly it
rebuilds each application, is barely better than chance (AP 0.055 against
0.053): declined applications are not unusual, they look like approved ones.
Feeding the autoencoder's compressed features to gradient boosting works well
(AP 0.172), about level with the other strong models, but like them it needs
every answer.

**Why this model and not the top scorer.**
- CatBoost (`catboost-minimal-v3`) ranks declines slightly better, but it
  needs every answer, so the chatbot would have to ask all eight questions.
- A CatBoost version trained to stop early was also tried. After two of five
  folds its accuracy was lower (83.4% and 82.8%), and it was slow to train, so
  it was not pursued.
- The deployed model costs about one point of accuracy against CatBoost and
  roughly halves the questions, which is what the brief and the sponsor ask for.
- Earlier work also tried LightGBM, XGBoost, blends, neural networks, EBM,
  stacking, class weights, undersampling and calibration. All landed between
  AP 0.15 and 0.18: the information in the fields, not the algorithm, limits
  performance.

**Audit explanations.** Each decision is stored with the factors that moved its
score. For this model a factor's effect is how much the decline score changes
when that one answer is withdrawn, which is how the chatbot itself judges
questions. Factors are stored for audit and never shown to applicants.

**Separation of roles (brief §7):**
- The Approve/Decline decision comes only from the model's probability compared
  with a fixed threshold.
- The generative assistant, Saarthi, answers customers' general questions. It
  never receives application answers, scores or decisions, and it cannot change
  a result.

## 4. Evaluation and threshold

The brief's primary metrics are accuracy, precision and recall. Because 94.7% of
applications are approvals, they are reported for each class, with balanced
accuracy and ranking metrics alongside.

### 4.1 Development check: validation matches test

This check was made during development, with the earlier development model
(`catboost-minimal-v2`). It showed the evaluation method gives the same answer
on data held back twice, which is why the final estimate (§4.2) uses that method
on all the data. The model was trained on a 70%
training partition, compared on a 15% validation partition, and scored once on
a 15% internal test partition that played no part in fitting or choosing the
cutoff:

| Metric | Validation (16,260) | Internal test (16,261) |
|---|---:|---:|
| Accuracy | 86.64% | 86.97% |
| DECLINED precision / recall / F1 | 16.88% / 39.34% / 0.236 | 17.95% / 41.40% / 0.250 |
| APPROVED precision / recall / F1 | 96.37% / 89.26% / 0.927 | 96.49% / 89.50% / 0.929 |
| Average precision / ROC AUC | 0.1827 / 0.7766 | 0.1742 / 0.7905 |

Test results matched validation, so the model is not overfitted to the data
used during development.

### 4.2 Expected performance on the hidden test set

A single split gives a single number. To show what the hidden test set should
give, the final training procedure was repeated **five times** on five separate
unseen folds of all 108,403 records (nested, profile-grouped cross-validation).
In each repetition the cutoff was chosen only from that repetition's training
data, then the model was scored on its unseen fold, exactly as will happen with
the hidden test set. A test file contains every answer, so it is scored with
all six:

| Unseen fold | Accuracy | DECLINED precision | DECLINED recall | DECLINED F1 | Average precision |
|---|---:|---:|---:|---:|---:|
| 1 | 86.6% | 17.4% | 41.0% | 0.244 | 0.175 |
| 2 | 85.6% | 17.2% | 45.6% | 0.250 | 0.171 |
| 3 | 86.3% | 16.6% | 40.0% | 0.235 | 0.168 |
| 4 | 85.6% | 16.3% | 42.2% | 0.236 | 0.176 |
| 5 | 86.1% | 16.5% | 40.7% | 0.235 | 0.168 |
| **Mean** | **86.0%** | **16.8%** | **41.9%** | **0.240** | **0.172** |
| Standard deviation | 0.4 pts | 0.4 pts | 2.0 pts | 0.006 | 0.003 |

Other means: APPROVED precision 96.5%, APPROVED recall 88.5%, balanced accuracy
65.2%, macro F1 0.582, ROC AUC 0.776, and 13.1% of applications flagged.

**In the chatbot.** In the same five repetitions, 1,000 unseen applicants per
fold were run through the adaptive chatbot. They answered 3.73 questions on
average, the decision matched the all-answers decision for 99.0% of them, and
accuracy was 86.1%.

**Why the hidden test result should be at least this good.**
- Results are stable: accuracy stayed within 85.6–86.6% across five unseen
  sets.
- Each of the five models trained on 80% of the data. The packaged model
  trains on **100%**, so its performance on new data from the same population
  should be equal or better.
- The pipeline handles unseen pincodes and vehicles and applies the same
  cleaning in batch scoring as in the chatbot.

The one thing that could lower it is a hidden test set drawn from a different
population or time period than the training data.

**Why accuracy is below the always-approve baseline.** A model that approves
everyone scores 94.7% accuracy but catches no risky applicants at all. The
brief asks for attention to DECLINED recall, and catching 41% of declines means
flagging about 13% of applications, which lowers accuracy. Accuracy alone is
therefore not a useful measure here.

### 4.3 Threshold

**Decision rule.** The model declines an application when its probability of
decline is at least **0.1147**. It approves every other application.

**How it was chosen.** The cutoff is the highest one that catches 40% of
historical declines in out-of-fold predictions over all labelled records. The
alternatives, from the model comparison's out-of-fold predictions (108,403
applications, 5,695 historical declines):

| Cutoff | Recall target | Applications flagged | DECLINED precision | Accuracy |
|---|---:|---:|---:|---:|
| 0.1434 | 30% | 8.0% | 19.8% | 89.9% |
| **0.1147** | **40%** | **12.2%** | **17.3%** | **86.8%** |
| 0.0915 | 50% | 17.3% | 15.2% | 82.7% |
| 0.0723 | 60% | 23.4% | 13.4% | 77.6% |

**The business trade-off.** Across all 108,403 applications:
- Going from the 30% point to the 40% point catches 569 more risky applicants
  but turns away 3,994 more good customers: about **7 good customers lost for
  each extra risky applicant caught**.
- Going on to the 50% point costs about 9 good customers per extra risky
  applicant.

So the 40% point is the right cutoff if one missed risky applicant costs ABC
Credit roughly 7–9 times what it loses by turning away a good customer. A
default can wipe out most of the loan principal, while a lost customer costs
only the margin on that loan, so a ratio in this range is plausible.
- If ABC Credit's own loss figures put the ratio below 7, use the 30% point.
- If they put it above 9, use the 50% point.

**Why other groups may report much higher precision.** The best DECLINED
precision any of our models reaches is 47% when catching only 1% of declines,
and 18% at 40% recall (`precision_claims`). On one held-out split, scored with
target-encoded gradient boosting at its 40%-recall cutoff, two common reporting
choices give far higher numbers from the same predictions:
- **A test set oversampled to 50% declines** (for example, oversampling before
  splitting): DECLINED precision rises from 18.3% to **80.1%**, because half
  the test applicants are declines instead of 5%.
- **A different precision:** APPROVED precision is 96.4%, and precision
  averaged over both classes (weighted) is 92.3%.

Our figures use the real 5% decline rate and DECLINED precision.

**Hidden test set.** Predictions are produced with:

```powershell
uv run --project backend python -m abc_credit.modeling.predict_batch --input <test.csv> --model models/hgb_adaptive_v3/decision_model.joblib
```

Output goes to `reports/generated/predictions.csv` (`ID`, `Decision`,
`probability_declined`, `threshold`, `model_version`). The file can be CSV
(comma or semicolon) or Excel, and can carry every original column; the model
uses only its inputs, and column names are matched ignoring case and spaces.
The vehicle price is recovered from `Loan_Amount` and `LTV` as in training.
Step-by-step instructions for evaluators are at the top of `README.md`. If the file includes a
`Decision` column, the same metrics are printed. The test file has not been
provided yet, so these results are pending.

To reproduce the model and the five-fold estimate:

```powershell
uv run --project backend python -m abc_credit.modeling.package_catboost_adaptive_v3 --all-data --classifier hgb
```

## 5. Latency: Y = 1.5 seconds

Y is measured from the applicant's final input (pressing *Submit*) to the
Approve/Decline response. It covers the HTTP request, the check that enough
questions were answered, database writes, model inference, the audit
explanation, the approved loan amount, and the response.

| Measure | Submit → decision | Answer → next question |
|---|---|---|
| Median | 486 ms | 361 ms |
| 95th percentile | 916 ms | 601 ms |
| Maximum | 1,156 ms | 922 ms |

These figures come from 100 synthetic applicants walked through the adaptive
chatbot against the running API on the development laptop, with a local
database (`benchmark-latency`). They answered 3.4 questions on average. To
reproduce:

```powershell
uv run --project backend benchmark-latency --runs 100
```

The model call alone takes about 60 ms and the explanation about 150 ms. The
rest is the adaptive check and the database writes. The time between questions
matters too, because the adaptive questionnaire runs the model before each one.

**Why Y = 1.5 s.** 95% of decisions came back within 0.92 s and the slowest in
1.16 s, so 1.5 s leaves headroom for a slower server. It still feels instant:
it is below the roughly 2-second point where waiting becomes noticeable in a
conversation.

## 6. Completion time: X = 2 minutes

The applicant makes consent, 2 to 6 answers (3.7 on average), and submit. No
identity checks, OTP or uploads are involved. Estimated reading and answering
time per step:

| Step | Estimate |
|---|---|
| Consent | 5 s |
| Age | 5 s |
| PIN code | 7 s |
| Vehicle model (one list, grouped by type) | 15–25 s |
| Vehicle price | 8–10 s |
| Loan amount | 8–10 s |
| Active loans | 4 s |
| Waiting for each next question (median 0.36 s) | < 1 s each |
| Review and submit | 10–15 s |
| Decision returned (Y) | < 1.5 s |
| **Typical total (3–4 answers)** | **≈ 40–65 s** |
| **Longest (all six answers)** | **≈ 75–95 s** |

**Why X = 2 minutes.** Even an applicant asked all six questions finishes in
well under two minutes, with margin for slower readers and Hindi users. Most
finish in about a minute.

These per-step times are estimates. Sessions with real participants are listed
in [the validation checklist](../frontend/VALIDATION_CHECKLIST.md) and should
confirm X.

## 7. Privacy, PII masking and logging

**PII minimisation.** The chatbot never asks for name, phone number, PAN,
Aadhaar, gender, caste, religion or documents. Monthly income is asked only when
the optional follow-ups are on, and only of applicants with an active loan; it
is stored for the sanction stage and is not a model input.

**What is recorded (brief §2d):**

| Record | Contents |
|---|---|
| `application_answers` table | Every answer given (unasked questions are simply absent) |
| `decisions` table | Decision, probability, threshold, model version, latency, approved loan amount and explanation factors |
| `audit_events` table | Each step: `APPLICATION_CREATED`, `ANSWERS_SAVED` (which questions were answered), `APPLICATION_SUBMITTED`, `MODEL_DECISION_RECORDED` (the model inputs, which questions were asked or skipped, and the score) |
| Application log | The same as the audit events |

**Masking.** In the audit events and application log, the pincode is masked to
its first three digits (for example `560XXX`). The applicant's browser keeps
only an opaque application ID; answers are not stored in the browser.

**What applicants see.** The result screen shows only the outcome and the next
step, never the probability, threshold, model version or explanation factors.
The decision API response still includes these fields for audit, so they are
visible in the browser's network tools even though the page never displays
them.

**Saarthi.** The assistant receives only the typed question and recent Saarthi
chat turns. It is instructed never to ask for personal details.

## 8. Fairness

Gender is not a model input. On held-out predictions over all 108,403 records
(model comparison, deployed recipe at its 40% cutoff):

| Group | Applications | Historical decline rate | Flagged by the model | DECLINED recall |
|---|---:|---:|---:|---:|
| Women | 25,384 | 5.28% | 12.3% | 37.7% |
| Men | 83,019 | 5.24% | 12.2% | 40.7% |

Women and men are flagged at the same rate, in line with their equal
historical decline rates. The model catches a slightly smaller share of
women's historical declines. All the compared models show the same small gap.

Fairness is **not established**:
- **Pincode** is a strong signal and can act as a proxy for community.
- **Age** is a direct input.

Retraining without pincode and/or age, and comparing outcomes across groups, is
the recommended next step.

## 9. Limitations

- **Labels are historical decisions, not repayment outcomes.** The model
  predicts past approve/decline behaviour, not default risk.
- **Most declines are still missed.** About 60% of historical declines are
  missed, and about 5 of every 6 flagged applications were historically
  approved.
- **Stopping early changes about 1% of decisions.** For about 1 applicant in
  100 the chatbot's early decision differs from the decision it would reach
  with all six answers. On the validation split, a tighter stopping rule
  (`ABC_ADAPTIVE_MAX_FLIP_RISK=0.03`) cut that from 0.7% to 0.3% for about 0.2
  more questions.
- **The five-fold estimate assumes the hidden test set comes from the same
  population.** A set from a later period or different regions could score
  lower. Only the hidden test set is a fully independent check.
- **The optional follow-up answers are not verified or scored.** They help the
  sanction team, but the instant decision does not use them.
- **X and Y are not field-tested.** X is an estimate, and Y was measured on a
  development laptop, not production hardware.
