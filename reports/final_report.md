# ABC Credit Loan Approval Chatbot: Final Report

This is the short report the project brief asks for (§9). Detail and evidence sit
in the linked documents:
[data findings](phase_a_findings.md),
[data analysis and model development](modeling/data_analysis_report.md) and the
[model card](../docs/model/model_card.md).

**Summary.** The chatbot asks **eight short questions**. They branch: the
vehicle list depends on the vehicle type, and the last question depends on
whether the applicant has an active loan. It collects **no identity details**
(no name, phone number, PAN or documents), and returns **Approve or Decline**
from a trained CatBoost model.

| Target | Value |
|---|---|
| Completion time (X) | **2 minutes** |
| Decision time (Y) | **1 second**; measured median 291 ms, 95th percentile 332 ms |
| Expected accuracy on unseen data | **87.2%** (five unseen folds: 86.7–88.2%) |
| Expected DECLINED recall on unseen data | **40.8%** |

## 1. Fields kept and why

### The question flow

The conversation is dynamic: what is asked next depends on earlier answers.

```
Age → PIN code → Vehicle type ─┬─ Motorcycle → list of 50 motorcycles ─┐
                               ├─ Scooter    → list of 24 scooters     ├→ On-road price → Loan amount → Active loans?
                               ├─ Moped      → list of 6 mopeds        │      ├─ No  → "What do you do for a living?"
                               └─ Electric   → list of 7 e-bikes      ─┘      └─ Yes → "What is your monthly take-home income?"
```

- **Vehicle type → model list.** The applicant picks from the relevant 6–50
  models instead of all 87, which is faster and avoids mismatches.
- **Active loans → follow-up.** Applicants with no active loan are asked their
  occupation; applicants already repaying a loan are asked their monthly
  income. Answering the wrong branch's question is rejected by the backend.
- **Validation also adapts.** The loan amount cannot exceed the price entered
  just before it, and ages outside 18–60 are refused.

### What the model uses

| Asked of the applicant | Model features derived from it |
|---|---|
| Age | `Age` |
| Six-digit PIN code | `Pincode` (as 2–5 digit prefixes), `Final_Tier` (looked up) |
| Vehicle type, then model (from the catalogue) | `Model_Description`, `Make_Code`, `Model_Variant`, `Product_Code` (looked up) |
| On-road vehicle price | Used only to compute `LTV` |
| Loan amount | `Loan_Amount`, `LTV` = loan ÷ price × 100 |
| Any active loans? | `PAST_LOANS_ACTIVE` |
| Occupation *or* monthly income (follow-up) | Not scored: stored for the sanction stage (see below) |

Seven answers supply ten model features. The backend derives the rest, so the
applicant is never asked for them.

**Why these inputs.** The brief notes that too many questions discourage
applicants. In profile-grouped training folds, CatBoost with all 14 candidate
fields scored average precision (AP) 0.1702, and the six core questions scored
0.1676. The difference is −0.0027 (95% interval −0.0054 to −0.0002), about 0.4%
more false flags.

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
| 65 zero-LTV records | Retained in the packaged model. Treating them as missing was tested separately. |
| 8 identical inputs with conflicting labels; 11 repeated inputs | Removed before splitting, leaving 108,403 records. |
| High cardinality (13,999 pincodes, 87 vehicle models) | Native CatBoost categories. Pincode is reduced to 2–5 digit prefixes, which also limits how precisely location is used. |
| Unseen categories at prediction time | The pipeline treats them as unknown instead of failing. |
| Mis-encoded dash in 4 vehicle names | Exact source values are kept for the model. Applicants see cleaned labels. |

All learned preprocessing is fitted on the training split only.

## 3. Model choice

The model is a **CatBoost classifier** (`catboost-minimal-v3`: 600 iterations,
depth 4, learning rate 0.05, L2 10, seed 42). The final model is trained on all
108,403 labelled records (§4).

Alternatives that did not beat it:
- logistic regression, random forest, extra trees
- LightGBM and XGBoost, and blends with CatBoost
- neural networks, EBM and stacking
- class weights, undersampling and calibration

All landed between AP 0.15 and 0.177. The information in the fields, not the
algorithm, limits performance.

CatBoost handles the high-cardinality categories natively and is fast enough
for real-time decisions. It also supports SHAP explanations for audit. These
explanations are stored but not shown to applicants.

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

During development the model (`catboost-minimal-v2`) was trained on a 70%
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
the hidden test set:

| Unseen fold | Accuracy | DECLINED precision | DECLINED recall | DECLINED F1 | Average precision |
|---|---:|---:|---:|---:|---:|
| 1 | 87.0% | 18.4% | 42.8% | 0.257 | 0.195 |
| 2 | 88.2% | 18.7% | 37.1% | 0.249 | 0.173 |
| 3 | 86.7% | 18.0% | 43.3% | 0.254 | 0.186 |
| 4 | 87.1% | 18.2% | 41.4% | 0.253 | 0.191 |
| 5 | 86.8% | 17.0% | 39.2% | 0.237 | 0.171 |
| **Mean** | **87.2%** | **18.1%** | **40.8%** | **0.250** | **0.183** |
| Standard deviation | 0.6 pts | 0.6 pts | 2.6 pts | 0.008 | 0.011 |

Other means: APPROVED precision 96.5%, APPROVED recall 89.7%, balanced accuracy
65.3%, macro F1 0.590, ROC AUC 0.783, and 11.9% of applications flagged.

**Why the hidden test result should be at least this good.**
- Results are stable: accuracy stayed within 86.7–88.2% across five unseen
  sets, and matched the development validation and test results above.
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
flagging about 12% of applications, which lowers accuracy. Accuracy alone is
therefore not a useful measure here.

### 4.3 Threshold

**Decision rule.** The model declines an application when its probability of
decline is at least **0.11275**. It approves every other application.

**How it was chosen.** The cutoff is the highest one that catches 40% of
historical declines in out-of-fold predictions over all labelled records. The
alternatives, from the same predictions (108,403 applications, 5,695
historical declines):

| Cutoff | Recall target | Applications flagged | DECLINED precision |
|---|---:|---:|---:|
| 0.1386 | 30% | 7.5% | 20.9% |
| **0.1127** | **40%** | **11.5%** | **18.3%** |
| 0.0916 | 50% | 16.6% | 15.9% |
| 0.0737 | 60% | 22.7% | 13.9% |

**The business trade-off.** On the development test set (§4.1, v2 model):
- Going from the 30% point to the 40% point caught 81 more risky applicants but
  turned away 575 more good customers: about **7 good customers lost for each
  extra risky applicant caught**.
- Going on to the 50% point cost about 9 good customers per extra risky
  applicant.

So the 40% point is the right cutoff if one missed risky applicant costs ABC
Credit roughly 7–9 times what it loses by turning away a good customer. A
default can wipe out most of the loan principal, while a lost customer costs
only the margin on that loan, so a ratio in this range is plausible.
- If ABC Credit's own loss figures put the ratio below 7, use the 30% point.
- If they put it above 9, use the 50% point.

**Hidden test set.** Predictions are produced with:

```powershell
uv run --project backend python -m abc_credit.modeling.predict_batch --input <test.csv> --model models/catboost_minimal_v3/decision_model.joblib
```

Output goes to `reports/generated/predictions.csv` (`ID`, `Decision`,
`probability_declined`, `threshold`, `model_version`). The file can be CSV
(comma or semicolon) or Excel, and can carry every original column; the model
uses only its ten, and column names are matched ignoring case and spaces.
Step-by-step instructions for evaluators are at the top of `README.md`. If the file includes a
`Decision` column, the same metrics are printed. The test file has not been
provided yet, so these results are pending.

To reproduce the model and the five-fold estimate:

```powershell
uv run --project backend python -m abc_credit.modeling.package_catboost_branching --design six_questions --version catboost-minimal-v3 --output models/catboost_minimal_v3
```

## 5. Latency: Y = 1 second

Y is measured from the applicant's final input (pressing *Submit*) to the
Approve/Decline response. It covers the HTTP request, database writes, model
inference, the SHAP explanation for the audit record, and the response.

| Measure | Value |
|---|---|
| Median | 291 ms |
| 95th percentile | 332 ms |
| Maximum | 449 ms |

These figures come from 100 runs of synthetic applications against the running
API on the development laptop, using a local database. To reproduce:

```powershell
uv run --project backend benchmark-latency --runs 100
```

The model call alone takes about 60 ms. Most of the remaining time is the
explanation and the database writes.

**Why Y = 1 s.** It is about three times the measured 95th percentile, leaving
headroom for a slower server or network. It still feels instant: it is well
below the roughly 2-second point where waiting becomes noticeable in a
conversation.

## 6. Completion time: X = 2 minutes

The applicant makes ten interactions: consent, eight answers, and submit. No
identity checks, OTP or uploads are involved. Estimated reading and answering
time per step:

| Step | Estimate |
|---|---|
| Consent | 5 s |
| Age | 5 s |
| PIN code | 7 s |
| Vehicle type | 4 s |
| Vehicle model (from the shorter, filtered list) | 10–20 s |
| Vehicle price | 8–10 s |
| Loan amount | 8–10 s |
| Active loans | 4 s |
| Occupation or monthly income | 5–8 s |
| Review and submit | 10–15 s |
| Decision returned (Y) | < 1 s |
| **Total** | **≈ 70–95 s** |

**Why X = 2 minutes.** It gives margin for slower readers and Hindi users while
staying well below typical form-abandonment times. The vehicle-type question
adds a few seconds but shortens the model list from 87 to at most 50, which
saves about as much time as it costs.

These per-step times are estimates. Sessions with real participants are listed
in [the validation checklist](../frontend/VALIDATION_CHECKLIST.md) and should
confirm X.

## 7. Privacy, PII masking and logging

**PII minimisation.** The chatbot never asks for name, phone number, PAN,
Aadhaar, gender, caste, religion or documents. Monthly income is asked only of
applicants with an active loan; it is stored for the sanction stage and is not
a model input.

**What is recorded (brief §2d):**

| Record | Contents |
|---|---|
| `application_answers` table | Every answer, including the follow-up |
| `decisions` table | Decision, probability, threshold, model version, latency and explanation factors |
| `audit_events` table | Each step: `APPLICATION_CREATED`, `ANSWERS_SAVED` (which questions were answered), `APPLICATION_SUBMITTED`, `MODEL_DECISION_RECORDED` (all ten model feature values and the score) |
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

Gender is not a model input. On validation, the predicted decline rate is 12.1%
for women and 12.3% for men. DECLINED recall is 38.2% for women and 39.7% for
men. On the internal test set, these figures are 12.7% and 11.9% for the
predicted decline rate, and 43.1% and 40.8% for recall.

Fairness is **not established**:
- **Pincode** is the second-strongest signal and can act as a proxy for
  community.
- **Age** is a direct input.

Retraining without pincode and/or age, and comparing outcomes across groups, is
the recommended next step. It needs the training data.

## 9. Limitations

- **Labels are historical decisions, not repayment outcomes.** The model
  predicts past approve/decline behaviour, not default risk.
- **Most declines are still missed.** About 60% of historical declines are
  missed, and about 5 of every 6 flagged applications were historically
  approved.
- **The five-fold estimate assumes the hidden test set comes from the same
  population.** A set from a later period or different regions could score
  lower. Only the hidden test set is a fully independent check.
- **The follow-up answers are not verified or scored.** They help the sanction
  team, but the instant decision does not use them.
- **X and Y are not field-tested.** X is an estimate, and Y was measured on a
  development laptop, not production hardware.
