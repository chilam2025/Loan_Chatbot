# hgb-adaptive-v3: adaptive questioning report

Generated 2026-12-02T20:29:41.354982+00:00. Trained on all 108,403 labelled records; cutoff 0.11475 from out-of-fold scores (highest cutoff reaching 40% DECLINED recall).

## Expected unseen performance (nested 5-fold, profile-grouped)

Same procedure as `catboost-minimal-v3`. In each outer fold the held-out applicants are scored with all six answers, and 1,000 of them are run through the simulated chatbot. Mean (range over the five folds).

| | Adaptive chatbot | All six answers |
|---|---|---|
| Scored questions asked | 3.73 (3.66–3.78) | 6 |
| Screens shown | 3.73 | 6 |
| Same decision as with all six answers | 99.0% (98.7%–99.2%) | 100% |
| Accuracy | 86.1% (85.2%–86.9%) | 86.0% (85.6%–86.6%) |
| Balanced accuracy | 64.0% (61.7%–66.9%) | 65.2% (64.4%–66.7%) |
| DECLINED recall | 39.0% (33.8%–46.3%) | 41.9% (40.0%–45.6%) |
| DECLINED precision | 18.1% (12.9%–20.9%) | 16.8% (16.3%–17.4%) |
| Average precision | — | 0.1717 |
| DECLINED recall on the chatbot's applicants | 39.0% (33.8%–46.3%) | 42.3% (37.5%–46.7%) |

Policy: stop when flip risk ≤ 5%, at least 2 questions, always ask age; vehicle question cost 2.0 in close calls (weight 0.03); the vehicle is one screen, models grouped by type.
