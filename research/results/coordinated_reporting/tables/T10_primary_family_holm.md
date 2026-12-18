| id | description | estimate | group_ci_low | group_ci_high | block_ci_low | block_ci_high | p_two_sided_boot | p_holm | n_group_clusters | n_block_clusters | n_boot |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | Model C (C3aug) minus Model A (B4cal): clean Banglish ML macro-F1 | 0.0096 | -0.0038 | 0.0225 | -0.0063 | 0.0255 | 0.1560 | 0.4680 | 1534 | 21 | 2000 |
| P2 | Model C (C3aug) minus Model B (R9c): clean Bangla ML macro-F1 | -0.0356 | -0.0551 | -0.0163 | -0.0597 | -0.0154 | 0.0010 | 0.0060 | 1534 | 21 | 2000 |
| P3 | Model C minus A+B specialist reference: balanced clean ML macro-F1 | -0.0130 | -0.0265 | -0.0009 | -0.0311 | 0.0035 | 0.0370 | 0.1480 | 1534 | 21 | 2000 |
| P4 | SYN-S2 Banglish ML-F1 degradation: Model C minus Model A (positive = Model C degrades more) | -0.0085 | -0.0215 | 0.0048 | -0.0211 | 0.0027 | 0.2010 | 0.4680 | 1534 | 21 | 2000 |
| P5 | SYN-S2 Bangla ML-F1 degradation: Model C minus Model B (positive = Model C degrades more) | -0.0229 | -0.0404 | -0.0051 | -0.0506 | -0.0050 | 0.0090 | 0.0450 | 1534 | 21 | 2000 |
| P6 | Balanced S2 robustness R_bal (mean perturbed ML F1 over {Banglish, Bangla} x {SYN-S2, TYP-S2}): Model C minus A+B | 0.0019 | -0.0100 | 0.0143 | -0.0170 | 0.0208 | 0.7760 | 0.7760 | 1534 | 21 | 2000 |
