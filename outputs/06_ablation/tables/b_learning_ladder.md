### (b) Learning ladder: cum. MSE (mean ± std over seeds) and what each step buys (%; negative = better)

| dataset | Hedge (alpha=0) | Algorithm 1 (fixed share) | Alg. 1, learned (eta, alpha) | Alg. 1 + residual MLP (proposed) | Plain MLP gate (no backbone) | step hedge->alg1 (%) | step alg1->alg1_learned (%) | step alg1_learned->proposed (%) | step proposed->plain_mlp (%) |
|---|---|---|---|---|---|---|---|---|---|
| syn_n1_T500 | 0.5331 ± 0.0764 | 0.5263 ± 0.0772 | 0.5262 ± 0.0774 | 0.5260 ± 0.0772 | 0.5335 ± 0.0769 | -1.314 | -0.020 | -0.040 | 1.462 |
| syn_n1_T2000 | 0.4853 ± 0.0221 | 0.4800 ± 0.0214 | 0.4800 ± 0.0215 | 0.4799 ± 0.0213 | 0.4844 ± 0.0208 | -1.089 | -0.004 | -0.008 | 0.945 |
| syn_n1_Tinf | 0.6172 ± 0.0038 | 0.6172 ± 0.0038 | 0.6172 ± 0.0038 | 0.6172 ± 0.0038 | 0.6181 ± 0.0038 | 0.000 | 0.003 | -0.005 | 0.149 |
| syn_n3_T500 | 1.8864 ± 0.3164 | 1.8259 ± 0.3194 | 1.8256 ± 0.3189 | 1.8244 ± 0.3181 | 1.8534 ± 0.3194 | -3.284 | -0.010 | -0.064 | 1.614 |
| syn_n3_T2000 | 1.4141 ± 0.3777 | 1.3766 ± 0.3643 | 1.3751 ± 0.3648 | 1.3751 ± 0.3646 | 1.3825 ± 0.3658 | -2.609 | -0.120 | 0.003 | 0.554 |
| syn_n3_Tinf | 1.8480 ± 0.2649 | 1.8480 ± 0.2649 | 1.8569 ± 0.2662 | 1.8480 ± 0.2649 | 1.8506 ± 0.2663 | 0.000 | 0.480 | -0.478 | 0.139 |
| drift_ar1 | 0.5519 ± 0.0031 | 0.5475 ± 0.0026 | 0.5475 ± 0.0026 | 0.5475 ± 0.0027 | 0.5538 ± 0.0024 | -0.783 | 0.002 | -0.007 | 1.155 |
| etth1 | 0.9992 ± 0.0000 | 0.9826 ± 0.0000 | 0.9826 ± 0.0000 | 0.9793 ± 4.235e-05 | 0.9800 ± 4.277e-04 | -1.659 | -0.007 | -0.335 | 0.080 |
| sunspots | 0.1479 ± 0.0000 | 0.1479 ± 0.0000 | 0.1531 ± 0.0000 | 0.1478 ± 6.301e-05 | 0.1478 ± 6.948e-04 | 0.000 | 3.498 | -3.440 | -0.024 |

Standard deviations are across seeds. Fixed-share and learned-(eta, alpha) rules are deterministic given the data; neural gates also vary with initialization. Real-data seed variation therefore measures initialization sensitivity, not data uncertainty.
