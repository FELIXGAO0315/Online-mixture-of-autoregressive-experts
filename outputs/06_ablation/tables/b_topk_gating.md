### (b) Top-k sparse gating vs full softmax (relative to Algorithm 1 with full softmax)

| dataset | variant | cum_mse | rel_vs_alg1_pct |
|---|---|---|---|
| syn_n1_T500 | alg1 (full softmax) | 0.5263 ± 0.0772 | 0.000 ± 0.000 |
| syn_n1_T500 | proposed (full softmax) | 0.5260 ± 0.0772 | -0.060 ± 0.010 |
| syn_n1_T500 | alg1 top1 | 0.5290 ± 0.0772 | 0.528 ± 0.132 |
| syn_n1_T500 | proposed top1 | 0.5290 ± 0.0772 | 0.528 ± 0.132 |
| syn_n1_T500 | alg1 top2 | 0.5270 ± 0.0771 | 0.138 ± 0.052 |
| syn_n1_T500 | proposed top2 | 0.5267 ± 0.0769 | 0.087 ± 0.163 |
| syn_n1_T500 | alg1 top3 | 0.5265 ± 0.0772 | 0.033 ± 0.012 |
| syn_n1_T500 | proposed top3 | 0.5260 ± 0.0768 | -0.054 ± 0.108 |
| syn_n3_T500 | alg1 (full softmax) | 1.8259 ± 0.3194 | 0.000 ± 0.000 |
| syn_n3_T500 | proposed (full softmax) | 1.8244 ± 0.3181 | -0.074 ± 0.057 |
| syn_n3_T500 | alg1 top1 | 1.8328 ± 0.3224 | 0.370 ± 0.096 |
| syn_n3_T500 | proposed top1 | 1.8328 ± 0.3224 | 0.370 ± 0.096 |
| syn_n3_T500 | alg1 top2 | 1.8275 ± 0.3201 | 0.086 ± 0.028 |
| syn_n3_T500 | proposed top2 | 1.8279 ± 0.3199 | 0.110 ± 0.041 |
| syn_n3_T500 | alg1 top3 | 1.8266 ± 0.3199 | 0.037 ± 0.025 |
| syn_n3_T500 | proposed top3 | 1.8260 ± 0.3196 | 0.004 ± 0.027 |
| etth1 | alg1 (full softmax) | 0.9826 ± 0.0000 | 0.000 ± 0.000 |
| etth1 | proposed (full softmax) | 0.9793 ± 4.235e-05 | -0.341 ± 0.004 |
| etth1 | alg1 top1 | 0.9887 ± 0.0000 | 0.616 ± 0.000 |
| etth1 | proposed top1 | 0.9887 ± 0.0000 | 0.616 ± 0.000 |
| etth1 | alg1 top2 | 0.9859 ± 0.0000 | 0.335 ± 0.000 |
| etth1 | proposed top2 | 0.9844 ± 4.842e-04 | 0.179 ± 0.049 |
| etth1 | alg1 top3 | 0.9844 ± 0.0000 | 0.176 ± 0.000 |
| etth1 | proposed top3 | 0.9813 ± 2.915e-04 | -0.136 ± 0.030 |
| sunspots | alg1 (full softmax) | 0.1479 ± 0.0000 | 0.000 ± 0.000 |
| sunspots | proposed (full softmax) | 0.1478 ± 6.301e-05 | -0.061 ± 0.043 |
| sunspots | alg1 top1 | 0.1480 ± 0.0000 | 0.033 ± 0.000 |
| sunspots | proposed top1 | 0.1480 ± 0.0000 | 0.033 ± 0.000 |
| sunspots | alg1 top2 | 0.1479 ± 0.0000 | 0.000 ± 0.000 |
| sunspots | proposed top2 | 0.1478 ± 3.260e-05 | -0.085 ± 0.022 |
| sunspots | alg1 top3 | 0.1479 ± 0.0000 | 0.000 ± 0.000 |
| sunspots | proposed top3 | 0.1478 ± 5.503e-05 | -0.064 ± 0.037 |
