### Levinson-Durbin vs direct block-Toeplitz solve (biased sample autocovariances of a simulated VAR)

| n | true_order | orders_checked | valid_orders | max_abs_err_coefs | max_abs_err_sigma | levinson_ms | direct_all_orders_ms |
|---|---|---|---|---|---|---|---|
| 1 | 2 | 1..8 | 8 | 4.44e-16 | 6.66e-16 | 0.028 | 0.361 |
| 1 | 5 | 1..8 | 8 | 1.11e-16 | 1.11e-16 | 0.025 | 0.217 |
| 2 | 2 | 1..8 | 8 | 4.54e-16 | 4.44e-16 | 0.317 | 0.245 |
| 2 | 5 | 1..8 | 8 | 8.33e-17 | 2.22e-16 | 0.345 | 0.250 |
| 3 | 2 | 1..8 | 8 | 6.66e-16 | 6.66e-16 | 0.342 | 0.280 |
| 3 | 5 | 1..8 | 8 | 1.67e-16 | 4.44e-16 | 0.343 | 0.268 |
| 7 | 2 | 1..8 | 8 | 9.61e-16 | 5.11e-16 | 0.435 | 0.337 |
| 7 | 5 | 1..8 | 8 | 1.14e-16 | 4.44e-16 | 0.421 | 0.335 |
