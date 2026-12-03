### Wall-clock time to obtain all orders 1..L (n=3): Levinson-Durbin vs L direct solves. At L=8 Python overhead dominates; the O(L^2 n^3) vs O(L^4 n^3) gap shows as L grows.

| n | L | levinson_all_orders_ms | direct_all_orders_ms | speedup |
|---|---|---|---|---|
| 3 | 8 | 0.365 | 0.219 | 0.599 |
| 3 | 16 | 0.668 | 1.062 | 1.589 |
| 3 | 32 | 1.441 | 6.637 | 4.606 |
| 3 | 64 | 3.234 | 47.032 | 14.544 |
