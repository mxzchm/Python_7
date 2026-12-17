"""Задача 1. Линейное программирование (linprog).

Максимизировать 29*x1 + 45*x2 при ограничениях:
    x1 -  x2 - 3*x3        <= 5
  2*x1 + 8*x2 +   x3       = 60
  4*x1 + 4*x2        + x4  = 60
  0 <= x1;  0 <= x2 <= 5;  0 <= x3 <= 0.5;  x4 >= -3
"""
import numpy as np
from scipy.optimize import linprog

# linprog ТОЛЬКО МИНИМИЗИРУЕТ -> максимум f равен минимуму (-f), прибыль = -fun
profit = np.array([29, 45, 0, 0])
c = -profit

A_ub = np.array([[1, -1, -3, 0]])          # неравенство "<="
b_ub = np.array([5])
A_eq = np.array([[2, 8, 1, 0],             # равенства
                 [4, 4, 0, 1]])
b_eq = np.array([60, 60])
bounds = [(0, None), (0, 5), (0, 0.5), (-3, None)]

res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

print("Статус:", res.status, "-", res.message)
x = res.x
print("Оптимальный план: x1 = %.4f, x2 = %.4f, x3 = %.4f, x4 = %.4f" % tuple(x))
print(f"Максимальная прибыль: {-res.fun:.4f} (fun в linprog = {res.fun:.4f}, знак перевёрнут)")

# ---- проверка ограничений
print("\nПроверка ограничений:")
print(f"  x1 - x2 - 3x3     = {A_ub[0] @ x:.4f} <= 5")
print(f"  2x1 + 8x2 + x3    = {A_eq[0] @ x:.4f} = 60")
print(f"  4x1 + 4x2 + x4    = {A_eq[1] @ x:.4f} = 60")
assert A_ub[0] @ x <= 5 + 1e-9 and np.allclose(A_eq @ x, b_eq)
assert all((lo is None or v >= lo - 1e-9) and (hi is None or v <= hi + 1e-9) for v, (lo, hi) in zip(x, bounds))
print("Все ограничения выполнены: OK")
print("Запас по неравенству (slack):", res.slack, "| невязки равенств:", res.con)
