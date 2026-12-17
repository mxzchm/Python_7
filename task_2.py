"""Задача 2. Целочисленное программирование: задача о рюкзаке (milp)."""
from itertools import product

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

weights = np.array([20, 30, 40, 25, 15, 35, 10, 45, 50, 20])
values = np.array([40, 60, 70, 50, 30, 65, 20, 80, 90, 35])
CAPACITY = 100

# milp минимизирует -> берём -values
c = -values
constraint = LinearConstraint(weights.reshape(1, -1), lb=-np.inf, ub=CAPACITY)   # сумма весов <= 100
integrality = np.ones(len(weights))          # 1 = переменная целочисленная
bounds = Bounds(0, 1)                        # целая в [0, 1] = бинарная

res = milp(c=c, constraints=constraint, integrality=integrality, bounds=bounds)

x = np.round(res.x).astype(int)
chosen = np.flatnonzero(x)
print("Статус:", res.status, "-", res.message)
print("Выбранные предметы (номера с 1):", (chosen + 1).tolist())
print("Веса:    ", weights[chosen].tolist(), "-> суммарный вес", int(weights @ x), f"(лимит {CAPACITY})")
print("Ценности:", values[chosen].tolist(), "-> суммарная ценность", int(values @ x))

# ---- проверка полным перебором (2^10 = 1024 варианта)
best_val, best_set = -1, None
for mask in product([0, 1], repeat=len(weights)):
    m = np.array(mask)
    if weights @ m <= CAPACITY and values @ m > best_val:
        best_val, best_set = int(values @ m), m
print(f"\nПроверка перебором: максимум = {best_val}, milp = {int(values @ x)}")
assert best_val == int(values @ x)
print("Решение milp оптимально: OK")
