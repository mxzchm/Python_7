"""Задача 3. Портфель Марковица: minimize (SLSQP) с ограничениями."""
import numpy as np
from scipy.optimize import minimize

mu = np.array([0.10, 0.12, 0.15])
sigma = np.array([
    [0.04, 0.01, 0.00],
    [0.01, 0.09, 0.02],
    [0.00, 0.02, 0.16],
])
TARGET = 0.12


def variance(w):
    return w @ sigma @ w


def variance_grad(w):                       # градиент 2*Sigma*w ускоряет и стабилизирует SLSQP
    return 2 * sigma @ w


constraints = [
    {"type": "eq", "fun": lambda w: w.sum() - 1.0},          # sum(w) = 1
    {"type": "ineq", "fun": lambda w: mu @ w - TARGET},      # mu'w - 0.12 >= 0
]
bounds = [(0.0, 1.0)] * 3                                      # w >= 0 (без коротких продаж)
w0 = np.full(3, 1 / 3)

res = minimize(variance, w0, jac=variance_grad, method="SLSQP", bounds=bounds, constraints=constraints,
               options={"ftol": 1e-12, "maxiter": 500})

w = res.x
print("Статус:", res.success, "-", res.message)
print("Веса портфеля: w1 = %.4f, w2 = %.4f, w3 = %.4f" % tuple(w))
print(f"Сумма весов           = {w.sum():.6f}")
print(f"Ожидаемая доходность  = {mu @ w:.6f} (>= {TARGET})")
print(f"Дисперсия             = {variance(w):.6f}")
print(f"Стандартное отклонение = {np.sqrt(variance(w)):.4f}")
print(f"Минимальный вес       = {w.min():.2e} (>= 0)")
assert res.success and abs(w.sum() - 1) < 1e-8 and mu @ w >= TARGET - 1e-8 and w.min() >= -1e-8

# ---- проверка перебором по сетке допустимых портфелей
best = (np.inf, None)
grid = np.linspace(0, 1, 501)
for a in grid:
    for b in grid[grid <= 1 - a + 1e-12]:
        wt = np.array([a, b, 1 - a - b])
        if mu @ wt >= TARGET - 1e-12 and variance(wt) < best[0]:
            best = (variance(wt), wt)
print(f"\nПроверка сеткой (шаг 0.002): min дисперсия = {best[0]:.6f}, веса = {np.round(best[1], 3)}")
assert variance(w) <= best[0] + 1e-6
print("SLSQP не хуже перебора по сетке: OK")

# ---- сравнение с равными весами
we = np.full(3, 1 / 3)
print(f"\nРавные веса: доходность {mu @ we:.4f}, дисперсия {variance(we):.4f} (хуже по риску)")
