import os
import numpy as np
import matplotlib.pyplot as plt
from solution import (
    f1, midpoint_2d, trapezoid_2d,
    midpoint_triangle, trapezoid_triangle,
    g_rot, midpoint_3d
)

os.makedirs("figures", exist_ok=True)

# Параметры варианта 1
a = 1.0
b = 2.0
c = 1.0
alpha = np.pi / 6

# Точные (эталонные) значения
I1_exact = 13.0 / 3.0
I2_exact = 1.0
I21_exact = 4.0
V_exact = a * b * c

print(f"I1 (Точное): {I1_exact:.6f}")
print(f"I2 (Точное): {I2_exact:.6f}")
print(f"I2.1 (Точное): {I21_exact:.6f}")
print(f"Объем (Точное): {V_exact:.6f}\n")

# ================= Раздел 1 =================
n_vals_2d = [4, 8, 16, 32, 64]
res_I1_mid, res_I1_trap = [], []
res_I2_mid, res_I2_trap = [], []

for n in n_vals_2d:
    res_I1_mid.append(midpoint_2d(f1, a, b, n))
    res_I1_trap.append(trapezoid_2d(f1, a, b, n))
    res_I2_mid.append(midpoint_triangle(a, b, n))
    res_I2_trap.append(trapezoid_triangle(a, b, n))

# ================= Раздел 2.1 =================
n_vals_3d = [8, 16, 32, 64]
res_I21, res_V = [], []

for n in n_vals_3d:
    res_I21.append(midpoint_3d(g_rot, a, b, c, n))
    res_V.append(midpoint_3d(lambda u,v,w: 1.0, a, b, c, n))

# Построение графиков (пример для I1)
h_vals_2d = [1/n for n in n_vals_2d]
plt.figure(figsize=(8, 5))
plt.loglog(h_vals_2d, [abs(x - I1_exact) for x in res_I1_mid], 'o-', label='Средние прямоугольники')
plt.loglog(h_vals_2d, [abs(x - I1_exact) for x in res_I1_trap], 's-', label='Трапеции')
plt.xlabel('Шаг h = 1/n')
plt.ylabel('Абсолютная ошибка')
plt.title('Зависимость ошибки от шага для I1')
plt.grid(True, which='both', linestyle='--', alpha=0.7)
plt.legend()
plt.savefig('figures/error_I1.png', dpi=150)
plt.close()
