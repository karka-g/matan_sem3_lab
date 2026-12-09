import os
import numpy as np
import matplotlib.pyplot as plt
from solution import *

os.makedirs("figures", exist_ok=True)

# Параметры
a, b, c = 1.0, 2.0, 1.0
I1_exact = 13.0 / 3.0
I21_exact = 4.0
V_exact = 2.0

# Раздел 1
n_vals_2d = [4, 8, 16, 32, 64]
res_I1_mid = [midpoint_2d(f1, a, b, n) for n in n_vals_2d]
res_I1_trap = [trapezoid_2d(f1, a, b, n) for n in n_vals_2d]
h_vals_2d = [1/n for n in n_vals_2d]

plt.figure(figsize=(8, 5))
plt.loglog(h_vals_2d, np.abs(np.array(res_I1_mid) - I1_exact), 'o-', label='Средние прямоугольники')
plt.loglog(h_vals_2d, np.abs(np.array(res_I1_trap) - I1_exact), 's-', label='Трапеции')
plt.xlabel('Шаг h = 1/n'); plt.ylabel('Абсолютная ошибка')
plt.title('Зависимость ошибки от шага для I1')
plt.grid(True, which='both', linestyle='--', alpha=0.7); plt.legend()
plt.savefig('figures/error_I1.png', dpi=150); plt.close()

# Раздел 2.1
n_vals_3d = [8, 16, 32, 64]
res_I21 = [midpoint_3d(g_rot, a, b, c, n) for n in n_vals_3d]
res_V = [midpoint_3d(lambda u,v,w: 1.0, a, b, c, n) for n in n_vals_3d]
h_vals_3d = [1/n for n in n_vals_3d]

plt.figure(figsize=(8, 5))
plt.loglog(h_vals_3d, np.abs(np.array(res_I21) - I21_exact), 'o-', label='Интеграл I2.1')
plt.loglog(h_vals_3d, np.abs(np.array(res_V) - V_exact), 's-', label='Объем')
plt.xlabel('Шаг h = 1/n'); plt.ylabel('Абсолютная ошибка')
plt.title('Зависимость ошибки от шага для раздела 2.1')
plt.grid(True, which='both', linestyle='--', alpha=0.7); plt.legend()
plt.savefig('figures/error_2_1.png', dpi=150); plt.close()