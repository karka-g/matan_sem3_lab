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


# Раздел 2.2

R = 1.0
H = 2.0

I22_exact = 5 * np.pi / 2
V22_exact = np.pi

n_vals_cyl = [8, 16, 32, 64]

res_I22 = [
    midpoint_cyl(R, H, n)
    for n in n_vals_cyl
]

res_V22 = [
    midpoint_cyl_volume(R, H, n)
    for n in n_vals_cyl
]

h_vals_cyl = [1 / n for n in n_vals_cyl]

print("\nРаздел 2.2")
print("n | h | I_n | Абсолютная ошибка | Относительная ошибка, %")

for n, value in zip(n_vals_cyl, res_I22):
    abs_error = abs(value - I22_exact)
    rel_error = abs_error / abs(I22_exact) * 100

    print(
        f"{n:2d} | {1/n:.5f} | {value:.9f} | "
        f"{abs_error:.9f} | {rel_error:.6f}"
    )

print("\nПроверка объема")
print("n | V_n | V точное | Абсолютная ошибка")

for n, value in zip(n_vals_cyl, res_V22):
    print(
        f"{n:2d} | {value:.9f} | "
        f"{V22_exact:.9f} | "
        f"{abs(value - V22_exact):.9f}"
    )

plt.figure(figsize=(8, 5))

plt.loglog(
    h_vals_cyl,
    np.abs(np.array(res_I22) - I22_exact),
    'o-',
    label='Интеграл I2.2'
)

plt.loglog(
    h_vals_cyl,
    np.abs(np.array(res_V22) - V22_exact),
    's-',
    label='Объем'
)

plt.xlabel('Нормированный шаг h = 1/n')
plt.ylabel('Абсолютная ошибка')
plt.title('Зависимость ошибки от шага для раздела 2.2')
plt.grid(True, which='both', linestyle='--', alpha=0.7)
plt.legend()

plt.savefig('figures/error_2_2.png', dpi=150)
plt.close()


# Раздел 2.3

R_sph = 1.0

I23_exact = 2 * np.pi / 15
V23_exact = 2 * np.pi / 3

n_vals_sph = [8, 16, 32, 64]

res_I23 = [
    midpoint_sph(R_sph, n)
    for n in n_vals_sph
]

res_V23 = [
    midpoint_sph_volume(R_sph, n)
    for n in n_vals_sph
]

h_vals_sph = [1 / n for n in n_vals_sph]

print("\nРаздел 2.3")
print("n | h | I_n | Абсолютная ошибка | Относительная ошибка, %")

for n, value in zip(n_vals_sph, res_I23):
    abs_error = abs(value - I23_exact)
    rel_error = abs_error / abs(I23_exact) * 100

    print(
        f"{n:2d} | {1/n:.5f} | {value:.9f} | "
        f"{abs_error:.9f} | {rel_error:.6f}"
    )

print("\nПроверка объема полушара")
print("n | V_n | V точное | Абсолютная ошибка")

for n, value in zip(n_vals_sph, res_V23):
    print(
        f"{n:2d} | {value:.9f} | "
        f"{V23_exact:.9f} | "
        f"{abs(value - V23_exact):.9f}"
    )

plt.figure(figsize=(8, 5))
plt.loglog(
    h_vals_sph,
    np.abs(np.array(res_I23) - I23_exact),
    'o-',
    label='Интеграл I2.3'
)
plt.loglog(
    h_vals_sph,
    np.abs(np.array(res_V23) - V23_exact),
    's-',
    label='Объем полушара'
)
plt.xlabel('Шаг h = 1/n')
plt.ylabel('Абсолютная ошибка')
plt.title('Зависимость ошибки от шага для раздела 2.3')
plt.grid(True, which='both', linestyle='--', alpha=0.7)
plt.legend()
plt.savefig('figures/error_2_3.png', dpi=150)
plt.close()