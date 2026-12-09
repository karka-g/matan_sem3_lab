import os
import numpy as np
import matplotlib.pyplot as plt
from solution import *

os.makedirs("figures", exist_ok=True)

a, b = 1.0, 2.0
I1_exact = 13.0 / 3.0
I2_exact = 1.0

n_vals = np.array([4, 8, 16, 32, 64])
h_vals = 1.0 / n_vals

res_I1_mid, res_I1_trap = [], []
res_I2_mid, res_I2_trap = [], []

for n in n_vals:
    res_I1_mid.append(midpoint_2d(f1, a, b, n))
    res_I1_trap.append(trapezoid_2d(f1, a, b, n))
    res_I2_mid.append(midpoint_triangle(a, b, n))
    res_I2_trap.append(trapezoid_triangle(a, b, n))

err_I1_mid = np.abs(np.array(res_I1_mid) - I1_exact)
err_I1_trap = np.abs(np.array(res_I1_trap) - I1_exact)
err_I2_mid = np.abs(np.array(res_I2_mid) - I2_exact)
err_I2_trap = np.abs(np.array(res_I2_trap) - I2_exact)


def plot_errors(h, err_mid, err_trap, title, filename):
    plt.figure(figsize=(8, 5))

    mask_mid = err_mid > 0
    mask_trap = err_trap > 0

    # Если все ошибки нулевые (как в I2)
    if not np.any(mask_mid) and not np.any(mask_trap):
        plt.text(0.5, 0.5, 'Абсолютная ошибка равна нулю\nдля всех значений n',
                 ha='center', va='center', fontsize=14)
        plt.title(title)
        plt.axis('off')  # Выключаем оси, так как логарифм нуля не существует
    else:
        if np.any(mask_mid):
            plt.loglog(h[mask_mid], err_mid[mask_mid], 'o-', label='Средние прямоугольники')
        if np.any(mask_trap):
            plt.loglog(h[mask_trap], err_trap[mask_trap], 's-', label='Трапеции')
        plt.xlabel('Шаг h = 1/n')
        plt.ylabel('Абсолютная ошибка')
        plt.title(title)
        plt.grid(True, which='both', linestyle='--', alpha=0.7)
        plt.legend()

    plt.savefig(f'figures/{filename}', dpi=150)
    plt.close()


plot_errors(h_vals, err_I1_mid, err_I1_trap, 'Зависимость ошибки от шага для I1', 'error_I1.png')
plot_errors(h_vals, err_I2_mid, err_I2_trap, 'Зависимость ошибки от шага для I2', 'error_I2.png')

print("\nГрафики успешно сохранены в папку figures/")