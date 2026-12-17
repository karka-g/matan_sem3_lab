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


# Раздел 3.5
lam, mu, c_initial = 400, 50, 10
s = mu*c_initial - lam

# 3.5.1
def delay(x): return 1 / (mu*x[1] - x[0])
point = np.array([lam, c_initial], dtype=float)
h = np.logspace(-10, 1, 150)
plt.figure()
for central, label in [(False, 'Односторонняя'), (True, 'Центральная')]:
    err = [abs(partial(delay, point, 0, hi, central) - 1/s**2) for hi in h]
    i = np.argmin(err)
    print(f'3.5.1 {label}: h={h[i]:.6g}, ошибка={err[i]:.6g}')
    plt.loglog(h, err, label=label)
plt.xlabel('h'); plt.ylabel('Абсолютная ошибка')
plt.grid(True); plt.legend()
plt.savefig('figures/error_3_5_1.png', dpi=150); plt.close()

# 3.5.2
h = np.linspace(1, 99, 200)
plt.figure()
for m in [1, 2, 3]:
    prediction = sum(h**j / s**(j+1) for j in range(m+1))
    err = abs(prediction - 1/(s-h))
    print(f'3.5.2 порядок {m}: ошибка при h=99: {err[-1]:.6f}')
    plt.semilogy(h, err, label=f'Порядок {m}')
plt.xlabel('h'); plt.ylabel('Абсолютная ошибка, с')
plt.grid(True); plt.legend()
plt.savefig('figures/error_3_5_2.png', dpi=150); plt.close()

# 3.5.3
u0, k = 0.75, 5
q_star, c_star = u0/(1-u0), lam/(mu*u0)
A = lam*(1-u0)**2/u0
nu = np.roots([1, A, k*A])
dt_exact = min(-2*z.real/abs(z)**2 for z in nu)
q0, c0 = q_star + 1e-5, c_star
for dt in np.arange(0.9*dt_exact, 1.1*dt_exact, 0.0001):
    t, q, c = simulate_euler(lam, mu, u0, k, q0, c0, dt, 100*dt)
    d = np.hypot((q-q_star)/q_star, (c-c_star)/c_star)
    if max(d[-20:]) > max(d[-40:-20]):
        print(f'3.5.3: теория={dt_exact:.6f}, эксперимент={dt:.6f}')
        break
fig, axes = plt.subplots(2, 1, sharex=True)
for dt in [0.98*dt_exact, 1.02*dt_exact]:
    t, q, c = simulate_euler(lam, mu, u0, k, q0, c0, dt, 3)
    axes[0].plot(t, q, label=f'dt={dt:.5f}')
    axes[1].plot(t, c, label=f'dt={dt:.5f}')
for ax, name in zip(axes, ['q(t)', 'c(t)']):
    ax.set_ylabel(name); ax.grid(True); ax.legend()
axes[1].set_xlabel('Время, с')
fig.tight_layout()
plt.savefig('figures/euler_3_5_3.png', dpi=150); plt.close()

# 3.5.4
for u0 in [0.6, 0.75, 0.9]:
    q_star, c_star = u0/(1-u0), lam/(mu*u0)
    A = lam*(1-u0)**2/u0
    k_star = A/4
    dc = 1e-4*c_star
    for dt in [0.01/A, 0.005/A]:
        for k in k_star*np.arange(0.9, 2.001, 0.01):
            t, q, c = simulate_euler(lam, mu, u0, k, q_star, c_star+dc, dt, 50/A)
            d = (c-c_star)/dc
            signs = np.sign(d[abs(d) > 1e-7])
            if np.sum(signs[1:] != signs[:-1]) >= 2:
                print(f'3.5.4: u0={u0}, теория={k_star:.6f}, dt={dt:.6g}, порог={k:.6f}')
                break

# 3.5.5
def cost(x):
    c1, c2 = x
    return c1+c2+800*(1/(50*c1-400)+1/(80*c2-400))
optimum = np.array([12, 5+np.sqrt(10)])
X, Y = np.meshgrid(np.linspace(8.3, 14, 150), np.linspace(5.3, 12, 150))
Z = cost([X, Y])
plt.figure(figsize=(8, 5))
plt.contour(X, Y, Z, levels=20)
for decreasing, label in [(False, 'Постоянный шаг'), (True, 'Убывающий шаг')]:
    path = gradient_descent(cost, [10, 10], 0.5, decreasing)
    print(f'3.5.5 {label}: итерации={len(path)-1}, точка={path[-1]}, затраты={cost(path[-1]):.9f}')
    plt.plot(path[:,0], path[:,1], 'o-', markersize=3, label=label)
plt.plot(*optimum, 'k*', label='Аналитический минимум')
plt.xlabel('c1'); plt.ylabel('c2'); plt.legend()
plt.savefig('figures/descent_3_5_5.png', dpi=150); plt.close()
