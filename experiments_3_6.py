import os
import numpy as np
import matplotlib.pyplot as plt
from solution import *
os.makedirs("figures", exist_ok=True)

# --- Раздел 3.6: реалистичная нагрузка и задержка регулятора ---
print("\nРаздел 3.6. Настройка в реалистичных условиях")
lam0_36, mu_36 = 400.0, 50.0
cost_a_36, cost_b_36 = 1.0, 2.0
u0_start_36, k_start_36 = 2.0 / 3.0, 50.0 / 3.0
q_history_36, c_history_36 = 2.0, 12.0
tau_36, dt_36, duration_36 = 0.01, 0.01, 86400.0
sim_kwargs_36 = dict(
    lam0=lam0_36, mu=mu_36, a_cost=cost_a_36, b_cost=cost_b_36,
    dt=dt_36, duration=duration_36, tau=tau_36,
    q_history0=q_history_36, c_history0=c_history_36
)

phi_start_36 = average_cost_36(u0_start_36, k_start_36, **sim_kwargs_36)
path_36, values_36 = gradient_descent_36(
    start=(u0_start_36, k_start_36), eps_u=1e-4, eps_k=1e-2,
    eta_u=0.005, eta_k=5e6, max_iter=25, tol=1e-10,
    **sim_kwargs_36
)
u0_opt_36, k_opt_36 = path_36[-1]
phi_opt_36 = values_36[-1]
reduction_36 = (phi_start_36 - phi_opt_36) / phi_start_36 * 100.0
print(f"Исходные настройки: u0={u0_start_36:.9f}, k={k_start_36:.9f}, Phi={phi_start_36:.12f}")
print(f"Найденные настройки: u0={u0_opt_36:.9f}, k={k_opt_36:.9f}, Phi={phi_opt_36:.12f}")
print(f"Итераций: {len(path_36)-1}; снижение затрат: {reduction_36:.8f}%")

# Суточный профиль входящего трафика.
t_plot_36 = np.linspace(0.0, duration_36, 2000)
lam_plot_36 = np.array([traffic_36(t, lam0_36) for t in t_plot_36])
plt.figure(figsize=(8, 4.5))
plt.plot(t_plot_36 / 3600.0, lam_plot_36, label=r"$\lambda(t)$")
plt.xlabel("Время, ч")
plt.ylabel("Интенсивность, запросов/с")
plt.title("Переменный суточный трафик")
plt.grid(True, alpha=0.35)
plt.legend()
plt.tight_layout()
plt.savefig("figures/traffic_3_6.png", dpi=180)
plt.close()

# Траектории очереди и числа реплик для найденных настроек.
t36, q36, c36, lam36 = simulate_delayed_36(
    u0_opt_36, k_opt_36, output_step=60.0, **sim_kwargs_36
)
fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
axes[0].plot(t36 / 3600.0, q36, label=r"$q(t)$")
axes[0].set_ylabel("Очередь, запросов")
axes[0].grid(True, alpha=0.35)
axes[0].legend()
axes[1].plot(t36 / 3600.0, c36, color="tab:orange", label=r"$c(t)$")
axes[1].set_xlabel("Время, ч")
axes[1].set_ylabel("Число реплик")
axes[1].grid(True, alpha=0.35)
axes[1].legend()
fig.suptitle("Состояние системы при оптимизированных настройках")
fig.tight_layout()
fig.savefig("figures/trajectory_3_6.png", dpi=180)
plt.close(fig)

# Линии уровня целевой функции и траектория градиентного спуска.
u_grid_36 = np.linspace(0.6664, 0.6678, 5)
k_grid_36 = np.linspace(12.0, 38.0, 5)
U36, K36 = np.meshgrid(u_grid_36, k_grid_36)
PHI36 = np.empty_like(U36)
for i in range(K36.shape[0]):
    for j in range(K36.shape[1]):
        PHI36[i, j] = average_cost_36(U36[i, j], K36[i, j], **sim_kwargs_36)
    print(f"Контурная сетка: строка {i+1}/{K36.shape[0]}", flush=True)

fig, ax = plt.subplots(figsize=(8, 5.5))
levels_36 = np.linspace(float(PHI36.min()), float(PHI36.max()), 10)
contours = ax.contour(U36, K36, PHI36, levels=levels_36)
ax.clabel(contours, inline=True, fontsize=7, fmt="%.6f")
ax.plot(path_36[:, 0], path_36[:, 1], "o-", markersize=3, linewidth=1.5,
        label="Траектория градиентного спуска")
ax.scatter([u0_start_36], [k_start_36], marker="s", label="Исходная точка", zorder=5)
ax.scatter([u0_opt_36], [k_opt_36], marker="*", s=130,
           label="Найденная точка", zorder=6)
ax.set_xlabel(r"Целевая загрузка $u_0$")
ax.set_ylabel(r"Параметр регулятора $k$, 1/с")
ax.set_title("Линии уровня средних затрат и траектория оптимизации")
ax.grid(True, alpha=0.2)
ax.legend(loc="best")
fig.tight_layout()
fig.savefig("figures/optimization_3_6.png", dpi=180)
plt.close(fig)

print("Графики 3.6 сохранены: traffic_3_6.png, trajectory_3_6.png, optimization_3_6.png")
