import numpy as np

# --- Раздел 1 ---
def f1(x, y): return x**2 + x*y + y**2
def g_triangle(xi, eta, a, b):
    x = a * xi; y = b * (1 - xi) * eta
    J = a * b * (1 - xi)
    return (x + y) * J

def midpoint_2d(f, a, b, n):
    hx, hy = a / n, b / n
    s = 0.0
    for i in range(n):
        for j in range(n):
            s += f((i + 0.5) * hx, (j + 0.5) * hy)
    return s * hx * hy

def trapezoid_2d(f, a, b, n):
    hx, hy = a / n, b / n
    s = 0.0
    for i in range(n + 1):
        wi = 0.5 if (i == 0 or i == n) else 1.0
        for j in range(n + 1):
            wj = 0.5 if (j == 0 or j == n) else 1.0
            s += wi * wj * f(i * hx, j * hy)
    return s * hx * hy

def midpoint_triangle(a, b, n):
    h = 1.0 / n
    s = 0.0
    for i in range(n):
        for j in range(n):
            s += g_triangle((i + 0.5) * h, (j + 0.5) * h, a, b)
    return s * h * h

def trapezoid_triangle(a, b, n):
    h = 1.0 / n
    s = 0.0
    for i in range(n + 1):
        wi = 0.5 if (i == 0 or i == n) else 1.0
        for j in range(n + 1):
            wj = 0.5 if (j == 0 or j == n) else 1.0
            s += wi * wj * g_triangle(i * h, j * h, a, b)
    return s * h * h

# --- Раздел 2.1 ---
def g_rot(u, v, w): return u**2 + v**2 + w**2

def midpoint_3d(f, a, b, c, n):
    h1, h2, h3 = a / n, b / n, c / n
    s = 0.0
    for i in range(n):
        for j in range(n):
            for k in range(n):
                s += f((i + 0.5) * h1, (j + 0.5) * h2, (k + 0.5) * h3)
    return s * h1 * h2 * h3

# --- Раздел 2.2 ---

def g_cyl(r, theta, z):
    return (1 + r**2 + z) * r


def midpoint_cyl(R, H, n):
    hr = R / n
    htheta = np.pi / n
    hz = H / n

    s = 0.0

    for i in range(n):
        r = (i + 0.5) * hr

        for j in range(n):
            theta = (j + 0.5) * htheta

            for k in range(n):
                z = (k + 0.5) * hz

                s += g_cyl(r, theta, z)

    return s * hr * htheta * hz


def midpoint_cyl_volume(R, H, n):
    hr = R / n
    htheta = np.pi / n
    hz = H / n

    s = 0.0

    for i in range(n):
        r = (i + 0.5) * hr

        for j in range(n):
            for k in range(n):
                s += r

    return s * hr * htheta * hz


# --- Раздел 2.3 ---

def g_sph(r, theta, phi):
    return r**4 * np.cos(phi)**2 * np.sin(phi)


def midpoint_sph(R, n):
    hr = R / n
    htheta = 2 * np.pi / n
    hphi = (np.pi / 2) / n

    s = 0.0

    for i in range(n):
        r = (i + 0.5) * hr

        for j in range(n):
            theta = (j + 0.5) * htheta

            for k in range(n):
                phi = (k + 0.5) * hphi
                s += g_sph(r, theta, phi)

    return s * hr * htheta * hphi


def midpoint_sph_volume(R, n):
    hr = R / n
    htheta = 2 * np.pi / n
    hphi = (np.pi / 2) / n

    s = 0.0

    for i in range(n):
        r = (i + 0.5) * hr

        for j in range(n):
            for k in range(n):
                phi = (k + 0.5) * hphi
                s += r**2 * np.sin(phi)

    return s * hr * htheta * hphi

# Раздел 3.5

def partial(f, x, i, h, central=True):
    e = np.zeros(len(x))
    e[i] = h
    if central:
        return (f(x + e) - f(x - e)) / (2 * h)
    return (f(x + e) - f(x)) / h


def gradient(f, x, h=1e-5, central=True):
    return np.array([partial(f, x, i, h, central) for i in range(len(x))])


def simulate_euler(lam, mu, u0, k, q0, c0, dt, duration):
    t = np.arange(round(duration / dt) + 1) * dt
    q, c = np.zeros(len(t)), np.zeros(len(t))
    q[0], c[0] = q0, c0
    for i in range(len(t) - 1):
        u = q[i] / (1 + q[i])
        q[i+1] = q[i] + dt * (lam - mu*c[i]*u)
        c[i+1] = c[i] + dt * k*c[i]*(u/u0 - 1)
    return t, q, c


def gradient_descent(f, start, eta, decreasing=False):
    x = np.array(start, dtype=float)
    path = [x.copy()]
    for n in range(5000):
        g = gradient(f, x)
        if np.linalg.norm(g) < 1e-7:
            break
        step = eta / (1 + 0.01*n) if decreasing else eta
        x = x - step*g
        path.append(x.copy())
    return np.array(path)
# --- Раздел 3.6: реалистичная нагрузка и задержка регулятора ---
try:
    from numba import njit
except ImportError as exc:  # Numba ускоряет суточную симуляцию, но не меняет модель.
    raise ImportError(
        "Для запуска раздела 3.6 установите зависимости командой: "
        "python -m pip install -r requirements.txt"
    ) from exc


@njit
def _traffic_36(t, lam0):
    """Суточная синусоида и всплеск трафика на интервале [43200, 43800]."""
    pulse = 1.0 if 43200.0 <= t <= 43800.0 else 0.0
    return lam0 * (1.0 + 0.2 * np.sin(2.0 * np.pi * t / 86400.0) + 0.5 * pulse)


@njit
def _simulate_delayed_cost(u0, k, lam0, mu, a_cost, b_cost,
                           dt, duration, tau, q_history0, c_history0):
    """Возвращает средние затраты; история q на [-tau, 0] постоянна."""
    m_float = tau / dt
    m = int(round(m_float))
    if u0 <= 0.0 or u0 >= 1.0 or k <= 0.0 or m < 1:
        return 1.0e30
    if abs(m_float - m) > 1.0e-8:
        return 1.0e30

    steps = int(round(duration / dt))
    if abs(steps * dt - duration) > 1.0e-7:
        return 1.0e30

    ring_size = m + 1
    q_history = np.empty(ring_size, dtype=np.float64)
    for j in range(ring_size):
        q_history[j] = q_history0

    q = q_history0
    c = c_history0
    total_cost = 0.0
    previous_L = a_cost * c + b_cost * q

    for n in range(steps):
        t = n * dt
        delayed_index = (n - m) % ring_size
        q_delayed = q_history[delayed_index]
        if q_delayed <= -0.999999:
            return 1.0e30
        u_delayed = q_delayed / (1.0 + q_delayed)
        u_current = q / (1.0 + q) if q > -0.999999 else -1.0

        lam_t = _traffic_36(t, lam0)
        q_new = max(0.0, q + dt * (lam_t - mu * c * u_current))
        c_new = c + dt * k * c * (u_delayed / u0 - 1.0)

        if (not np.isfinite(q_new) or not np.isfinite(c_new)
                or q_new < 0.0 or c_new <= 0.0
                or q_new > 1.0e6 or c_new > 1.0e6):
            return 1.0e30

        q_history[(n + 1) % ring_size] = q_new
        L_new = a_cost * c_new + b_cost * q_new
        total_cost += 0.5 * (previous_L + L_new) * dt
        previous_L = L_new
        q, c = q_new, c_new

    return total_cost / duration


def traffic_36(t, lam0=400.0):
    """Функция трафика для отчёта и графиков."""
    pulse = 1.0 if 43200.0 <= t <= 43800.0 else 0.0
    return lam0 * (1.0 + 0.2 * np.sin(2.0 * np.pi * t / 86400.0) + 0.5 * pulse)


def average_cost_36(u0, k, lam0=400.0, mu=50.0, a_cost=1.0,
                    b_cost=2.0, dt=0.01, duration=86400.0,
                    tau=0.01, q_history0=2.0, c_history0=12.0):
    """Средние суточные затраты с задержкой реакции регулятора."""
    return float(_simulate_delayed_cost(
        float(u0), float(k), float(lam0), float(mu), float(a_cost),
        float(b_cost), float(dt), float(duration), float(tau),
        float(q_history0), float(c_history0)
    ))


def gradient_36(u0, k, eps_u=1e-4, eps_k=1e-2, **sim_kwargs):
    """Центральный численный градиент по настройкам (u0, k)."""
    d_u = (average_cost_36(u0 + eps_u, k, **sim_kwargs)
           - average_cost_36(u0 - eps_u, k, **sim_kwargs)) / (2.0 * eps_u)
    d_k = (average_cost_36(u0, k + eps_k, **sim_kwargs)
           - average_cost_36(u0, k - eps_k, **sim_kwargs)) / (2.0 * eps_k)
    return np.array([d_u, d_k], dtype=float)


def gradient_descent_36(start=(2.0/3.0, 50.0/3.0),
                        eps_u=1e-4, eps_k=1e-2,
                        eta_u=0.005, eta_k=5e6, max_iter=25, tol=1e-10,
                        **sim_kwargs):
    """Градиентный спуск с отдельными масштабами шага для u0 и k."""
    x = np.array(start, dtype=float)
    path = [x.copy()]
    values = [average_cost_36(x[0], x[1], **sim_kwargs)]
    learning = np.array([eta_u, eta_k], dtype=float)
    for _ in range(max_iter):
        g = gradient_36(x[0], x[1], eps_u, eps_k, **sim_kwargs)
        if not np.all(np.isfinite(g)) or np.linalg.norm(g * learning) < tol:
            break
        candidate = x - learning * g
        if not (0.05 < candidate[0] < 0.98 and candidate[1] > 0.05):
            break
        candidate_value = average_cost_36(candidate[0], candidate[1], **sim_kwargs)
        if not np.isfinite(candidate_value) or candidate_value >= values[-1]:
            break
        improvement = values[-1] - candidate_value
        x = candidate
        path.append(x.copy())
        values.append(candidate_value)
        if improvement < tol:
            break
    return np.array(path), np.array(values)


@njit
def _simulate_delayed_trajectory(u0, k, lam0, mu, a_cost, b_cost,
                                dt, duration, tau, q_history0, c_history0,
                                stride):
    m = int(round(tau / dt))
    steps = int(round(duration / dt))
    count = steps // stride + 2
    ts = np.empty(count, dtype=np.float64)
    qs = np.empty(count, dtype=np.float64)
    cs = np.empty(count, dtype=np.float64)
    lams = np.empty(count, dtype=np.float64)
    ring = np.full(m + 1, q_history0, dtype=np.float64)
    q, c = q_history0, c_history0
    out = 0
    ts[out], qs[out], cs[out], lams[out] = 0.0, q, c, _traffic_36(0.0, lam0)
    out += 1
    for n in range(steps):
        t = n * dt
        q_delayed = ring[(n - m) % (m + 1)]
        u_delayed = q_delayed / (1.0 + q_delayed)
        u_current = q / (1.0 + q)
        lam_t = _traffic_36(t, lam0)
        q_new = max(0.0, q + dt * (lam_t - mu * c * u_current))
        c_new = c + dt * k * c * (u_delayed / u0 - 1.0)
        if q_new < 0.0 or c_new <= 0.0 or not np.isfinite(q_new + c_new):
            raise ValueError("Недопустимая численная траектория")
        ring[(n + 1) % (m + 1)] = q_new
        q, c = q_new, c_new
        if (n + 1) % stride == 0 or n == steps - 1:
            ts[out] = (n + 1) * dt
            qs[out] = q
            cs[out] = c
            lams[out] = _traffic_36((n + 1) * dt, lam0)
            out += 1
    return ts[:out], qs[:out], cs[:out], lams[:out]


def simulate_delayed_36(u0, k, lam0=400.0, mu=50.0, a_cost=1.0,
                         b_cost=2.0, dt=0.01, duration=86400.0,
                         tau=0.01, q_history0=2.0, c_history0=12.0,
                         output_step=60.0):
    """Симуляция с сохранением разреженной траектории для графиков."""
    m_float = tau / dt
    m = int(round(m_float))
    if m < 1 or abs(m_float - m) > 1e-8:
        raise ValueError("Для этой реализации tau должно быть целым числом шагов dt.")
    steps = int(round(duration / dt))
    stride = max(1, int(round(output_step / dt)))
    return _simulate_delayed_trajectory(
        float(u0), float(k), float(lam0), float(mu), float(a_cost),
        float(b_cost), float(dt), float(duration), float(tau),
        float(q_history0), float(c_history0), stride
    )
