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