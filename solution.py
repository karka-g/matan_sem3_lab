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
