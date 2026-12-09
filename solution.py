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