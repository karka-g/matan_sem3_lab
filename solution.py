import numpy as np

# Подынтегральная функция для I1
def f1(x, y):
    return x**2 + x*y + y**2

# Метод средних прямоугольников
def midpoint_2d(f, a, b, n):
    hx = a / n
    hy = b / n
    s = 0.0
    for i in range(n):
        xi = (i + 0.5) * hx
        for j in range(n):
            yj = (j + 0.5) * hy
            s += f(xi, yj)
    return s * hx * hy

# Метод трапеций
def trapezoid_2d(f, a, b, n):
    hx = a / n
    hy = b / n
    s = 0.0
    for i in range(n + 1):
        xi = i * hx
        wi = 0.5 if (i == 0 or i == n) else 1.0
        for j in range(n + 1):
            yj = j * hy
            wj = 0.5 if (j == 0 or j == n) else 1.0
            s += wi * wj * f(xi, yj)
    return s * hx * hy

# Функция для треугольника с учетом якобиана J = 2(1-xi)
def g_triangle(xi, eta, a, b):
    x = a * xi
    y = b * (1 - xi) * eta
    J = a * b * (1 - xi)
    return (x + y) * J

# Средние прямоугольники для треугольника (единичный квадрат)
def midpoint_triangle(a, b, n):
    h = 1.0 / n
    s = 0.0
    for i in range(n):
        xi = (i + 0.5) * h
        for j in range(n):
            eta = (j + 0.5) * h
            s += g_triangle(xi, eta, a, b)
    return s * h * h

# Трапеции для треугольника (единичный квадрат)
def trapezoid_triangle(a, b, n):
    h = 1.0 / n
    s = 0.0
    for i in range(n + 1):
        xi = i * h
        wi = 0.5 if (i == 0 or i == n) else 1.0
        for j in range(n + 1):
            eta = j * h
            wj = 0.5 if (j == 0 or j == n) else 1.0
            s += wi * wj * g_triangle(xi, eta, a, b)
    return s * h * h

# ================= Раздел 2.1 =================

def g_rot(u, v, w):
    return u**2 + v**2 + w**2

def midpoint_3d(f, a, b, c, n):
    h1 = a / n
    h2 = b / n
    h3 = c / n
    s = 0.0
    for i in range(n):
        u = (i + 0.5) * h1
        for j in range(n):
            v = (j + 0.5) * h2
            for k in range(n):
                w = (k + 0.5) * h3
                s += f(u, v, w)
    return s * h1 * h2 * h3