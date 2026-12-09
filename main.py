import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)   # <-- гарантирует наличие папки

print("Python:", sys.version.split()[0])
print("NumPy:", np.__version__)
print("Matplotlib:", matplotlib.__version__)

x = np.linspace(0, 1, 200)
y = x**2
plt.figure()
plt.plot(x, y)
plt.title("Проверка окружения")
plt.savefig("figures/smoke_test.png", dpi=120)
plt.close()
print("OK: figures/smoke_test.png создан")