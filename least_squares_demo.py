import numpy as np
import matplotlib.pyplot as plt

x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 3, 5, 4, 6])

A = np.vstack([x, np.ones(len(x))]).T

m, c = np.linalg.lstsq(A, y, rcond=None)[0]

print(f"Best fit line: y = {m:.2f}x + {c:.2f}")

plt.scatter(x, y, label="Data")
plt.plot(x, m * x + c, label="Best Fit Line")
plt.legend()
plt.grid(True)
plt.show()
