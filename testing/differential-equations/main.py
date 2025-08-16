import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.integrate import solve_ivp

plt.rcParams["font.size"] = 12
plt.rcParams["font.family"] = "Latin Modern Roman"
plt.rcParams["mathtext.fontset"] = "cm"

# If this starts hanging, make sure the derivative isn't too large
# Problems like this make the model not very well suited for large numbers like
# in the logistic regression example
def model(t, t0):
    def deriv(t, y):
        return 1

    values = []
    for nt in t:
        values.append(solve_ivp(deriv, [t0, nt], [0]).y[0][-1])

    return np.array(values)

X = np.arange(-1, 1, 0.1)
y = X + 1

de, _ = curve_fit(model, X, y, p0=[0], maxfev=5000)
Z = np.arange(-2, 2, 0.1)

print(de)

predicted = model(Z, *de)

ax = plt.subplot(111)

ax.plot(X, y, "o", color="#5e81ac")
ax.plot(Z, predicted, color="#81a1c1")
# ax.fill_between(Z, predicted + 2 * std, predicted - 2 * std, color="#dceef2")

ax.title.set_text("Differential Equations")
ax.set_xlabel("$X$")
ax.set_ylabel("$y$")

ax.set_facecolor("#fcffff")
ax.grid(True, color="#d8dee9", linestyle="--")

ax.spines[["right", "top"]].set_visible(False)

plt.show()
