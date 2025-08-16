import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

plt.rcParams["font.size"] = 12
plt.rcParams["font.family"] = "Latin Modern Roman"
plt.rcParams["mathtext.fontset"] = "cm"


def logistic_model(t, L, k, t0):
    return L / (1 + np.exp(-k * (t - t0)))

start_year = 1960
end_year = 2005

def scale(x):
    mu = (start_year + end_year) / 2
    std = end_year - mu

    return (x - mu) / std

X = np.array(list(range(start_year, end_year + 1)))

with open("japan-population.csv") as f:
    values = [int(i) for i in f.read().strip()[1:].split(",")]
    y = np.array(values)[:end_year-start_year + 1]

np.random.seed(0)
lr, _ = curve_fit(logistic_model, scale(X), y, p0=[1e8, 0.1, 0.1], maxfev=5000)

Z = np.arange(start_year, end_year + 31, 1)
Z_scale = scale(Z)

print(lr)

predicted = logistic_model(scale(Z), *lr)

ax = plt.subplot(111)

ax.plot(X, y, "o", color="#5e81ac")
ax.plot(Z, predicted, color="#81a1c1")
# ax.fill_between(Z, predicted + 2 * std, predicted - 2 * std, color="#dceef2")

ax.title.set_text("Logistic Regression")
ax.set_xlabel("Year")
ax.set_ylabel("Japanese Population")

ax.set_facecolor("#fcffff")
ax.grid(True, color="#d8dee9", linestyle="--")

ax.spines[["right", "top"]].set_visible(False)

plt.show()
