import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge

plt.rcParams["font.size"] = 12
plt.rcParams["font.family"] = "Latin Modern Roman"
plt.rcParams["mathtext.fontset"] = "cm"

df = pd.read_csv("data.csv", sep=",")

X = []
y = []

for value in df.values:
    X.append(value[0])
    y.append(value[1])

X = np.array(X)
y = np.array(y)

Z = np.linspace(2012, 2045, 100)

br = BayesianRidge()
br.fit(X.reshape(-1, 1), y)

predicted, std = br.predict(Z.reshape(-1, 1), True)
print(std)
print(br.coef_)

ax = plt.subplot(111)

ax.plot(X, y, "o", color="#5e81ac")
ax.plot(Z, predicted, color="#81a1c1")
ax.fill_between(Z, predicted + std, predicted - std, color="#dceef2")

ax.title.set_text("Please Put Title Here")
ax.set_xlabel("Year")
ax.set_ylabel("Peak Hourly Energy Demand (MW)")

ax.set_facecolor("#fcffff")
ax.grid(True, color="#d8dee9", linestyle="--")

ax.spines[["right", "top"]].set_visible(False)

plt.show()
