import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import linear_model

# Plot styling and configuration
plt.rcParams["font.size"] = 18
plt.rcParams["font.family"] = "Latin Modern Roman"
plt.rcParams["mathtext.fontset"] = "cm"

start_year = 2012
end_year = 2023

# Read in data from csv file
df = pd.read_csv("data.csv", sep=",")

X = []
y = []

for value in df.values:
    X.append(value[0])
    y.append(value[1])

X = np.array(X)
y = np.array(y)

Z = np.linspace(start_year, end_year + 20, 100)

# The link and inverse link function to transform
# the dependent variable data
def logit(y, M):
    return np.log(y / (M - y))

def inv_logit(x, M):
    return M / (1 + np.exp(-x))

br = linear_model.BayesianRidge()

# The score of the model for a fixed M
def scoreM(M):
    y_scaled = logit(y, M)
    br.fit(X.reshape(-1, 1), y_scaled)

    return br.score(X.reshape(-1, 1), y_scaled)

# Determines whether scoreM is increasing at a given M
# Used in binary searching to the maximal score value
def scoreM_inc(M):
    dm = 10

    return scoreM(M + dm) - scoreM(M) > 0

ax = plt.subplot(121)
sc_ax = plt.subplot(122)

# Defining the binary searching bounds
left = max(y) + 1
right = 1.2 * max(y)

# We assure that we are in between the correct bounds for binary searching
assert(scoreM_inc(left) and not scoreM_inc(right))

Ms = np.linspace(left, right, 100)
scores = []

bestM = left
best_score = 0

# Plotting scores for different values of M
for M in Ms:
    score = scoreM(M)
    scores.append(score)

    if score > best_score:
        best_score = score
        bestM = M

# Binary search optimal values of M for better convergence.
for _ in range(20):
    M = (left + right) / 2

    if scoreM_inc(M):
        left = M
    else:
        right = M

print("M:", M)

# Fitting the model
y_scaled = logit(y, M)
br.fit(X.reshape(-1, 1), y_scaled)

print("R^2:", br.score(X.reshape(-1, 1), y_scaled))

print("b0:", br.intercept_)
print("b1:", br.coef_[0])

print("[2025, 2035, 2045]:", inv_logit(br.predict(np.array([2025, 2035, 2045]).reshape(-1, 1)), M))

# Forecast future peak energy demand
predicted, std = br.predict(Z.reshape(-1, 1), True)

# Plotting and configuration
ax.plot(X, y, "o", color="#5e81ac")
ax.plot(Z, inv_logit(predicted, M), color="#81a1c1")

sc_ax.plot(Ms, np.array(scores), color="#5e81ac")
sc_ax.axvline(x=M)

sc_ax.title.set_text("Regression Scores")
sc_ax.set_xlabel("$M$ (Carrying Capacity)")
sc_ax.set_ylabel("$R^2$ Score")

ax.title.set_text("Bayesian Logistic Regression")
ax.set_xlabel("Year")
ax.set_ylabel("Peak Hourly Energy Demand (megawatts)")

for a in [ax, sc_ax]:
    a.set_facecolor("#fcffff")
    a.grid(True, color="#d8dee9", linestyle="--")

    a.spines[["right", "top"]].set_visible(False)

plt.show()
