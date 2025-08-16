import matplotlib.pyplot as plt
from matplotlib.colors import Colormap, Normalize
import numpy as np

class CustomColormap(Colormap):
    def __init__(self, name, N):
        self.name = name
        self.N = N

    def __call__(self, x, alpha=None, bytes=False):
        # Assume each shape of x is (m, n)
        # Assume each x[i, j] in [-1, 1]
        if bytes:
            result = np.zeros((x.shape[0], x.shape[1], 4), dtype=np.uint8)
        else:
            result = np.zeros((x.shape[0], x.shape[1], 4))

        bg = np.array([0xfc / 0xff, 1.0, 1.0, 1.0])
        fg = np.array([0x5e / 0xff, 0x81 / 0xff, 0xac / 0xff, 1.0])

        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                for k in range(4):
                    scale = np.abs(x[i, j])
                    value = bg[k] * (1 - scale) + fg[k] * scale

                    if bytes:
                        result[i, j, k] = min(np.floor(256 * value), 255)
                    else:
                        result[i, j, k] = value

        return result

class CustomNormalize(Normalize):
    def __init__(self, vmin=None, vmax=None, clip=False):
        super().__init__(vmin, vmax, clip)

    def __call__(self, value, clip=None):
        return np.abs(value)

plt.rcParams["font.size"] = 12
plt.rcParams["font.family"] = "Latin Modern Roman"
plt.rcParams["mathtext.fontset"] = "cm"

# Finding the correlation is trivial so I'm
# just going to assume we already have them lmao
variables = ["GDP per capita", "Unemployment", "Homelessness", "Housing Rates", "Social Welfare Index"]
n = len(variables)

correlations = 2 * np.random.rand(n, n) - 1

for i in range(n):
    correlations[i, i] = 1.0

    for j in range(n):
        correlations[i, j] = correlations[j, i]

cmap = CustomColormap("CustomColormap", 256)
norm = CustomNormalize(-1, 1, False)

fig, ax = plt.subplots()
im = ax.imshow(correlations, cmap=cmap, norm=norm)

ax.set_xticks(range(n), labels=variables, rotation=90, ha="right", rotation_mode="anchor")
ax.set_yticks(range(n), labels=variables)

for i in range(n):
    for j in range(n):
        text = ax.text(j, i, round(correlations[i, j], 2), ha="center", va="center", color="black")

ax.title.set_text("Correlation Heatmap")
fig.tight_layout()
# ax.set_facecolor("#fcffff")

plt.show()
