import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.plot([1, 2, 3], [4, 5, 6])
ax.set(xlabel="x", ylabel="y", title="Headless rendering")
try:
    with open("output.png", "xb") as stream:
        fig.savefig(stream, format="png", dpi=150, bbox_inches="tight")
finally:
    plt.close(fig)
