"""Recompute selected paper aggregates and optionally draw the RSIJudge chart.

Run python3 evidence.py for the arithmetic, or add --figure PATH with
Matplotlib, Pillow and a local Chinese font installed.
"""
import argparse
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from statistics import mean


def dec(value):
    return Decimal(str(value))


# RSIJudge v1 Table 7: both, original only, instruction-faithful only, neither.
JOINT = {
    "只看成败": (87, 2, 64, 167),
    "开发时看原裁判": (138, 27, 6, 149),
}


def judge_results():
    result = {}
    for label, (both, original_only, faithful_only, neither) in JOINT.items():
        total = both + original_only + faithful_only + neither
        assert total == 320
        result[label] = (both + original_only, both + faithful_only)
    assert list(result.values()) == [(89, 151), (165, 144)]
    return result


def check():
    outcomes = judge_results()
    original, faithful = [a - b for a, b in zip(outcomes["开发时看原裁判"], outcomes["只看成败"])]
    shrink = dec(original - faithful) / 320 * 100
    assert shrink == dec("25.9375")
    print(f"RSIJudge paired evaluations: {outcomes}, gap change {shrink:.2f} points")

    setup, contract, marginal = map(dec, ("20.92", "5.13", "0.80"))
    averages = [round((setup + contract) / size + marginal, 2) for size in (100, 1000)]
    assert averages == list(map(dec, ("1.06", "0.83")))
    print(f"DataFarm USD/episode, 100 and 1,000 episodes: {averages[0]}, {averages[1]}")

    successes = [95.29, 94.88, 92.50, 96.67, 100, 91.67, 98.89]
    assert round(mean(successes + [100 * 10 / 17]), 2) == 91.09
    assert round(mean(successes + [0]), 2) == 83.74
    print("REAL development means including assisted or unassisted insertion: 91.09%, 83.74%")

    sr, lscr, eff = map(dec, ("60.6", "82.3", "0.859"))
    score = dec("0.45") * (sr + lscr) + 10 * eff
    assert score == dec("72.895")
    assert sum((20, 13, 9, 16, 28)) == 86
    assert sum((19, 6, 3, 7, 23)) == 58
    assert sum((19, 12, 6, 10)) == 47
    assert sum((10, 10, 5, 9, 7)) == 41
    print(f"Bench2Dex score: {score}; Dex v2 physical results: 86/110, 58/110, 47/80; piano reuse: 41/45")


def draw(path, font):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    outcomes = judge_results()
    with plt.rc_context({"font.family": font, "font.size": 15}):
        fig, axis = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
        for results, locations, color, hatch, caption in zip(
            outcomes.values(), ([0, 1], [.34, 1.34]),
            ("#206484", "#ad501b"), ("", "//"), outcomes,
        ):
            bars = axis.barh(locations, results, height=.28, color=color,
                             edgecolor=color if not hatch else "#5d270c", hatch=hatch, label=caption)
            axis.bar_label(bars, labels=[f"{n}/320" for n in results], padding=5)
        axis.set(yticks=[.17, 1.17], yticklabels=["原裁判", "指令裁判"], ylim=(1.55, -.25),
                 xlabel="成功次数", xlim=(0, 212), xticks=[0, 50, 100, 150, 200])
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#dbe2e6")
        handles, labels = axis.get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
        with BytesIO() as data:
            fig.savefig(data, format="png", dpi=225, facecolor="white")
            plt.close(fig)
            data.seek(0)
            with Image.open(data) as image:
                image.convert("RGB").save(path, lossless=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--font", default="Noto Sans CJK JP")
    args = parser.parse_args()
    check()
    if args.figure:
        draw(args.figure, args.font)
