"""Write reproducible tables, a README figure and an offline HTML report."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from benchmark import candidates, evaluate, simulate


def write_table(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(rows)


def compare(panel, forecasts, learners):
    report = {}
    for learner in learners:
        name = learner.title
        report[name] = {}
        for key in ["rows", "compounds"]:
            predicted = forecasts[name, key]
            difference = predicted - panel.uptake
            report[name][key] = {
                "mae": float(np.mean(np.abs(difference))),
                "rmse": float(np.sqrt(np.mean(difference ** 2))),
                "predictions": predicted.round(8).tolist(),
            }
    return report


def figure(report, path):
    fig, ax = plt.subplots(figsize=(10, 4.7))
    fig.subplots_adjust(top=.72, bottom=.18, left=.20, right=.92)
    fig.text(.036, .865, "Which test is harder?", fontsize=21, weight="bold", color="#132f3d")
    fig.text(.037, .775, "Mean absolute error   /   12 synthetic compounds   /   Lower is better",
             fontsize=11, color="#45616c")
    labels = sorted(report, key=lambda m: report[m]["compounds"]["mae"])
    for i, m in enumerate(labels):
        a, b = [report[m][k]["mae"] for k in ("rows", "compounds")]
        ax.hlines(i, a, b, lw=3, color="#cbdadd")
        for v, color, dx, align, label in [(a, "#087869", -10, "right", "Random rows"),
                                           (b, "#b64322", 10, "left", "Unseen compounds")]:
            ax.scatter(v, i, color=color, s=84, zorder=3, label=label if i == 0 else None)
            ax.annotate(f"{v:.4f}", (v, i), xytext=(dx, 0), textcoords="offset points",
                        va="center", ha=align, color=color, fontsize=10, weight="bold")
    ax.set_yticks(range(len(labels)), labels, color="#132f3d", fontsize=11)
    ax.set_ylim(len(labels)-.45, -.55)
    ax.set_xlim(0, max(report[m][k]["mae"] for m in labels for k in ("rows", "compounds")) * 1.24)
    ax.tick_params(length=0, pad=8)
    ax.tick_params(axis="x", colors="#57737c")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e7edef")
    ax.spines[:].set_visible(False)
    fig.legend(loc="lower left", bbox_to_anchor=(.033, .005), ncol=2, frameon=False)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    panel, learners = simulate(args.seed), candidates(args.seed)
    with threadpool_limits(limits=1):
        forecasts, decisions = evaluate(panel, args.seed, learners)
    report = compare(panel, forecasts, learners)
    write_table(out / "selection.csv", ["model", "protocol", "fold", "parameter", "chosen"], decisions)
    columns = ["model", "protocol", "mae", "rmse"]
    scores = [(m, k, f"{v['mae']:.8f}", f"{v['rmse']:.8f}")
              for m, both in report.items() for k, v in both.items()]
    write_table(out / "scores.csv", columns, scores)
    for model, method, mae, rmse in scores:
        print(f"{model:16} {method:12} MAE {mae}    RMSE {rmse}")
    keys = list(forecasts)
    headers = ["compound", "log_concentration", "descriptor_a", "descriptor_b", "observed"]
    headers += [f"{m}_{k}".lower().replace(" ", "_") for m, k in keys]
    records = ((f"C{group+1:02d}", *panel.inputs[i], panel.uptake[i],
                *(forecasts[k][i] for k in keys)) for i, group in enumerate(panel.compound))
    write_table(out / "predictions.csv", headers, records)
    figure(report, out / "comparison.png")
    payload = {"seed": args.seed, "models": report, "x": panel.inputs[:, 0].tolist(),
               "id": panel.compound.tolist(), "y": panel.uptake.round(8).tolist()}
    template = Path(__file__).with_name("viewer.html.in").read_text(encoding="utf-8")
    view = template.replace("__BENCHMARK_DATA__", json.dumps(payload, allow_nan=False))
    (out / "adsorption-explorer.html").write_text(view, encoding="utf-8")


if __name__ == "__main__":
    main()
