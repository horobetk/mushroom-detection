"""Render thesis result figures (threshold sweep, risk matrices) as Polish PDFs."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "docs" / "thesis_results"
OUT = ROOT / "dyploma" / "rysunki" / "wyniki"
CM = 1 / 2.54

ROWS_PL = {"EDIBLE": "jadalne", "INEDIBLE": "niejadalne", "TOXIC": "toksyczne"}
COLS_PL = ["Jadalny", "neutralny", "ostrzeżenie"]


def setup_fonts(font_dir: Path | None) -> None:
    family = "DejaVu Sans"
    if font_dir and font_dir.is_dir():
        for name in ("lmsans10-regular.otf", "lmsans10-bold.otf"):
            path = font_dir / name
            if path.exists():
                font_manager.fontManager.addfont(str(path))
                family = font_manager.FontProperties(fname=str(path)).get_name()
    plt.rcParams.update({
        "font.family": family,
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "axes.formatter.use_locale": False,
        "pdf.fonttype": 42,
        "mathtext.fontset": "cm",
    })


def pl_num(decimals: int):
    return FuncFormatter(lambda v, _: f"{v:.{decimals}f}".replace(".", ","))


def plot_threshold_sweep() -> Path:
    rows = list(csv.DictReader(open(RESULTS / "threshold_sweep.csv", newline="")))
    conf = [float(r["conf"]) for r in rows]
    series = [
        ("precision", "precyzja $P$", "#1f4e79", "o"),
        ("recall", "czułość $R$", "#c55a11", "s"),
        ("f1", "miara $F_1$", "#2e7d32", "^"),
    ]
    fig, ax = plt.subplots(figsize=(13.6 * CM, 7.6 * CM))
    for key, label, color, marker in series:
        ax.plot(conf, [float(r[key]) for r in rows], color=color, marker=marker,
                markersize=3.5, linewidth=1.4, label=label)
    ax.axvline(0.304, color="#7f7f7f", linestyle="--", linewidth=1.2,
               label="wcześniejszy próg globalny 0,304")
    ax.set_xlabel("wspólny próg pewności dla wszystkich klas")
    ax.set_ylabel("wartość miary")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.1, 1.0)
    ax.xaxis.set_major_formatter(pl_num(1))
    ax.yaxis.set_major_formatter(pl_num(1))
    ax.grid(alpha=0.3, linewidth=0.6)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout(pad=0.3)
    out = OUT / "threshold_sweep_f1.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def read_matrix(name: str):
    with open(RESULTS / name, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        return [(ROWS_PL[r[0]], [int(float(v)) for v in r[1:]]) for r in reader]


def plot_risk_matrices() -> Path:
    panels = [
        ("safety_matrix_asymmetric.csv", "a) para 0,18/0,60, CFPR = 2,06%"),
        ("safety_matrix_global.csv", r"b) jeden próg $\tau$ = 0,30, CFPR = 3,66%"),
    ]
    data = [read_matrix(name) for name, _ in panels]
    vmax = max(v for m in data for _, row in m for v in row)
    fig, axes = plt.subplots(1, 2, figsize=(16.0 * CM, 6.6 * CM), sharey=True)
    for ax, (_, title), matrix in zip(axes, panels, data):
        values = [row for _, row in matrix]
        im = ax.imshow(values, cmap="Blues", vmin=0, vmax=vmax)
        for i, row in enumerate(values):
            for j, v in enumerate(row):
                text = f"{v:,}".replace(",", " ")
                weight = "bold" if (i == 2 and j == 0) else "normal"
                ax.text(j, i, text, ha="center", va="center", fontsize=9.5,
                        color="white" if v > 0.55 * vmax else "black", fontweight=weight)
        ax.set_xticks(range(3), COLS_PL)
        ax.set_yticks(range(3), [label for label, _ in matrix])
        ax.set_title(title)
        ax.set_xlabel("status w aplikacji")
    axes[0].set_ylabel("kategoria w rejestrze")
    fig.tight_layout(pad=0.3, w_pad=1.0)
    out = OUT / "macierze_ryzyka.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-dir", type=Path, default=None,
                        help="directory with Latin Modern Sans OTF files")
    args = parser.parse_args()
    setup_fonts(args.font_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    for path in (plot_threshold_sweep(), plot_risk_matrices()):
        print(path)


if __name__ == "__main__":
    main()
