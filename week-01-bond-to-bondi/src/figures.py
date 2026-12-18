"""The plotted data come from the same exports as the interactive story."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from .export import FIG

NAVY, TEAL, SAND = "#14213d", "#0f8b8d", "#e9c46a"
PAPER = "#f8f9f6"
plt.rcParams.update(
    {
        "font.size": 13,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
    }
)


def canvas(title, context, columns=1):
    fig, ax = plt.subplots(1, columns, figsize=(12, 9), dpi=100, facecolor=PAPER)
    fig.subplots_adjust(left=0.12, right=0.94, bottom=0.16, top=0.79, wspace=0.67)
    fig.text(
        0.06,
        0.93,
        "BOND TO BONDI    /    SYDNEY IN DATA",
        color=TEAL,
        size=13,
        weight="bold",
    )
    fig.text(0.06, 0.865, title, weight="bold", size=23)
    fig.text(0.06, 0.816, context, size=13)
    for a in np.atleast_1d(ax):
        a.set_facecolor(PAPER)
        a.set_axisbelow(True)
        a.grid(axis="y", color="#dde3df")
        a.tick_params(length=0, pad=7)
    return fig, ax


def save(fig, name):
    fig.text(
        0.06,
        0.045,
        "NSW Fair Trading   /   NSW Beachwatch   /   Queensland Government SILO (Bureau of Meteorology)",
        size=11,
        color="#536478",
    )
    fig.text(0.94, 0.045, "sntheaimaster.com", ha="right", size=11, color=TEAL)
    fig.savefig(FIG / f"{name}.png", dpi=100)
    plt.close(fig)


def render(story, rent, swim, history, test, coeffs):
    FIG.mkdir(exist_ok=True, parents=True)
    trend = story["rent_trend"]
    values = pd.DataFrame(trend["points"])
    fig, ax = canvas(
        f"Median weekly rent rose {trend['pct_change']:.1f}% in 24 monthly reports",
        "New rental bonds in selected Sydney postcodes, December 2024 to November 2026",
    )
    ax.plot(values.median_rent, color=NAVY, lw=3, marker="o", ms=6)
    jump = values.month[values.month == trend["biggest_jump_month"]].index[0]
    ax.scatter(jump, values.median_rent[jump], s=180, color=SAND, zorder=3)
    ax.annotate(
        "Largest rise  +$%.0f" % values.median_rent.diff()[jump],
        (jump, values.median_rent[jump]),
        xytext=(10, 18),
        textcoords="offset points",
    )
    ax.set_xticks([0, 5, 11, 17, 23], values.month.iloc[[0, 5, 11, 17, 23]])
    ax.set_ylabel("Median rent (AUD/week)")
    save(fig, "story_01")
    ends = story["postcode_extremes"]
    gap = ends["priciest"][0]["median_rent"] - ends["cheapest"][0]["median_rent"]
    fig, axes = canvas(
        f"Two-bedroom rents span a weekly gap of ${gap:,.0f}",
        "Median weekly rent by postcode with at least 30 two-bedroom lodgements",
        2,
    )
    fig.subplots_adjust(left=0.18, top=0.735, wspace=0.78)
    for a, k, c in zip(axes, ["cheapest", "priciest"], [TEAL, NAVY]):
        batch = ends[k]
        a.barh(range(len(batch)), [p["median_rent"] for p in batch], color=c)
        a.set_yticks(range(len(batch)), [str(p["postcode"]) for p in batch])
        a.set_xlim(0, 1650)
        a.invert_yaxis()
        a.set_xlabel("AUD/week")
        a.set_title(k.title() + " 10", weight="bold")
        a.bar_label(a.containers[0], padding=4, fmt="$%.0f", fontsize=11)
    save(fig, "story_02")
    bedrooms = story["bedroom_cost"]
    fig, ax = canvas(
        f"An extra bedroom averages ${bedrooms['per_extra_bedroom']:.0f} more a week",
        "Average gap between consecutive bedroom medians within the same dwelling type",
    )
    for (key, d), color, label in zip(
        pd.DataFrame(bedrooms["rows"]).groupby("dwelling"),
        [NAVY, TEAL, SAND],
        ["Flat", "House", "Townhouse"],
    ):
        ax.plot(
            d.bedrooms, d.median_rent, color=color, label=label, lw=2, marker="o", ms=10
        )
    ax.set(xlabel="Bedrooms", ylabel="Median rent (AUD/week)")
    ax.legend(frameon=False)
    save(fig, "story_03")
    rain = story["rain_vs_bacteria"]
    fig, ax = canvas(
        f"Above 20 mm, {rain['bins'][-1]['pct_unsafe']:.1f}% of samples exceed 100",
        "Rain over two prior calendar days and enterococci in 1,500 sampled tests",
    )
    cloud = pd.DataFrame(rain["points"])
    ax.scatter(cloud.rain_48h, cloud.enterococci, c=TEAL, alpha=0.35, s=18)
    ax.set_yscale("symlog", linthresh=1)
    ax.axhline(100, c=NAVY, ls="--", label="Study cutoff of 100")
    ax.set(xlabel="Rainfall (mm)", ylabel="Enterococci (cfu/100 mL, symlog scale)")
    ax.legend(frameon=False)
    save(fig, "story_04")
    beaches = story["beach_ranking"]["beaches"]
    fig, ax = canvas(
        f"{100-beaches[-1]['pct_safe']:.1f}% exceeded the cutoff at {beaches[-1]['name']}",
        "Ten highest observed exceedance shares across matched samples, December 2021 to November 2026",
    )
    fig.subplots_adjust(left=0.32)
    for i, b in enumerate(beaches[-10:]):
        ax.barh(i, 100 - b["pct_safe"], color=TEAL if b["type"] == "harbour" else NAVY)
    ax.set_yticks(range(10), [b["name"] for b in beaches[-10:]], fontsize=12)
    ax.set_xlabel("Share above 100 cfu/100 mL (%)")
    save(fig, "story_05")
    dots = pd.DataFrame(story["model_check"]["points"])
    for name, rows in [
        ("story_06", dots),
        ("predictions", test.rename(columns={"rent": "actual"})),
    ]:
        fig, ax = canvas(
            f"FairRent misses by ${rent['metrics']['mae']:.0f} a week on average",
            f"{len(rows):,} held-out lodgements, September to November 2026. The diagonal is a perfect prediction.",
        )
        ax.scatter(
            rows.actual,
            rows.predicted,
            s=12,
            color=TEAL,
            alpha=0.35 if len(rows) < 1000 else 0.08,
        )
        lim = max(rows.predicted.max(), rows.actual.max())
        ax.plot([0, lim], [0, lim], c=NAVY, ls="--")
        ax.set(xlabel="Actual (AUD/week)", ylabel="Predicted (AUD/week)")
        save(fig, name)
    fig, ax = canvas(
        "FairRent residuals",
        "Actual minus predicted weekly rent across the test quarter",
    )
    ax.hist(test.rent - test.predicted, bins=120, color=NAVY)
    ax.axvline(0, c=SAND)
    ax.set(xlabel="Residual (AUD/week)", ylabel="Lodgements")
    save(fig, "residuals")
    top = pd.Series(coeffs).abs().nlargest(15).index
    fig, ax = canvas(
        "The 15 largest Lasso weights",
        "Raw feature units. Signs show the direction of the fitted association.",
    )
    fig.subplots_adjust(left=0.26)
    ax.barh(
        top,
        [coeffs[k] for k in top],
        color=[NAVY if coeffs[k] > 0 else TEAL for k in top],
    )
    ax.set_xlabel("Change in log weekly rent")
    save(fig, "lasso")
    fig, ax = canvas(
        "Gradient descent on rental bonds",
        "Replay on the first 18 months with the following three months for validation",
    )
    h = pd.DataFrame(rent["training_history"])
    for col, c in [("train_loss", NAVY), ("val_loss", TEAL)]:
        ax.plot(h.epoch, h[col], c=c, label=col, lw=3)
    ax.set(xlabel="Epoch", ylabel="Half mean squared log error", yscale="log")
    ax.legend(frameon=False)
    save(fig, "learning")
    fig, ax = canvas(
        "Precision and recall on the spring test set",
        "The marked operating point was selected on winter validation samples.",
    )
    metric = swim["metrics"]
    pr = pd.DataFrame(story["model_check"]["pr_curve"])
    ax.plot(pr.recall, pr.precision, color=TEAL, lw=2)
    ax.scatter(metric["recall"], metric["precision"], s=180, color=SAND)
    ax.set(xlabel="Recall", ylabel="Precision")
    save(fig, "precision_recall")
    fig, ax = canvas(
        "SwimCast confusion matrix",
        "Columns show model predictions. Rows show measured results.",
    )
    table = np.array([[metric["tn"], metric["fp"]], [metric["fn"], metric["tp"]]])
    ax.imshow(table, cmap="Blues")
    for i, j in np.ndindex(2, 2):
        ax.text(
            j,
            i,
            str(table[i, j]),
            ha="center",
            va="center",
            size=24,
            color="white" if table[i, j] > 300 else NAVY,
        )
    ax.set_xticks([0, 1], ["No flag", "Flag"])
    ax.set_yticks([0, 1], ["At or below 100", "Above 100"])
    ax.grid(False)
    save(fig, "confusion")
    fig, ax = canvas(
        "How the fitted score changes with rainfall",
        "Summer scenario. Curves average each group of site models.",
    )
    for typ, c in [("ocean", NAVY), ("harbour", TEAL)]:
        line = pd.DataFrame(swim["curve"][typ])
        ax.plot(line.rain, line.p, color=c, label=typ, lw=3)
    ax.set(
        xlabel="Prior two days of rain (mm)", ylabel="Modelled exceedance probability"
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    save(fig, "rain_curve")
    fig, ax = canvas(
        "Share of samples above 100 by site",
        "Ranked across all sites. Ocean sites in navy and harbour sites in teal.",
    )
    fig.subplots_adjust(left=0.215, top=0.795, bottom=0.105)
    ax.barh(
        range(len(beaches)),
        [100 - b["pct_safe"] for b in beaches],
        color=[TEAL if b["type"] == "harbour" else NAVY for b in beaches],
    )
    ax.set_yticks(range(len(beaches)), [b["name"] for b in beaches], fontsize=6)
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    save(fig, "beach_rates")
    for entry in history:
        fig, ax = canvas(
            f"Polynomial fits in {entry['suburb']} ({entry['postcode']})",
            "The last four monthly medians are held out. Large extrapolation errors are shown on a log scale.",
        )
        d = pd.DataFrame(entry["degrees"])
        for key, c in [("train_error", NAVY), ("val_error", TEAL)]:
            ax.plot(d.degree, d[key], label=key, c=c, lw=3, marker="o")
        ax.set(
            xlabel="Polynomial degree",
            ylabel="Mean absolute error (AUD/week)",
            yscale="log",
        )
        ax.legend(frameon=False)
        save(fig, f"bias_variance_{entry['postcode']}")
