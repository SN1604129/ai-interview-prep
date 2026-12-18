"""The six chapters share one data source with the blog figures."""

import pandas as pd
import numpy as np
from .export import records, WEB, write


def build(bonds, water, rent, test, pr):
    monthly = bonds.groupby("month").rent.median()
    trend = dict(
        points=records(monthly.rename("median_rent").reset_index()),
        pct_change=100 * (monthly.iloc[-1] / monthly.iloc[0] - 1),
        biggest_jump_month=monthly.diff().idxmax(),
    )
    locations = pd.DataFrame(rent["postcodes"])[["postcode", "suburb", "region"]]
    two = bonds[bonds.bedrooms == 2].groupby("postcode").rent.agg(["size", "median"])
    # Rank groups with enough observations to keep one unusual tenancy
    # from becoming a regional headline.
    ranks = locations.merge(two[two["size"] >= 30].reset_index(), on="postcode").rename(
        columns={"median": "median_rent"}
    )
    extremes = dict(
        cheapest=records(ranks.nsmallest(10, "median_rent")),
        priciest=records(ranks.nlargest(10, "median_rent")),
    )
    homes = (
        bonds[bonds.dwelling.isin(["H", "F", "T"])]
        .groupby(["bedrooms", "dwelling"])
        .rent.agg(["size", "median"])
    )
    homes = (
        homes[homes["size"] >= 30]
        .reset_index()
        .rename(columns={"median": "median_rent"})
    )
    changes = (
        homes.pivot(index="bedrooms", columns="dwelling", values="median_rent")
        .diff()
        .stack()
    )
    bedroom = dict(
        rows=records(homes),
        per_extra_bedroom=changes.mean(),
        method="Unweighted mean of adjacent bedroom median differences within dwelling type. Minimum 30 lodgements per group.",
    )
    bins = pd.cut(
        water.rain_48h,
        [-1, 0, 5, 10, 20, np.inf],
        labels=["0", "0–5", "5–10", "10–20", "20+"],
    )
    summary = water.groupby(bins, observed=True).unsafe.agg(["mean", "size"])
    rain = dict(
        points=records(
            water.sample(min(len(water), 1500), random_state=12)[
                ["rain_48h", "enterococci"]
            ]
        ),
        bins=[
            dict(bin=str(label), pct_unsafe=100 * row["mean"], n=int(row["size"]))
            for label, row in summary.iterrows()
        ],
        safe_limit=100,
    )
    # Each outcome is a lab sample, not a count of people or unsampled days.
    rates = (
        water.groupby(["beach", "type"])
        .unsafe.agg(["mean", "size"])
        .reset_index()
        .sort_values("mean")
    )
    monthly_rates = (
        water.groupby(["beach", water.date.dt.month.rename("month")])
        .unsafe.mean()
        .mul(100)
    )
    rank = dict(
        beaches=[
            dict(name=r.beach, type=r.type, pct_safe=100 * (1 - r.mean), n=r.size)
            for r in rates.itertuples()
        ],
        heatmap=records(monthly_rates.rename("pct_unsafe").reset_index()),
    )
    model = dict(
        points=records(
            test.sample(500, random_state=13)[["rent", "predicted"]].rename(
                columns={"rent": "actual"}
            )
        ),
        mae=rent["metrics"]["mae"],
        pr_curve=pr,
    )
    data = dict(
        rent_trend=trend,
        postcode_extremes=extremes,
        bedroom_cost=bedroom,
        rain_vs_bacteria=rain,
        beach_ranking=rank,
        model_check=model,
        bonds_n=len(bonds),
        samples_n=len(water),
    )
    write(WEB / "story.json", data)
    return data
