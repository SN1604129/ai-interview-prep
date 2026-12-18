"""Run from this directory. Existing raw files are reused on later runs."""

from pathlib import Path
from src import download, clean_bonds, clean_beaches, features, figures, story
from src.train_fairrent import train_rent
from src.train_swimcast import train_swim
from src.bias_variance import fit_curves
from src.export import write


def main():
    download.download()
    df = clean_bonds.clean()
    samples, rain = clean_beaches.clean()
    water = features.add_rain(samples, rain)
    print("Dropped for missing rain", len(samples) - len(water))
    rent, test, coeffs, rc = train_rent(df)
    swim, pr, sc = train_swim(water)
    histories = fit_curves(df, rent["postcodes"])
    chapters = story.build(df, water, rent, test, pr)
    figures.render(chapters, rent, swim, histories, test, coeffs)
    write(
        Path("reports/metrics.json"),
        dict(
            fairrent=rent["results"],
            swimcast=swim["results"],
            validation=swim["validation"],
            band=rent["fair_band"],
            bonds=len(df),
            water_samples=len(water),
            bias_variance={
                x["postcode"]: [
                    {k: v for k, v in d.items() if k != "curve"} for d in x["degrees"]
                ]
                for x in histories
            },
        ),
    )
    # Only for parity tests, never copied to the portfolio or committed.
    write(Path("data/processed/checks.json"), dict(rent=rc, swim=sc))


if __name__ == "__main__":
    main()
