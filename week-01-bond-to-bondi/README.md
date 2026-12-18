# Bond to Bondi

[Open the interactive lab](https://www.sntheaimaster.com/projects/bond-to-bondi) · [Week 1 article](https://www.sntheaimaster.com/blog/regression-metrics-bias-variance) · [All scores](reports/metrics.json)

What does a two-bedroom flat rent for? How often does a rain-based classifier miss an elevated bacterial count? This lab uses two Sydney datasets to study regression, classification and the limits of both models.

## Follow one prediction from Python to the browser

Start with [the two NumPy estimators](src/models.py), then inspect [the exported coefficients](web/models). The companion portfolio contains the [TypeScript equations](https://github.com/SN1604129/sntheaimasterv2/blob/main/lib/bond-to-bondi/models.ts), [interactive components](https://github.com/SN1604129/sntheaimasterv2/tree/main/components/bond-to-bondi) and [a guide to running the cross-language checks](https://github.com/SN1604129/sntheaimasterv2/blob/main/docs/bond-to-bondi.md).

## Reproduce the experiment

Use Python 3.11 or newer. Run these commands from this directory.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make all
```

Without Make, run `python run_all.py` followed by `python -m pytest -q`. The first run downloads the public inputs. Later runs reuse local copies. Run the three notebooks in order with `jupyter lab` using the same environment. Notebook outputs are intentionally blank in Git.

The four files in [web/models](web/models) go into `public/models/bond-to-bondi/` in the Next.js portfolio. Copy all four together from the same run. The browser uses the from-scratch models. All sample counts, metrics, histories, coefficients and story charts come from Python. The site does not need an API key.

## What happened on the test set

FairRent trained on 384,487 lodgements through August 2026. The final 51,748 lodgements from September to November 2026 were held out. Both error measures below are AUD per week.

| Estimator | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Postcode and bedroom median | 131.99 | 234.13 | 0.636 |
| NumPy linear gradient descent | 141.67 | 247.58 | 0.593 |
| Ridge | 141.66 | 247.60 | 0.593 |
| Lasso | 141.68 | 247.59 | 0.593 |

The median baseline wins. It estimates each local bedroom group separately. The linear model assumes the same proportional bedroom effect across postcodes. Testing interactions on a future holdout would help examine that explanation. The 10th and 90th percentiles of test actual-to-predicted ratios define a descriptive band. They cannot independently establish future coverage. The log-space intercept represents a reference flat with zero bedrooms at month zero after centring postcode effects. It differs from the median of all homes.

SwimCast used 14,422 matched samples for fitting, 680 from June to August 2026 for validation, and 919 from September to November 2026 for testing. The positive class is a sample above 100 cfu/100 mL.

| Estimator | Precision | Recall | F1 | PR-AUC | Accuracy | TP / FP / TN / FN |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Prior two days above 10 mm | 14.7% | 40.6% | 0.216 | 0.299 | 77.9% | 28 / 162 / 688 / 41 |
| NumPy logistic gradient descent | 11.2% | 85.5% | 0.198 | 0.417 | 47.9% | 59 / 469 / 381 / 10 |
| Balanced scikit-learn logistic | 11.3% | 82.6% | 0.199 | 0.424 | 49.9% | 57 / 448 / 402 / 12 |

The highest NumPy threshold attaining at least 80% validation recall was 3.0135%. It picked up 13 of 16 validation positives. A low cutoff missed fewer positives but produced many false alarms. Always predicting a negative would score 92.5% accuracy while missing all 69 test positives. PR-AUC uses trapezoidal integration. The rain rule has only one operating point beyond the endpoints, so interpolation matters. Average precision is also recorded.

This study cutoff is a modelling convention. Rain observations cover prior calendar days. Scores are historical estimates, with no illness outcomes or live conditions. For swimming decisions use [official NSW Beachwatch](https://beachwatch.nsw.gov.au/). Rent estimates are historical associations for a postcode and cannot value a specific property.

## Walk through the scripts

1. [download.py](src/download.py) reads a fixed manifest of monthly XLSX files. It repeats the public Beachwatch download query and retrieves daily rainfall and postcode names. Pinning the date range preserves the intended test periods.
2. [clean_bonds.py](src/clean_bonds.py) finds the Postcode header after the title rows. It uses column names, checks rents and bedrooms, then applies approximate Sydney postcode ranges. The sample covers selected areas including some fringes. It is a sample of new bond lodgements, not the entire rental stock.
3. [clean_beaches.py](src/clean_beaches.py) keeps Sydney ocean and Sydney Harbour sites. It reads local dates, checks quality flags, converts tenths of millimetres and chooses the nearer of two stations by great-circle distance. Some storms are more local than this approximation.
4. [features.py](src/features.py) joins rainfall from days 1, 2 and 3 before each sample using calendar dates. Missing reports stay missing. Complete history is available for 16,021 of 16,404 samples. Only training rows determine the encoders and scales. A postcode with fewer than 30 training rows shares the other category.
5. [models.py](src/models.py) implements two gradients with NumPy. Linear regression reuses the design cross-products to make every epoch cheaper. Logistic regression turns log odds into a probability and minimises binary cross entropy.
6. [train_fairrent.py](src/train_fairrent.py) models log rent, exponentiates predictions and compares errors in dollars. Three expanding folds choose Ridge and Lasso penalties by dollar MAE. A matrix square root preserves the full regression loss while shrinking the solver input. The test suite checks this equivalence. The 50 replay frames use a separate 18-month fit and a three-month validation window.
7. [train_swimcast.py](src/train_swimcast.py) fixes thresholds on winter validation scores before inspecting spring outcomes. Its grid lets the site replay different precision and recall trade-offs. Rain curves hold summer fixed, assume 24-hour and 72-hour rain equal 60% and 120% of the two-day input, then average scores within each site type.
8. [bias_variance.py](src/bias_variance.py) fits degrees 1 to 15 on 20 monthly medians in each of three frequently observed postcodes and extrapolates four months. Look for exploding errors even when training loss is tiny.
9. [export.py](src/export.py) writes strict JSON and resolves postcode labels. [story.py](src/story.py) aggregates six chapters. The two scatter plots retain only unlabelled numeric pairs. [figures.py](src/figures.py) draws the reproducible PNGs.
10. [run_all.py](run_all.py) runs these steps in order. [test_lab.py](tests/test_lab.py) checks the gradients against scikit-learn, dates against each original rainfall record, and JSON predictions against 20 real examples per model. Only isolated unit tests use synthetic arrays.

## Data sources and licences

**NSW Fair Trading**, NSW, *Rental Bond Lodgements*, [Creative Commons Attribution](https://creativecommons.org/licenses/by/4.0/), sourced 16 December 2026, [Data.NSW rental bond dataset](https://data.nsw.gov.au/data/dataset/rental-bond-lodgement). © State of New South Wales. For current information visit [NSW Government](https://www.nsw.gov.au/housing-and-construction/rental-forms-surveys-and-data/rental-bond-data).

**NSW Department of Climate Change, Energy, the Environment and Water**, NSW, *Beachwatch*, [Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), sourced 16 December 2026, [Data.NSW Beachwatch Bacteriological Database](https://data.nsw.gov.au/data/dataset/beachwatch-and-harbourwatch-bacteriological-databasee2eeb). © State Government of NSW and NSW Department of Climate Change, Energy, the Environment and Water.

**NOAA National Climatic Data Center**, United States, *Global Historical Climatology Network – Daily (GHCN-Daily), Version 3*, [NOAA terms of use](https://www.ncei.noaa.gov/pub/data/cdo/documentation/GHCND_documentation.pdf), sourced 16 December 2026, [GHCN-Daily dataset](https://doi.org/10.7289/V5D21VHZ). Rainfall data originally from the Bureau of Meteorology. The NSW subset uses daily precipitation from Sydney Airport (ASN00066037) and Terrey Hills (ASN00066059), November 2021 to November 2026, [source flag a](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt). NOAA describes restrictions on sharing non-US data and derived products and on commercial re-export.

Dataset credit goes to M. J. Menne, I. Durre, B. Korzeniewski, S. McNeill, K. Thomas, X. Yin, S. Anthony, R. Ray, R. S. Vose, B. E. Gleason and T. G. Houston (2012). For the methods see Menne, Durre, Vose, Gleason and Houston (2012), [An Overview of the Global Historical Climatology Network-Daily Database](https://doi.org/10.1175/JTECH-D-11-00103.1), *Journal of Atmospheric and Oceanic Technology*, 29, 897–910.

**Matthew Proctor**, Australia, *Australian Postcodes database*, [public domain](https://www.matthewproctor.com/australian_postcodes), sourced 16 December 2026, [Australian Postcodes on GitHub](https://github.com/matthewproctor/australianpostcodes). Thank you to Matthew and the contributors for the suburb and postcode data.

Changes made: data was filtered to Greater Sydney, cleaned and aggregated for modelling.

**Independent learning project. Not affiliated with or endorsed by the NSW Government, Beachwatch or the Bureau of Meteorology.**

## Code and data licences

The [MIT licence](../LICENSE) covers the code. The original publishers retain their rights in the datasets, which are subject to their own licences and terms. Raw data files are excluded from Git. The [project ignore rules](.gitignore) cover both raw and processed data. Check the source terms before sharing derived products.

## Download details

- [NSW Fair Trading rental bonds](https://www.nsw.gov.au/housing-and-construction/rental-forms-surveys-and-data/rental-bond-data). Monthly lodgements only, December 2024 through November 2026. The [manifest](src/bonds.json) maps URLs to `data/raw/bonds/YYYY-MM.xlsx`. F, H and T are standard dwelling types. Other and unknown dwellings remain in the fit when the bedroom count is valid.
- [NSW Beachwatch water quality](https://beachwatch.nsw.gov.au/waterMonitoring/waterQualityData), State of NSW, [dataset listing](https://www.data.nsw.gov.au/data/dataset/beachwatch-and-harbourwatch-bacteriological-databasee2eeb). December 2021 to November 2026. The public download endpoint returns CSV with ISO local dates in `data/raw/beachwatch/lab.csv`. Site metadata go into `data/raw/locations.json`. Observations may be revised.
- Bureau of Meteorology records via [NOAA GHCN-Daily](https://www.ncei.noaa.gov/pub/data/ghcn/daily/), source flag a. Sydney Airport AMO 066037 and Terrey Hills AWS 066059. See the [format](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt). The two files in `data/raw/rainfall/` are 66037.dly and 66059.dly. A row labelled day D only contributes to samples after D.
- [Australian Postcodes by Matthew Proctor and contributors](https://github.com/matthewproctor/australianpostcodes), downloaded to `data/raw/postcodes.csv`. One display locality can represent a postcode shared by several suburbs. Nearby suggestions use SA4 region and historical median, without controlling for dwelling mix.

## Selected plots

![Sydney rental trend](reports/figures/story_01.png)
![Rent predictions on the held-out quarter](reports/figures/story_06.png)
![Rain and enterococci](reports/figures/story_04.png)
![Precision and recall](reports/figures/precision_recall.png)
![Validation error over polynomial degree](reports/figures/bias_variance_2000.png)

## What I learned

- The first assumption I would challenge is …
- The error I would prioritise and why …
- My next experiment on a fresh time window would be …
