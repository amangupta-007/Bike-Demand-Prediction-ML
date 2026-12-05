# Bike Demand Prediction — submission package

**Data label: SYNTHETIC.** The 180 rows are generated from the supplied starter brief with `random.Random(42)`. They are not observed bike-share records and do not support real-world deployment claims.

## Decision and prediction time
Decision: estimate bike demand for a given day so a hypothetical operator can plan capacity.
Prediction time: same-day, before the demand outcome is observed. This exercise assumes same-day `temp` and `rain` are already available at prediction time. If they are not, the feature set must be changed (for example, to weather forecasts available at that earlier time).

## Features and target
- `weekday`: integer category 0–6, defined as `day mod 7` with Day 1 indexing.
- `temp`: synthetic same-day temperature.
- `rain`: synthetic same-day rain flag (0/1).
- Target `demand`: synthetic daily bike demand; never used as an input feature.
- `day` is a chronology key and is not used as a model feature.

## Reproduce
Use Python 3.10+ recommended.

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell:
# .venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
python src/generate_data.py
python src/train_evaluate.py
python -m unittest discover -s tests -v
```

The generator writes `data/bike_demand.csv`. The supplied original generator is preserved at `sources/generate_data_starter.py`.

## Chronological evaluation
- Train: Days 1–120. Only this window fits models and preprocessing.
- Validation: Days 121–150. Used for model comparison and the one justified change.
- Test: Days 151–180. Held out until the model is frozen, then evaluated once.

Random splitting would mix later and earlier observations across sets. That can leak time-dependent patterns and make the evaluation less representative of predicting future days from past days.

## Results
Validation MAE: baseline **23.808**; numeric-weekday linear regression **4.610**; depth-3 tree **7.396**; weekday-one-hot linear regression **3.742**.

Frozen model: **linear_weekday_onehot**. Held-out test MAE: **3.461**; training-mean baseline test MAE: **16.960**. These metrics describe only this synthetic dataset.

## Files
- `src/`: data generator, training/evaluation pipeline and input validation.
- `data/`: synthetic CSV.
- `reports/`: metrics, predictions, EDA summary, validation errors, model card and environment.
- `figures/`: development-only EDA chart.
- `worksheets/`: completed checkpoint worksheets 01–06.
- `tests/`: input validation unit tests.
- `presentation/`: 5-slide project summary.
- `sources/`: untouched starter generator for provenance.

## Limits and failure conditions
Only 180 synthetic rows are available. The data-generating formula is simple and stable; real demand may depend on holidays, events, station capacity, seasonality, pricing, disruptions, user behaviour and forecast uncertainty. Same-day weather availability is an explicit assumption. Inputs outside weekday 0–6, rain 0/1, or finite numeric temperature are rejected. The model is not validated on real operations and should not be deployed for staffing or fleet decisions.

## AI assistance and provenance
The supplied starter kit and its brief are the project source. AI assistance was used to help assemble code, documentation and presentation; the generated code was executed and the reported metrics come from the reproducible local run. Review and understand every file before submission.

## Schedule note
The task card shared in chat labels checkpoints Day 2, 4, 6, 8, 11 and 14. The supplied DOCX workbook describes relative targets Day 7, 14, 21, 28, 35 and 45. This package completes the same six checkpoint deliverables; confirm the applicable calendar with the mentor.
