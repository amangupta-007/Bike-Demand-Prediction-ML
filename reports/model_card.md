# Model Card — Synthetic Bike Demand Prediction

## Model purpose
Predict synthetic daily bike demand from weekday, same-day temperature and rain flag for an educational exercise.

## Intended use
Learning chronological validation, preprocessing, regression, error analysis and reproducibility. Not for real-world fleet allocation, business decisions or public deployment.

## Data
180 sequential synthetic rows generated with seed 42. Days 1–120 train, 121–150 validation, 151–180 held-out test. The supplied generator uses a deterministic formula with seeded random noise. No real people, trips or operator records are included.

## Prediction-time assumptions
Same-day weekday, temperature and rain are available before the demand decision. If weather is only known after the decision time, this model's feature set is invalid for that use.

## Inputs and output
Inputs: weekday (integer 0–6), temp (finite numeric), rain (0 or 1). Output: non-negative predicted synthetic daily demand. Demand is never an input.

## Model and preprocessing
Selected model: linear_weekday_onehot. Linear regression with temperature/rain scaling and one-hot weekday encoding. Preprocessing is fitted on training rows only. Selection is based on validation MAE.

## Performance
Validation MAE: 3.742; validation training-mean baseline MAE: 23.808.
Held-out test MAE: 3.461; test training-mean baseline MAE: 16.960.
These results are specific to the synthetic generator and do not estimate real-world accuracy.

## Evaluation and limitations
Chronological split only. Test was held out until model freeze and evaluated once. Small sample, fixed formula, limited features, no holidays/events/station-level effects, no uncertainty intervals, and no real-world distribution shift evaluation. Low-count subgroup results are descriptive only.

## Ethical and operational considerations
Do not use these results to make actual service or staffing decisions. Before any real use, collect representative lawful data, define actual decision and feature availability, validate across time and locations, assess errors across relevant groups/conditions, monitor drift and obtain domain review.

## Failure conditions
Reject invalid weekday/rain values, missing or non-numeric temperature, and non-finite temperature. Predictions may be unreliable outside the synthetic training range or under conditions absent from the generator.
