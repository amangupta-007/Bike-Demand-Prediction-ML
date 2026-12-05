# Project Brief — Synthetic Bike Demand Prediction

## Decision
Estimate daily bike demand to support a hypothetical daily capacity-planning decision.

## Prediction time
Same-day, before the demand outcome is observed. This exercise assumes same-day temperature and rain are already available at prediction time. If they are not, use only weather forecasts or other inputs available at the real decision time.

## Features
- weekday: day-of-week category, weekday = day mod 7 using Day 1 indexing.
- temp: synthetic same-day temperature.
- rain: synthetic same-day rain flag (0/1).

## Target
demand: synthetic daily bike demand. It is not available at prediction time and is never used as an input feature.

## Data and scope
180 sequential synthetic days, generated using Python random.Random(42). This is an educational exercise, not observed bike-share data and not a real-world forecasting claim.

## Evaluation
Train Days 1–120; validation Days 121–150; test Days 151–180. The test window is held out until the model is frozen using validation results.
