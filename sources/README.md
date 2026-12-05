# Data Science & Machine Learning student starter kit

This kit fills the practical setup and starter-file gaps in the Classroom project. Read it with assignment 00 and the editable student workbook. It contains learning inputs and blank templates, not a finished submission.

## Start in 30 to 60 minutes

You need Python, basic data frames and a notebook/script. Follow the Python/scikit-learn guides. Use a virtual environment and record exact versions; a CPU is sufficient.

1. Download and extract this ZIP into your own project folder. Open student-workbook.docx in a compatible editor or upload your own copy to Google Docs. Open CSVs using Excel, Calc or your chosen data tool; preserve an untouched raw copy. Open this README in a text editor, or use student-guide.html in a browser.
2. Read starter-brief.txt and the clarifications below. Create Brief, Research, Build, Test and Final folders.
3. Record your tool/version, one learning goal and a realistic 6–8 hours/week schedule. Complete one tiny example before scaling up.
4. Use worksheet-01.csv through worksheet-06.csv for the matching checkpoint; CSVs are blank, expandable templates and do not contain formulas. Calculate in your own working file. The DOCX has the worked examples and room for narrative.
5. Keep evidence-log.csv and file-index.csv throughout. A blank or not-run test is not a pass.

## Project rules and worked checks

A standard-library generator and generated 180-row CSV are supplied. It draws temperature noise, then rain, then demand noise separately for each day using Python random.Random(42), with days 1–180, radians in sin(day/28), Python round and weekday=day%7. This fixes ambiguity between random libraries and draw order. Re-run it and compare the output to the supplied CSV. Use days 1–120 training, 121–150 validation, 151–180 test. Keep test outcomes out of EDA/model selection until the final freeze. State the prediction time: this exercise assumes same-day weather features are known; do not call it a next-day forecast without a weather-availability assumption. MAE is mean absolute error; baseline predicts training-mean demand. Fit transformations only on training; define missing/invalid input behaviour.

## Six checkpoints

### 01 Frame and generate

Target: project Day 7.

Task: Define decision,prediction time,features;generate data.

Hand in: Brief,generation code and dictionary.

Worked method: With Day 1 indexing, weekday = day mod 7. State that convention; generate temp, rain, then noise in the documented order.

Acceptance check: Clearly label synthetic data and feature availability.

### 02 Explore without leakage

Target: project Day 14.

Task: Profile patterns and establish chronological windows/baseline.

Hand in: EDA,split diagram and naive forecast.

Worked method: A naive baseline can predict the training mean. Compute its validation MAE without using validation demand to fit that mean.

Acceptance check: Keep test untouched;explain why random split misleads.

### 03 Train a small model

Target: project Day 21.

Task: Fit simple linear/tree model and compare with baseline.

Hand in: Training code,MAE table and preprocessing notes.

Worked method: MAE = mean(abs(actual − prediction)). Fit any scaler on training rows only, then transform validation rows.

Acceptance check: Fit preprocessing on training only;same validation window.

### 04 Understand failures

Target: project Day 28.

Task: Analyse errors by rain,weekday,demand and invalid inputs.

Hand in: Error analysis,robustness checks and model card draft.

Worked method: Compare rainy and dry rows with their counts. A low-count slice may not support a strong conclusion.

Acceptance check: Do not tune on test;include baseline-winning cases.

### 05 Improve with discipline

Target: project Day 35.

Task: Make one justified change;evaluate once on held-out test.

Hand in: Experiment log,final metrics and limitations.

Worked method: Choose the final model before evaluating Days 151–180. Repeated test-set tuning turns the test into validation data.

Acceptance check: Record hypothesis;synthetic accuracy is not deployment readiness.

### 06 Deliver reproducible science

Target: project Day 45.

Task: Package generation,training,evaluation,prediction example.

Hand in: Code,requirements,model card and5slides.

Worked method: Record seed 42, generation order and package versions. Synthetic performance does not establish readiness for a real bike scheme.

Acceptance check: Fresh run reproduces results within stated tolerance;explain failure conditions.

## Submission and feedback

Day 1 is the learner start date agreed with the mentor. The Classroom targets are relative; no fixed calendar deadline is imposed by this master class. Complete 00, checkpoints 01–06 and the final handover. Checkpoint 07 is optional and needs an agreed extension scope. There is no automatic completion/certificate threshold; the mentor reviews the evidence against the published criteria. No response-time guarantee is specified; confirm review timing with your mentor.

In the matching assignment, choose Add or create, attach your own completed worksheet and required project files or viewable links, then Turn in. Include editable source and a PDF or README explaining how to inspect it. A screenshot alone cannot replace working code/model where required. Use CS_Track_Wxx_YourName_v1 and increase the version after feedback. Check reviewer access without making private work publicly editable.

If blocked, spend 20 minutes reducing the problem, record expected/actual results and attempts, then ask one focused question in a private comment. If peers are unavailable, use the stated self-review/role-play alternative and label it. A real runnable environment is required for coding tracks; resolve access before committing. Do not present a simulation as a real test or claim measured improvements without evidence. Credit external work and AI assistance and explain your own checks. No purchase, public deployment or real outreach is required.

## Final handover checklist

- Editable source opens from a fresh extracted copy.
- README gives exact setup, start, reset and test steps where relevant.
- Raw and working data, assumptions and units are distinguishable.
- Every required deliverable is in the file index.
- Tests have actual evidence, including failures and unresolved limits.
- Rights, sources and AI assistance are disclosed.
- Final reflection states one limitation and a next step.

## Official learning references

- python: https://docs.python.org/3/tutorial/
- ml: https://scikit-learn.org/stable/getting_started.html

Use the current official setup instructions and record your actual versions. These references supplement the self-contained project brief.
