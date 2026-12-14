# Listener Engagement & Premium Conversion Analytics

**Author:** [Deepak](https://github.com/dpkverma)  
**Domain:** Music streaming, product experimentation and subscription analytics  
**Project type:** Applied statistics and machine learning

An end-to-end data science case study examining listener engagement, a Discover Weekly recommendation experiment, Free-to-Premium conversion and platform demand. The analysis uses an assignment-provided Spotify-inspired dataset; it is not an official Spotify project or a production system.

[View the complete executed notebook](notebooks/listener_engagement_analytics.ipynb)

## Business objectives

- Understand listening behaviour and identify highly engaged and power listeners.
- Evaluate whether the new recommendation experience improves listening time and conversion.
- Estimate monthly listening minutes and compare regularization methods.
- Compare classifiers for identifying Premium converters among initially Free users.
- Examine weekly streaming demand and the change around the March 2 rollout.

## Dataset

| Sheet | Records | Description |
|---|---:|---|
| `user_data` | 3,200 | Listener-level observations and experiment outcomes |
| `daily_trends` | 120 | Daily activity, January–April 2026 |
| `data_dictionary` | 22 | Variable definitions |

The user dataset contains 45 missing offline-download values, handled with median imputation for descriptive analysis. Offline downloads are excluded from the predictive models. Conversion analysis uses the 2,262 users who started on Free rather than treating existing Premium users as new conversions.

See [dataset instructions](data/README.md) for access and placement. The workbook is not distributed through Git by default.

## Methodology

| Questions | Analysis |
|---|---|
| Q1–Q3 | Descriptive statistics, percentiles, segmentation, Pearson correlation |
| Q4–Q5 | Conditional probability, chi-square association, sampling and confidence intervals |
| Q6–Q8 | Hypothesis formulation, Welch's t-test, Cohen's d, conversion A/B test |
| Q9–Q10 | Linear regression, holdout evaluation, VIF, Ridge, Lasso and learning curves |
| Q11–Q12 | Logistic regression, k-NN, decision tree and stratified five-fold cross-validation |
| Q13 | Daily trends, seven-day moving average, weekday/weekend analysis and rollout comparison |

## Key results

| Finding | Result |
|---|---:|
| Average monthly listening time | 666.05 minutes |
| Highly engaged threshold | Above 790 minutes/month (P75) |
| Power listener threshold | Above 916 minutes/month (P90) |
| Weekly sessions correlation with monthly minutes | 0.722 |
| Test vs Control mean listening time | 715.90 vs 612.99 minutes |
| Relative listening-time uplift | 16.8% |
| Free-to-Premium conversion (Control → Test) | 13.42% → 24.16% |
| Absolute conversion difference | 10.74 percentage points |
| Weekend total streaming uplift | 37.7% |
| Four-week post-rollout streaming change | +14.04% |

### Experiment analysis

The Welch test on monthly listening time yielded t = 16.078, p = 5.37e-56 and Cohen's d = 0.57. The Test group's mean was 102.91 minutes higher than Control (95% CI approximately 90.36–115.46 minutes). Among initially Free users, the conversion comparison yielded chi-square = 41.80 and p = 1.01e-10. These findings support continued monitoring and evaluation of the recommendation experience, subject to valid assignment and independent observations.

### Monthly listening regression

80:20 train/test split (2,560 / 640 users), with numerical scaling fitted on training data. Ridge and Lasso use the same split and features, with alpha = 1; these alphas were not tuned.

| Model | Test MAE (min) | Test RMSE (min) | Test R² |
|---|---:|---:|---:|
| Linear regression | 74.32 | 93.01 | 0.7383 |
| Ridge | 74.32 | 93.00 | 0.7384 |
| Lasso | 74.38 | 92.90 | 0.7390 |

The plain linear model reduces RMSE by about 49% compared with the mean baseline (181.87 minutes). VIF values are near 1, and the learning curves converge near 91 minutes RMSE. There is no strong evidence of severe overfitting, and the tested regularization strengths provide negligible performance improvements. The original linear model is a reasonable explanatory baseline.

![Regression diagnostics](images/q09_regression_diagnostics.png)

![Learning curve](images/q10_learning_curve.png)

### Premium conversion classification

Mean five-fold stratified cross-validation scores on initially Free users:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.590 | 0.253 | 0.601 | 0.356 | 0.633 |
| k-NN (k=51) | 0.811 | 0.000 | 0.000 | 0.000 | 0.628 |
| Decision tree (depth=3) | 0.554 | 0.242 | 0.638 | 0.350 | 0.607 |

The high k-NN accuracy matches the majority-class baseline and misses converters at its default threshold. Logistic regression is a useful experimental candidate given its F1 and ROC-AUC, but discrimination is modest. The reported scores are exploratory CV results, not independent test results; k-NN and tree parameters were selected on the same folds.

![Classifier metrics](images/q12_classifier_metrics.png)

### Streaming demand

Weekend streaming is approximately 38% above weekday volume. The four-week comparison around March 2 shows a 14.04% increase in average daily streaming minutes, consistent with a sustained change, but not sufficient to isolate a causal rollout effect.

![Daily streaming trends](images/q13_daily_streaming_trends.png)

## Business recommendations

- Continue monitoring the recommendation experiment's engagement, conversion and retention outcomes.
- Use percentile-based listener segments for engagement analysis.
- Treat the regression model as an analytical baseline rather than a guaranteed forecast.
- Improve conversion prediction with pre-conversion behavioural data and independent threshold validation.
- Use historical weekend activity patterns to inform infrastructure and engagement planning.

## Limitations

- Educational dataset; findings are not claims about Spotify's real-world platform.
- Study-window predictors may be measured after the event of interest. Temporal leakage is possible, so models are retrospective rather than validated prospective predictors.
- Classifier probability calibration and independent validation are not established.
- A before-and-after platform comparison cannot establish causality in isolation.
- Four months of daily activity do not establish long-term seasonality.

## Repository structure

```text
spotify-listener-engagement-analytics/
├── data/
│   ├── README.md
│   └── spotify_listener_dataset.xlsx   # local only; ignored by Git
├── images/                            # extracted analytical charts
├── notebooks/
│   └── listener_engagement_analytics.ipynb
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Run locally

The notebook was executed successfully in a Python 3.13 environment using the pinned dependencies. The original notebook was authored in Python 3.11; Python 3.13 is recommended for reproducing the packaged results.

```bash
git clone https://github.com/dpkverma/spotify-listener-engagement-analytics.git
cd spotify-listener-engagement-analytics
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place the authorized workbook in `data/spotify_listener_dataset.xlsx`, then launch:

```bash
jupyter lab
```

Open `notebooks/listener_engagement_analytics.ipynb` and select **Kernel → Restart Kernel and Run All Cells**. Saved outputs are included so readers can inspect the analysis without obtaining the workbook.

## Technology stack

Python, Pandas, NumPy, SciPy, Statsmodels, Scikit-learn, Matplotlib, Seaborn, OpenPyXL and JupyterLab.

## License

[MIT License](LICENSE) for the author's original code and documentation. The supplied workbook, third-party content and trademarks are not covered by this license. Dataset and derived-output publication permissions must be checked separately.
