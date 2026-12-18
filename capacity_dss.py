"""Shared forecasting and capacity planning logic.

Developed with OpenAI Codex assistance for 7BUIS033W.
"""


from dataclasses import dataclass
from math import ceil

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DEVELOPMENT_DAYS = 45
TEST_DAYS = 45
PRESSURE_RATE = 0.95
REVIEW_RATES = (0.92, 0.93, 0.94, 0.95)
MISSED_PRESSURE_COST = 4
OTHER_REVIEW_COST = 1
RIDGE_ALPHA = 10
TARGETS = ['attendances', 'beds_occupied']


def load_sitrep(source):
    data = pd.read_csv(source)
    data['date'] = pd.to_datetime(data['date'], format='%d/%m/%Y')
    data = data.sort_values('date').set_index('date')
    model_inputs = TARGETS + ['admissions', 'beds_open', 'closure_flag']
    if (data['hospital'].nunique() != 1 or data.index.has_duplicates
        or not data.index.equals(pd.date_range(data.index.min(), data.index.max()))
        or data[model_inputs].isna().any().any()):
        raise ValueError('Review missing, duplicate or multi-hospital records before forecasting.')
    if (
        (data[model_inputs] < 0).any().any()
        or (data['beds_open'] == 0).any()
        or (data['beds_occupied'] > data['beds_open']).any()
        or not data['closure_flag'].eq(0).all()
    ):
        raise ValueError('Review invalid counts or recorded closures before forecasting.')

    data['occupancy_pct'] = 100 * data['beds_occupied'] / data['beds_open']
    return data


def make_features(history, dates):
    features = pd.DataFrame(index=dates)
    for day in range(1, 7):
        features[f'weekday_{day}'] = (dates.dayofweek == day).astype(int)
    for column in TARGETS + ['admissions']:
        previous_day = history[column].reindex(dates - pd.Timedelta(days=1))
        features[f'{column}_lag1'] = previous_day.to_numpy()
    for column in TARGETS:
        same_weekdays = [
            history[column].reindex(dates - pd.Timedelta(weeks=week)).to_numpy()
            for week in (1, 2, 3, 4)
        ]
        features[f'{column}_lag7'] = same_weekdays[0]
        features[f'{column}_weekday_mean'] = np.mean(same_weekdays, axis=0)
    return features


def fit_ridge(training_features, target):
    model = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    model.fit(training_features, target)
    return model


def predict_ridge(training_features, training_targets, forecast_features):
    predictions = {}
    for target in TARGETS:
        model = fit_ridge(training_features, training_targets[target])
        predictions[target] = max(0.0, float(model.predict(forecast_features)[0]))
    return predictions


def explain_next_day(data, features, target):
    """Decompose the Ridge prediction relative to the training feature means."""
    tomorrow = data.index.max() + pd.Timedelta(days=1)
    inputs = make_features(data, pd.DatetimeIndex([tomorrow]))
    model = fit_ridge(features, data.loc[features.index, target])
    scaled = model.named_steps["standardscaler"].transform(inputs)[0]
    ridge = model.named_steps["ridge"]
    contributions = pd.Series(scaled * ridge.coef_, index=features.columns)
    baseline = float(ridge.intercept_)
    raw = baseline + float(contributions.sum())
    prediction = max(0.0, raw)
    groups = {"Day of week": float(contributions.loc[contributions.index.str.startswith("weekday_")].sum())}
    labels = {"attendances": "A&E attendances", "beds_occupied": "Occupied beds",
              "admissions": "Admissions"}
    for column, label in labels.items():
        for suffix, period in [("lag1", "Yesterday"), ("lag7", "Last week"),
                               ("weekday_mean", "Four matching weekdays")]:
            feature = f"{column}_{suffix}"
            if feature in contributions:
                groups[f"{label} · {period}"] = float(contributions[feature])
    if raw < 0:
        groups["Non-negative forecast adjustment"] = -raw
    assert np.isclose(baseline + sum(groups.values()), prediction)
    return {"baseline": baseline, "prediction": prediction, "contributions": groups}


def rolling_forecasts(data):
    features = make_features(data, data.index).dropna()
    development_dates = data.index[-(DEVELOPMENT_DAYS + TEST_DAYS):-TEST_DAYS]
    test_dates = data.index[-TEST_DAYS:]
    if len(development_dates) != DEVELOPMENT_DAYS or len(test_dates) != TEST_DAYS:
        raise ValueError('Insufficient history for the requested development and test periods.')
    forecast_dates = development_dates.append(test_dates)
    if not forecast_dates.isin(features.index).all() or features.index[0] >= development_dates[0]:
        raise ValueError('Insufficient history for lag features and initial model fitting.')
    assert development_dates[-1] < test_dates[0]


    records = []
    for date in forecast_dates:
        training_dates = features.index[features.index < date]
        forecast_features = features.loc[[date]]
        predictions = predict_ridge(
            features.loc[training_dates], data.loc[training_dates, TARGETS], forecast_features
        )
        records.append((date, 'Ridge regression', *[predictions[target] for target in TARGETS]))
        for label, suffix in [('Yesterday', 'lag1'), ('Last week', 'lag7'),
                              ('Four-week weekday mean', 'weekday_mean')]:
            values = [forecast_features.at[date, f'{target}_{suffix}'] for target in TARGETS]
            records.append((date, label, *values))

    forecasts = pd.DataFrame(records, columns=['date', 'method', *TARGETS]).set_index('date')
    return features, development_dates, test_dates, forecasts


@dataclass(frozen=True)
class CapacityDecision:
    occupancy: float
    review: bool
    extra_staffed_beds: int
    risk_level: str

    @property
    def action(self):
        return 'Review temporary capacity' if self.review else 'Routine monitoring'


def capacity_decision(predicted_beds, staffed_beds, review_rate, pressure_rate):
    if not np.isfinite(predicted_beds) or predicted_beds < 0:
        raise ValueError('Predicted occupied beds must be finite and non-negative.')
    if not np.isfinite(staffed_beds) or staffed_beds <= 0 or int(staffed_beds) != staffed_beds:
        raise ValueError('Staffed bed capacity must be a positive whole number.')
    if not 0 < review_rate <= pressure_rate <= 1:
        raise ValueError('Review and pressure thresholds must be ordered and in (0, 1].')

    occupancy = predicted_beds / staffed_beds
    if occupancy >= 1:
        risk_level = "Critical"
    elif occupancy >= pressure_rate:
        risk_level = "High pressure"
    elif occupancy >= review_rate:
        risk_level = "Watch"
    else:
        risk_level = "Normal"
    return CapacityDecision(
        occupancy=occupancy,
        review=occupancy >= review_rate,
        extra_staffed_beds=max(0, ceil(predicted_beds / pressure_rate) - int(staffed_beds)),
        risk_level=risk_level,
    )


def occupied_forecast(forecasts, method, dates):
    return forecasts.loc[forecasts['method'].eq(method), 'beds_occupied'].loc[dates]


def calibrate_bed_uncertainty(data, forecasts, method, development_dates, test_dates, level=0.90):
    """Estimate an empirical prediction margin from development forecast errors."""
    if not 0 < level < 1:
        raise ValueError("Interval level must be between zero and one.")
    development = occupied_forecast(forecasts, method, development_dates)
    errors = (data.loc[development_dates, "beds_occupied"] - development).abs()
    if errors.empty or not np.isfinite(errors).all():
        raise ValueError("Complete development forecast errors are required.")
    # Finite-sample upper order statistic. Serial dependence and rule selection
    # limit the interpretation of the nominal coverage rate.
    rank = min(len(errors), ceil((len(errors) + 1) * level))
    margin = float(np.sort(errors.to_numpy())[rank - 1])
    test = occupied_forecast(forecasts, method, test_dates)
    actual = data.loc[test_dates, "beds_occupied"]
    covered = int(actual.between((test - margin).clip(lower=0), test + margin).sum())
    return {"level": level, "margin": margin, "development_days": len(errors),
            "test_covered": covered, "test_days": len(test)}


def rescore_policies(scores, missed_pressure_cost, other_review_cost):
    """Compare the same held-out decisions under different assumed costs."""
    if not all(np.isfinite(cost) and cost >= 0
               for cost in (missed_pressure_cost, other_review_cost)):
        raise ValueError("Decision costs must be finite and non-negative.")
    result = scores.copy()
    result["Decision cost"] = (
        missed_pressure_cost * result["Pressure days missed"]
        + other_review_cost * result["Other days flagged"]
    )
    return result


def evaluate_alerts(prediction, capacity, pressure, review_rate):
    capacity = capacity.reindex(prediction.index)
    pressure = pressure.reindex(prediction.index)
    if capacity.isna().any() or pressure.isna().any():
        raise ValueError('A forecast date is missing its capacity or observed outcome.')
    decisions = [
        capacity_decision(beds, open_beds, review_rate, PRESSURE_RATE)
        for beds, open_beds in zip(prediction, capacity)
    ]
    alert = pd.Series([decision.review for decision in decisions], index=prediction.index)
    hits = int((alert & pressure).sum())
    misses = int((~alert & pressure).sum())
    other_reviews = int((alert & ~pressure).sum())
    return {
        'Pressure days flagged': hits,
        'Pressure days missed': misses,
        'Other days flagged': other_reviews,
        'Total reviews': int(alert.sum()),
        'Decision cost': MISSED_PRESSURE_COST * misses + OTHER_REVIEW_COST * other_reviews,
    }


def select_rule(forecasts, development_dates, planned_capacity, observed_pressure):
    development_rows = []
    for method in forecasts['method'].unique():
        for rate in REVIEW_RATES:
            metrics = evaluate_alerts(
                occupied_forecast(forecasts, method, development_dates),
                planned_capacity,
                observed_pressure,
                rate,
            )
            development_rows.append({'Method': method, 'Review threshold': rate, **metrics})

    # Break ties by missed pressure days, review workload, then stable rule order.
    development_scores = pd.DataFrame(development_rows).sort_values(
        ['Decision cost', 'Pressure days missed', 'Total reviews', 'Method', 'Review threshold']
    )
    return development_scores


def forecast_accuracy(data, forecasts, test_dates):
    test_forecasts = forecasts.loc[test_dates]
    errors = test_forecasts[TARGETS].subtract(data[TARGETS].reindex(test_forecasts.index))
    accuracy = errors.abs().groupby(test_forecasts['method']).mean()
    accuracy.columns = ['Attendance MAE', 'Occupied-bed MAE']
    return accuracy


def compare_policies(forecasts, test_dates, planned_capacity, observed_pressure, alert_method, alert_rate):
    test_alert_beds = occupied_forecast(forecasts, alert_method, test_dates)
    test_metrics = evaluate_alerts(test_alert_beds, planned_capacity, observed_pressure, alert_rate)
    pressure_days = int(observed_pressure.loc[test_dates].sum())
    return pd.DataFrame.from_dict({
        'Frozen rule': test_metrics,
        'Always review': {
            'Pressure days flagged': pressure_days, 'Pressure days missed': 0,
            'Other days flagged': len(test_dates) - pressure_days, 'Total reviews': len(test_dates),
            'Decision cost': (len(test_dates) - pressure_days) * OTHER_REVIEW_COST,
        },
        'Routine monitoring only': {
            'Pressure days flagged': 0, 'Pressure days missed': pressure_days,
            'Other days flagged': 0, 'Total reviews': 0,
            'Decision cost': pressure_days * MISSED_PRESSURE_COST,
        },
    }, orient='index')


def forecast_next_day(data, features):
    tomorrow = data.index.max() + pd.Timedelta(days=1)
    next_features = make_features(data, pd.DatetimeIndex([tomorrow]))
    next_forecast = predict_ridge(features, data.loc[features.index, TARGETS], next_features)
    next_bed_estimates = {
        'Ridge regression': next_forecast['beds_occupied'],
        'Yesterday': next_features.at[tomorrow, 'beds_occupied_lag1'],
        'Last week': next_features.at[tomorrow, 'beds_occupied_lag7'],
        'Four-week weekday mean': next_features.at[tomorrow, 'beds_occupied_weekday_mean'],
    }
    return tomorrow, next_forecast, next_bed_estimates
