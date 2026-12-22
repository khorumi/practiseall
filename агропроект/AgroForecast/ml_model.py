import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data_loader import CATEGORICAL, FEATURE_RU, FEATURES, TARGET

N_ESTIMATORS = 300
TEST_YEAR = 2011


def build_pipeline():
    preprocess = ColumnTransformer(
        [('onehot', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL)],
        remainder='passthrough',
    )
    model = RandomForestRegressor(n_estimators=N_ESTIMATORS, random_state=42, n_jobs=-1)
    return Pipeline([('preprocess', preprocess), ('model', model)])


def train_and_evaluate(df):
    X = df[FEATURES]
    y = df[TARGET]
    train_mask = (df['Year'] < TEST_YEAR).to_numpy()
    test_mask = ~train_mask

    pipeline = build_pipeline()
    pipeline.fit(X[train_mask], y[train_mask])
    y_pred = pipeline.predict(X[test_mask])
    y_test = y[test_mask].to_numpy()

    return {
        'pipeline': pipeline,
        'metrics': {
            'R2': r2_score(y_test, y_pred),
            'MAE': mean_absolute_error(y_test, y_pred),
            'RMSE': float(np.sqrt(mean_squared_error(y_test, y_pred))),
            'MAPE': mean_absolute_percentage_error(y_test, y_pred) * 100,
        },
        'y_test': y_test,
        'y_pred': y_pred,
        'importance': _feature_importance(pipeline),
        'train_n': int(train_mask.sum()),
        'test_n': int(test_mask.sum()),
    }


def _feature_importance(pipeline):
    model = pipeline.named_steps['model']
    values = model.feature_importances_
    names = pipeline.named_steps['preprocess'].get_feature_names_out()
    grouped = {}
    for name, value in zip(names, values):
        raw = name.split('__')[-1]
        group = raw if raw in FEATURE_RU else raw.split('_')[0]
        grouped[group] = grouped.get(group, 0.0) + float(value)
    items = [(FEATURE_RU.get(g, g), v) for g, v in grouped.items()]
    items.sort(key=lambda t: t[1], reverse=True)
    return items


def save_model(pipeline, path):
    joblib.dump(pipeline, path)


def load_model(path):
    return joblib.load(path)


def predict(pipeline, inputs):
    row = pd.DataFrame([inputs])
    return float(pipeline.predict(row)[0])
