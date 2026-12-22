import pandas as pd

FEATURES = ['Area', 'Item', 'Year', 'Rainfall_mm', 'Pesticides_t', 'Avg_temp']
TARGET = 'Yield_t_ha'
CATEGORICAL = ['Area', 'Item']

COLUMN_RU = {
    'Area': 'Страна',
    'Item': 'Культура',
    'Year': 'Год',
    'Yield_t_ha': 'Урожайность, т/га',
    'Rainfall_mm': 'Осадки, мм/год',
    'Pesticides_t': 'Пестициды, т',
    'Avg_temp': 'Средняя температура, °C',
}

FEATURE_RU = {
    'Area': 'Страна',
    'Item': 'Культура',
    'Year': 'Год',
    'Rainfall_mm': 'Осадки',
    'Pesticides_t': 'Пестициды',
    'Avg_temp': 'Температура',
}


def load_dataset(path):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.lower().startswith('unnamed')])
    if 'hg/ha_yield' in df.columns:
        df[TARGET] = df['hg/ha_yield'] / 10000
        df = df.drop(columns=['hg/ha_yield'])
    df = df.rename(columns={
        'average_rain_fall_mm_per_year': 'Rainfall_mm',
        'pesticides_tonnes': 'Pesticides_t',
        'avg_temp': 'Avg_temp',
    })
    return df.dropna()
