# АгроПрогноз

Настольное Windows-приложение для прогнозирования урожайности сельскохозяйственных культур (т/га) методами машинного обучения.

## Данные

Обучение — только на реальных данных: датасет FAO + World Bank (`data/yield_df.csv`):
28 242 записи, 101 страна, 10 культур, 1990–2013 годы.
Признаки: страна, культура, год, осадки (мм/год), пестициды (т), средняя температура (°C).
Целевая переменная — урожайность (т/га, пересчёт из гектограммов).

## Установка и запуск

1. Установите Python 3.10+ (python.org, с галочкой Add to PATH).
2. Установите зависимости:

   ```
   pip install -r requirements.txt
   ```

3. Запустите приложение:

   ```
   python app.py
   ```

   или дважды щёлкните `run.bat`.

## Интерфейс

- **Данные** — просмотр датасета, статистика, загрузка своего CSV.
- **Обучение** — случайный лес (300 деревьев решений), разбиение по годам 1990–2010 → 2011–2013, метрики R², MAE, RMSE, MAPE, графики, сохранение/загрузка модели.
- **Прогноз** — ввод параметров, прогноз урожайности с указанием средней ошибки модели.

## Сборка в EXE (Windows)

```
pip install pyinstaller
pyinstaller --noconfirm --clean --onefile --windowed --name AgroForecast ^
  --icon agroforecast.ico --version-file version_info.txt ^
  --add-data "..\data\yield_df.csv;data" app.py
```

Файл `AgroForecast.exe` появится в папке `dist`.

## Сборка в APP (macOS)

```
pip install pyinstaller
pyinstaller --noconfirm --clean --windowed --name AgroForecast \
  --icon agroforecast.icns \
  --add-data "data/yield_df.csv:data" app.py
```

Приложение `AgroForecast.app` появится в папке `dist`.

## Структура

```
AgroForecast/
├── app.py           # графический интерфейс (Tkinter)
├── ml_model.py      # модели, обучение, метрики, сохранение
├── data_loader.py   # загрузка и очистка CSV
├── requirements.txt
└── run.bat
```
