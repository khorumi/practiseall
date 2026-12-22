import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import data_loader
import ml_model

APP_TITLE = 'АгроПрогноз — прогнозирование урожайности сельскохозяйственных культур'


def resource_path(relative):
    base = getattr(sys, '_MEIPASS', Path(__file__).parent)
    return Path(base) / relative


def default_data_path():
    bundled = resource_path('data/yield_df.csv')
    if bundled.exists():
        return bundled
    return Path(__file__).parent.parent / 'data' / 'yield_df.csv'


class AgroForecastApp:
    def __init__(self, root):
        self.root = root
        self.dataset = None
        self.pipeline = None
        self.model_mae = None
        self.train_result = None
        self.train_thread = None
        self.status_text = tk.StringVar(value='Загрузите датасет и обучите модель')
        self._build_ui()
        self.load_data(default_data_path(), silent=True)

    def _build_ui(self):
        self.root.title(APP_TITLE)
        self.root.geometry('1280x820')
        self.root.minsize(1120, 720)
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('Big.TLabel', font=('Segoe UI', 14, 'bold'))

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=6, pady=(6, 0))
        self._build_data_tab()
        self._build_train_tab()
        self._build_predict_tab()

        status = ttk.Label(self.root, textvariable=self.status_text, anchor='w', relief='sunken', padding=(6, 2))
        status.pack(fill='x', side='bottom')

    # ---------- Вкладка «Данные» ----------
    def _build_data_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text='  Данные  ')

        top = ttk.Frame(tab)
        top.pack(fill='x', padx=8, pady=6)
        ttk.Button(top, text='Загрузить датасет (CSV)…', command=self.choose_data_file).pack(side='left')
        ttk.Button(top, text='Обучить модель по этим данным →', command=lambda: self.notebook.select(1)).pack(side='left', padx=8)

        self.data_info = ttk.Label(top, text='Датасет не загружен')
        self.data_info.pack(side='left', padx=8)

        table_frame = ttk.Frame(tab)
        table_frame.pack(fill='both', expand=True, padx=8, pady=4)
        columns = list(data_loader.COLUMN_RU.values())
        self.table = ttk.Treeview(table_frame, columns=columns, show='headings', height=16)
        for col in columns:
            self.table.heading(col, text=col)
            self.table.column(col, width=150, anchor='center')
        vsb = ttk.Scrollbar(table_frame, orient='vertical', command=self.table.yview)
        hsb = ttk.Scrollbar(table_frame, orient='horizontal', command=self.table.xview)
        self.table.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.table.grid(row=0, column=0, sticky='nsew')
        vsb.grid(row=0, column=1, sticky='ns')
        hsb.grid(row=1, column=0, sticky='ew')
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)

        self.data_stats = ttk.Label(tab, text='', anchor='w', padding=(8, 4))
        self.data_stats.pack(fill='x')

    def choose_data_file(self):
        path = filedialog.askopenfilename(
            title='Выберите CSV-файл с данными',
            filetypes=[('CSV-файлы', '*.csv'), ('Все файлы', '*.*')],
        )
        if path:
            self.load_data(Path(path))

    def load_data(self, path, silent=False):
        try:
            df = data_loader.load_dataset(path)
        except Exception as exc:
            if not silent:
                messagebox.showerror('Ошибка', f'Не удалось загрузить датасет:\n{exc}')
            return
        self.dataset = df
        self.table.delete(*self.table.get_children())
        for _, row in df.head(200).iterrows():
            self.table.insert('', 'end', values=[row[c] if c in df.columns else '' for c in data_loader.COLUMN_RU])
        n_countries = df['Area'].nunique()
        n_crops = df['Item'].nunique()
        years = f"{int(df['Year'].min())}–{int(df['Year'].max())}"
        mean_yield = df[data_loader.TARGET].mean()
        self.data_info.config(text=f'Файл: {Path(path).name}')
        self.data_stats.config(
            text=(f'Записей: {len(df)}    Стран: {n_countries}    Культур: {n_crops}    '
                  f'Годы: {years}    Средняя урожайность: {mean_yield:.2f} т/га    '
                  f'Источник: FAO + World Bank')
        )
        self.fill_predict_combos()
        self.status_text.set(f'Датасет загружен: {len(df)} записей')

    # ---------- Вкладка «Обучение» ----------
    def _build_train_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text='  Обучение  ')

        controls = ttk.LabelFrame(tab, text='Обучение модели', padding=8)
        controls.pack(side='left', fill='y', padx=8, pady=8)

        ttk.Label(controls, text='Модель: случайный лес', font=('Segoe UI', 11, 'bold')).grid(row=0, column=0, sticky='w', pady=(0, 2))
        ttk.Label(controls, text='ансамбль из 300 деревьев решений').grid(row=1, column=0, sticky='w', pady=(0, 4))
        ttk.Label(controls, text='Разбиение данных по годам:').grid(row=2, column=0, sticky='w', pady=(6, 0))
        ttk.Label(controls, text='обучение 1990–2010, проверка 2011–2013').grid(row=3, column=0, sticky='w')

        self.train_btn = ttk.Button(controls, text='Обучить модель', command=self.start_training)
        self.train_btn.grid(row=4, column=0, sticky='we', pady=(12, 4))
        self.progress = ttk.Progressbar(controls, mode='indeterminate')
        self.progress.grid(row=5, column=0, sticky='we')

        metrics_frame = ttk.LabelFrame(controls, text='Метрики качества (тестовая выборка)', padding=8)
        metrics_frame.grid(row=6, column=0, sticky='we', pady=(12, 4))
        self.metric_labels = {}
        for i, name in enumerate(['R² (коэффициент детерминации)', 'MAE — средняя ошибка, т/га',
                                  'RMSE, т/га', 'MAPE, %']):
            ttk.Label(metrics_frame, text=name).grid(row=i, column=0, sticky='w')
            self.metric_labels[name] = ttk.Label(metrics_frame, text='—', font=('Segoe UI', 11, 'bold'))
            self.metric_labels[name].grid(row=i, column=1, sticky='e', padx=(16, 0))
        self.metric_labels['Размеры выборок'] = ttk.Label(controls, text='')
        self.metric_labels['Размеры выборок'].grid(row=7, column=0, sticky='w', pady=(6, 4))

        io_frame = ttk.Frame(controls)
        io_frame.grid(row=8, column=0, sticky='we', pady=(8, 0))
        ttk.Button(io_frame, text='Сохранить модель…', command=self.save_model_dialog).pack(fill='x', pady=2)
        ttk.Button(io_frame, text='Загрузить модель…', command=self.load_model_dialog).pack(fill='x', pady=2)

        self.figure = Figure(figsize=(9.5, 5.6), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=tab)
        self.canvas.get_tk_widget().pack(side='right', fill='both', expand=True, padx=(0, 8), pady=8)

    def start_training(self):
        if self.dataset is None:
            messagebox.showwarning('Нет данных', 'Сначала загрузите датасет на вкладке «Данные».')
            return
        self.train_btn.config(state='disabled')
        self.progress.start(12)
        self.status_text.set('Идёт обучение модели…')
        self.train_result = None
        self.train_thread = threading.Thread(target=self._train_worker, daemon=True)
        self.train_thread.start()
        self.root.after(120, self._check_train_done)

    def _train_worker(self):
        try:
            self.train_result = ml_model.train_and_evaluate(self.dataset)
        except Exception as exc:
            self.train_result = ('error', str(exc))

    def _check_train_done(self):
        if self.train_thread.is_alive():
            self.root.after(120, self._check_train_done)
            return
        self.progress.stop()
        self.train_btn.config(state='normal')
        if isinstance(self.train_result, tuple) and self.train_result[0] == 'error':
            messagebox.showerror('Ошибка обучения', self.train_result[1])
            self.status_text.set('Обучение завершилось с ошибкой')
            return
        result = self.train_result
        self.pipeline = result['pipeline']
        self.model_mae = result['metrics']['MAE']
        m = result['metrics']
        self.metric_labels['R² (коэффициент детерминации)'].config(text=f"{m['R2']:.4f}")
        self.metric_labels['MAE — средняя ошибка, т/га'].config(text=f"{m['MAE']:.3f}")
        self.metric_labels['RMSE, т/га'].config(text=f"{m['RMSE']:.3f}")
        self.metric_labels['MAPE, %'].config(text=f"{m['MAPE']:.1f}")
        self.metric_labels['Размеры выборок'].config(
            text=f"Обучающая: {result['train_n']} записей    Тестовая: {result['test_n']} записей")
        self.draw_charts(result)
        self.status_text.set(
            f"Обучение завершено: R² = {m['R2']:.3f}, MAE = {m['MAE']:.3f} т/га")

    def draw_charts(self, result):
        self.figure.clear()
        y_test = result['y_test']
        y_pred = result['y_pred']
        errors = y_pred - y_test

        ax1 = self.figure.add_subplot(131)
        ax1.scatter(y_test, y_pred, s=5, alpha=0.35, color='#2e7d32')
        lim = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        ax1.plot(lim, lim, '--', color='crimson', lw=1.5, label='Идеальный прогноз')
        ax1.set_xlabel('Фактическая урожайность, т/га')
        ax1.set_ylabel('Предсказанная, т/га')
        ax1.set_title('Факт vs прогноз')
        ax1.legend(fontsize=8)

        ax2 = self.figure.add_subplot(132)
        names = [item[0] for item in reversed(result['importance'])]
        values = [item[1] for item in reversed(result['importance'])]
        ax2.barh(names, values, color='#1565c0')
        ax2.set_xlabel('Вклад признака')
        ax2.set_title('Важность признаков')

        ax3 = self.figure.add_subplot(133)
        ax3.hist(errors, bins=40, color='#6a1b9a', alpha=0.8)
        ax3.axvline(0, color='crimson', lw=1.2)
        ax3.set_xlabel('Ошибка, т/га')
        ax3.set_ylabel('Число записей')
        ax3.set_title('Распределение ошибок')

        self.figure.tight_layout()
        self.canvas.draw()

    def save_model_dialog(self):
        if self.pipeline is None:
            messagebox.showwarning('Нет модели', 'Сначала обучите модель.')
            return
        path = filedialog.asksaveasfilename(
            title='Сохранить модель',
            defaultextension='.joblib',
            initialfile='agroforecast_model.joblib',
            filetypes=[('Модель scikit-learn', '*.joblib')],
        )
        if path:
            ml_model.save_model(self.pipeline, path)
            self.status_text.set(f'Модель сохранена: {path}')

    def load_model_dialog(self):
        path = filedialog.askopenfilename(
            title='Загрузить модель',
            filetypes=[('Модель scikit-learn', '*.joblib'), ('Все файлы', '*.*')],
        )
        if not path:
            return
        try:
            self.pipeline = ml_model.load_model(path)
        except Exception as exc:
            messagebox.showerror('Ошибка', f'Не удалось загрузить модель:\n{exc}')
            return
        self.model_mae = None
        self.status_text.set(f'Модель загружена: {path}')

    # ---------- Вкладка «Прогноз» ----------
    def _build_predict_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text='  Прогноз  ')

        form = ttk.LabelFrame(tab, text='Агроклиматические параметры', padding=10)
        form.pack(fill='x', padx=10, pady=10)

        self.area_var = tk.StringVar()
        self.item_var = tk.StringVar()
        self.year_var = tk.StringVar(value='2027')
        self.rain_var = tk.StringVar()
        self.pest_var = tk.StringVar()
        self.temp_var = tk.StringVar()

        ttk.Label(form, text='Страна:').grid(row=0, column=0, sticky='w', pady=3)
        self.area_box = ttk.Combobox(form, textvariable=self.area_var, state='readonly', width=28)
        self.area_box.grid(row=0, column=1, sticky='w', pady=3, padx=(6, 20))
        ttk.Label(form, text='Культура:').grid(row=0, column=2, sticky='w')
        self.item_box = ttk.Combobox(form, textvariable=self.item_var, state='readonly', width=28)
        self.item_box.grid(row=0, column=3, sticky='w', pady=3, padx=(6, 20))
        ttk.Label(form, text='Год:').grid(row=0, column=4, sticky='w')
        ttk.Spinbox(form, textvariable=self.year_var, from_=1990, to=2035, width=8).grid(
            row=0, column=5, sticky='w', pady=3, padx=(6, 0))

        ttk.Label(form, text='Осадки, мм/год:').grid(row=1, column=0, sticky='w', pady=3)
        ttk.Entry(form, textvariable=self.rain_var, width=14).grid(row=1, column=1, sticky='w', pady=3, padx=(6, 20))
        ttk.Label(form, text='Пестициды, т:').grid(row=1, column=2, sticky='w')
        ttk.Entry(form, textvariable=self.pest_var, width=14).grid(row=1, column=3, sticky='w', pady=3, padx=(6, 20))
        ttk.Label(form, text='Средняя температура, °C:').grid(row=1, column=4, sticky='w')
        ttk.Entry(form, textvariable=self.temp_var, width=14).grid(row=1, column=5, sticky='w', pady=3, padx=(6, 0))

        self.area_box.bind('<<ComboboxSelected>>', self.update_medians)
        self.item_box.bind('<<ComboboxSelected>>', lambda e: None)

        self.predict_btn = ttk.Button(form, text='Предсказать урожайность', command=self.make_prediction)
        self.predict_btn.grid(row=2, column=0, columnspan=6, sticky='we', pady=(10, 0))

        result_frame = ttk.LabelFrame(tab, text='Результат прогноза', padding=12)
        result_frame.pack(fill='both', expand=True, padx=10, pady=(0, 10))
        self.result_label = ttk.Label(result_frame, text='—', style='Big.TLabel', anchor='center')
        self.result_label.pack(fill='both', expand=True)
        self.result_note = ttk.Label(result_frame, text='', anchor='center', wraplength=900)
        self.result_note.pack(fill='x')

    def fill_predict_combos(self):
        if self.dataset is None:
            return
        areas = sorted(self.dataset['Area'].unique().tolist())
        items = sorted(self.dataset['Item'].unique().tolist())
        self.area_box.config(values=areas)
        self.item_box.config(values=items)
        self.area_var.set('India' if 'India' in areas else areas[0])
        self.item_var.set('Wheat' if 'Wheat' in items else items[0])
        self.update_medians()

    def update_medians(self, event=None):
        if self.dataset is None:
            return
        area = self.area_var.get()
        sub = self.dataset[self.dataset['Area'] == area]
        if sub.empty:
            return
        self.rain_var.set(f"{sub['Rainfall_mm'].median():.0f}")
        self.pest_var.set(f"{sub['Pesticides_t'].median():.0f}")
        self.temp_var.set(f"{sub['Avg_temp'].median():.1f}")

    def make_prediction(self):
        if self.pipeline is None:
            messagebox.showwarning('Нет модели', 'Сначала обучите или загрузите модель на вкладке «Обучение».')
            return
        try:
            year = int(float(self.year_var.get()))
            rain = float(self.rain_var.get().replace(',', '.'))
            pest = float(self.pest_var.get().replace(',', '.'))
            temp = float(self.temp_var.get().replace(',', '.'))
        except ValueError:
            messagebox.showerror('Ошибка ввода', 'Проверьте числовые поля: год, осадки, пестициды, температура.')
            return
        inputs = {
            'Area': self.area_var.get(),
            'Item': self.item_var.get(),
            'Year': year,
            'Rainfall_mm': rain,
            'Pesticides_t': pest,
            'Avg_temp': temp,
        }
        try:
            value = ml_model.predict(self.pipeline, inputs)
        except Exception as exc:
            messagebox.showerror('Ошибка', f'Не удалось выполнить прогноз:\n{exc}')
            return
        self.result_label.config(text=f'≈ {value:.2f} т/га')
        note = (f'{inputs["Item"]}, {inputs["Area"]}, {year} г.  |  '
                f'осадки {rain:.0f} мм/год, пестициды {pest:.0f} т, температура {temp:.1f} °C')
        if self.model_mae is not None:
            note += f'  |  средняя ошибка модели ±{self.model_mae:.2f} т/га'
        self.result_note.config(text=note)
        self.status_text.set(f'Прогноз выполнен: {value:.2f} т/га')


def main():
    root = tk.Tk()
    AgroForecastApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
