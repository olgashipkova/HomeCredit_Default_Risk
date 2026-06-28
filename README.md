# Home Credit Default Risk: кредитный скоринг с интерпретируемостью

Учебный проект по AI/ML в финтехе: модель оценивает вероятность дефолта клиента (`TARGET = 1`) на данных соревнования [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk).

Проект не ставит целью победу в соревновании Kaggle. Основной фокус: воспроизводимый pipeline кредитного риска, понятная валидация, сравнение моделей, интерпретация признаков, анализ ошибок и демонстрация production-рисков.

## Состав проекта

| Файл | Назначение |
|---|---|
| `HomeCredit_Default_Risk_Project_Shipkova_Olga.ipynb` | Основной финальный ноутбук проекта для сдачи, запуска и проверки. |
| `HomeCredit_Default_Risk_Project_Kaggle.ipynb` | Вспомогательная чистая Kaggle-версия ноутбука для повторного запуска. |
| `requirements.txt` | Зафиксированные версии библиотек из Kaggle-среды. |
| `submission.csv` / `submission (2).csv` | Пример итогового файла для Kaggle submission. |
| `HomeCredit_project_plan.md` | Рабочий план и чек-лист проекта. |

Данные не включены в репозиторий из-за размера и правил Kaggle. Их нужно скачать или подключить отдельно.

## Данные

Источник данных:

- соревнование: [kaggle.com/c/home-credit-default-risk](https://www.kaggle.com/c/home-credit-default-risk)
- страница данных: [kaggle.com/competitions/home-credit-default-risk/data](https://www.kaggle.com/competitions/home-credit-default-risk/data)

В проекте используются:

| Таблица | Роль |
|---|---|
| `application_train.csv` | Основная обучающая выборка с `TARGET`. |
| `application_test.csv` | Данные для формирования Kaggle submission. |
| `bureau.csv` | История кредитов клиента в других финансовых организациях. |
| `previous_application.csv` | Предыдущие заявки клиента в Home Credit. |
| `installments_payments.csv` | История платежей по рассрочкам. |
| `POS_CASH_balance.csv` | История POS/CASH-кредитов, используется в компактном режиме. |
| `sample_submission.csv` | Шаблон Kaggle submission. |

`credit_card_balance.csv` по умолчанию выключен (`USE_CREDIT_CARD = False`), чтобы снизить нагрузку на память Kaggle.

## Быстрый запуск в Kaggle

Это рекомендуемый способ запуска, так как Kaggle уже содержит подходящую среду и удобно подключает данные.

1. Откройте [соревнование Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk).
2. Примите правила соревнования, если Kaggle попросит это сделать.
3. Создайте новый Notebook или загрузите `HomeCredit_Default_Risk_Project_Shipkova_Olga.ipynb`.
4. В правой панели Kaggle нажмите `Add data`.
5. Добавьте датасет соревнования `Home Credit Default Risk`.
6. Проверьте, что файлы доступны по пути вида:

```text
/kaggle/input/competitions/home-credit-default-risk/application_train.csv
```

7. Запустите `Run All`.

Ноутбук автоматически ищет данные в стандартных Kaggle-папках. Основной ожидаемый output:

```text
/kaggle/working/submission.csv
/kaggle/working/home_credit_best_params.pkl
```

Дополнительно можно создать `requirements.txt` в Kaggle outputs последней ячейкой:

```python
from pathlib import Path
import importlib.metadata as md

packages = [
    "numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "seaborn",
    "missingno", "lightgbm", "xgboost", "catboost", "optuna", "shap",
    "joblib", "tqdm",
]

lines = []
for package in packages:
    try:
        lines.append(f"{package}=={md.version(package)}")
    except md.PackageNotFoundError:
        lines.append(f"# {package} not installed")

path = Path("/kaggle/working/requirements.txt")
path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(path.read_text())
```

### Настройки Kaggle

GPU не обязателен. LightGBM и XGBoost в проекте хорошо работают на CPU. Если включить GPU, CatBoost попробует использовать его автоматически.

Если Kaggle сообщает о нехватке памяти, в начале ноутбука можно уменьшить нагрузку:

```python
USE_POS_CASH = False
RUN_CATBOOST = False
SHAP_SAMPLE_SIZE = 3000
```

## Запуск в Google Colab

1. Откройте Colab и загрузите ноутбук `HomeCredit_Default_Risk_Project_Shipkova_Olga.ipynb`.
2. Установите зависимости:

```python
!pip install -q -r requirements.txt
```

Если строгие версии из Kaggle не ставятся в текущей Colab-среде, можно установить основной набор библиотек без фиксации версий:

```python
!pip install -q pandas numpy scipy scikit-learn matplotlib seaborn missingno lightgbm xgboost catboost optuna shap joblib tqdm
```

3. Скачайте данные с Kaggle и распакуйте их в рабочую папку Colab, например:

```python
!pip install -q kaggle
!mkdir -p /content/home-credit-default-risk
!kaggle competitions download -c home-credit-default-risk -p /content/home-credit-default-risk
!unzip -q /content/home-credit-default-risk/home-credit-default-risk.zip -d /content/home-credit-default-risk
```

Для использования Kaggle API в Colab нужен файл `kaggle.json` из настроек аккаунта Kaggle. Его можно загрузить в Colab и выполнить:

```python
!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json
```

Ноутбук ищет CSV-файлы рекурсивно внутри текущей рабочей директории, поэтому папка `/content/home-credit-default-risk` подходит без дополнительной правки путей.

## Локальный запуск

Проверено как воспроизводимый notebook-based workflow. Для локального запуска нужен Python и Jupyter.

1. Склонируйте или скачайте репозиторий.
2. Создайте виртуальное окружение:

```bash
python -m venv .venv
```

3. Активируйте окружение.

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

4. Установите зависимости:

```bash
pip install -r requirements.txt
```

Если ваша локальная версия Python несовместима со строгими Kaggle-версиями, установите актуальные версии основных библиотек:

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn missingno lightgbm xgboost catboost optuna shap joblib tqdm jupyter
```

5. Скачайте данные через Kaggle API:

```bash
pip install kaggle
kaggle competitions download -c home-credit-default-risk -p data/home-credit-default-risk
unzip data/home-credit-default-risk/home-credit-default-risk.zip -d data/home-credit-default-risk
```

На Windows вместо `unzip` можно распаковать архив вручную в папку:

```text
data/home-credit-default-risk/
```

6. Запустите Jupyter:

```bash
jupyter lab
```

7. Откройте `HomeCredit_Default_Risk_Project_Shipkova_Olga.ipynb` и выполните все ячейки.

Ноутбук найдет данные, если CSV-файлы лежат внутри рабочей папки проекта, например:

```text
data/home-credit-default-risk/application_train.csv
data/home-credit-default-risk/application_test.csv
```

## Логика пайплайна

1. Загрузка данных и базовый EDA.
2. Обработка пропусков и аномалий, включая `DAYS_EMPLOYED = 365243`.
3. Feature engineering:
   - application-level ratios;
   - агрегаты по `bureau.csv`;
   - агрегаты по `previous_application.csv`;
   - платежные признаки из `installments_payments.csv`;
   - компактные признаки из `POS_CASH_balance.csv`;
   - count encoding;
   - grouped mean / difference features.
4. Стратифицированное разделение `train / validation / test`.
5. Обучение моделей:
   - Logistic Regression как baseline;
   - LightGBM как основная модель;
   - XGBoost как сильная альтернативная модель;
   - CatBoost как comparison/diversity модель;
   - простой weighted ensemble LightGBM + XGBoost.
6. Выбор лучшей модели по validation ROC-AUC.
7. Финальная оценка выбранной модели на hold-out test.
8. Интерпретация через feature importance и SHAP.
9. Анализ ошибок, threshold analysis, confusion matrix, calibration.
10. Simulated drift / stress test.
11. Создание `submission.csv`.

## Метрики и текущий результат

Главная ML-метрика: ROC-AUC, так как задача кредитного скоринга требует качественного ранжирования клиентов по риску.

Дополнительные метрики:

- PR-AUC для дисбаланса классов;
- Gini;
- Brier score и calibration curve;
- confusion matrix;
- F1 для выбранного threshold;
- top-decile lift;
- PSI / drift diagnostics.

По финальному запуску:

| Модель | Validation ROC-AUC |
|---|---:|
| Ensemble | 0.79188 |
| LightGBM | 0.79153 |
| XGBoost | 0.79118 |
| CatBoost | 0.78469 |
| Logistic Regression | 0.77467 |

Финальная hold-out test оценка выбранного ансамбля:

| Метрика | Значение |
|---|---:|
| ROC-AUC | 0.79214 |
| PR-AUC | 0.29377 |
| Gini | 0.58427 |
| Brier score | 0.06531 |

Kaggle submission для текущей версии:

| Score type | Score |
|---|---:|
| Public Score | 0.79109 |
| Private Score | 0.78916 |

## Воспроизводимость

В ноутбуке зафиксирован `RANDOM_STATE = 42`. Optuna использует seeded `TPESampler`, а найденные лучшие параметры могут сохраняться в:

```text
/kaggle/working/home_credit_best_params.pkl
```

Для полностью повторяемого финального запуска можно оставить:

```python
LOAD_SAVED_BEST_PARAMS = True
RUN_OPTUNA = False
```

Тогда ноутбук использует сохраненные параметры и не запускает новый подбор гиперпараметров.

## Возможные проблемы

| Проблема | Что сделать |
|---|---|
| Kaggle не видит данные | Проверить, что dataset добавлен через `Add data` и путь содержит `home-credit-default-risk`. |
| Не хватает памяти | Поставить `USE_POS_CASH = False`, `RUN_CATBOOST = False`, уменьшить `SHAP_SAMPLE_SIZE`. |
| Долго работает Optuna | Уменьшить `LGBM_TRIALS`, `XGBOOST_TRIALS` или поставить `RUN_OPTUNA = False`. |
| Ошибка установки строгих requirements локально | Использовать установку основных библиотек без фиксации версий. |

## Автор

Ольга Шипкова.

Проект выполнен в рамках курса по AI in Fintech, РЭШ.
