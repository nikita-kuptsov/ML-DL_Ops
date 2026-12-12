# Airbnb MLOps

Регрессия цены объявления Inside Airbnb для Лондона. Проект ДЗ1 включает исследовательский ноутбук, полный sklearn Pipeline, контейнер обучения и FastAPI с общим Docker volume.

## Источник данных

- Endpoint: `https://storage.yandexcloud.net`
- Bucket: `mlops26-course-bucket`
- Key: **`prepared/listings.csv`**
- Целевая колонка: `price`; в исследовательском ноутбуке она называется `target`.

В текущей выгрузке `prepared/listings.csv` 20 151 строка и 13 колонок. Данные содержат три снимка: 2026-03-21, 2026-06-19 и 2026-09-17.

Подготовка соответствует новой версии `01_training.ipynb`:

1. Удаляем 960 полных дублей: остаётся 19 191 строка.
2. Проверяем уникальность пары `listing_id + snapshot_date` после удаления полных дублей.
3. Для каждого `listing_id` оставляем последний снимок: 8 986 объявлений.
4. Назначаем группу по дате, исключаем ID и дату из признаков.
5. Удаляем 20 совпадений всех оставшихся полей, включая цену и группу: 8 966 строк. Одинаковые признаки с разной ценой не удаляем.

| Группа | Последний снимок | Строк после подготовки |
|---|---|---:|
| train | 2026-09-17 | 6 607 |
| valid | 2026-06-19 | 1 454 |
| test | 2026-03-21 | 905 |

Это выбранные отложенные группы объявлений, **не проверка прогноза на будущую дату**: train позже valid и test. Один listing_id не попадает в разные части. Новый неизвестный снимок или конфликтующие записи одной пары ID/дата приводят к явной ошибке подготовки.

## Структура

| Файл | Назначение |
|---|---|
| `01_read_data.ipynb` | Чтение S3, обработка ошибок и актуальная локальная копия |
| `01_training.ipynb` | EDA, признаки, Hyperopt, сравнение LinearRegression / RandomForest / CatBoost |
| `02_pipeline.ipynb` | Полный Pipeline, оценка, сохранение и обратная загрузка |
| 03_mlflow.ipynb | Два эксперимента MLflow, параметры, метрики, модели и сравнение запусков |
| `train.py` | Общие `load_data`, `prepare_data`, `split_data`, трансформеры, `make_pipeline` и контейнерный entrypoint |
| `api.py` | Загрузка полного Pipeline при старте и `POST /predict` |
| `requirements.txt` | Версии зависимостей Pipeline и контейнерного обучения |
| `requirements-api.txt` | Зависимости FastAPI и общие зависимости модели |
| requirements-mlflow.txt | Зависимости общих функций и MLflow |
| requirements-test.txt | pytest, httpx и зависимости API/Pipeline |
| tests/, pytest.ini | Локальные тесты и настройки их запуска |
| .github/workflows/tests.yml | Автоматический запуск pytest при push и pull_request |
| `Dockerfile.train`, `Dockerfile.api` | Два отдельных образа |
| `compose.yaml` | train → api, общий `docker_volume_1` |
| `.env.example` | Шаблон переменных без значений ключей доступа |
| `.gitignore`, `.dockerignore` | Исключения для секретов, локальных данных и генерируемых файлов |

`01_training.ipynb` сохраняет исследовательскую модель в `model.pkl`: она ожидает уже подготовленные 17 признаков. При последующем выполнении `02_pipeline.ipynb` этот же файл перезаписывается полным Pipeline для исходных данных. `train.py` также сохраняет полный Pipeline в `model.pkl`; для API нужен результат этого этапа.

## Окружение

Используется Python 3.11. Из корня репозитория:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-api.txt
python -m pip install matplotlib==3.11.2 catboost==1.2.10 hyperopt==0.3.0 ipykernel==7.4.0
python -m ipykernel install --user --name airbnb-mlops --display-name "Airbnb MLOps"
```

В VS Code выберите ядро `Airbnb MLOps` и откройте ноутбуки из корня проекта.

## S3 и переменные окружения

Нужны `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`. Они читаются только из окружения процесса; в коде и ячейках нет реальных значений. `secretkeys.py` больше не импортируется.

Необязательные настройки:

| Переменная | Значение по умолчанию |
|---|---|
| `S3_ENDPOINT_URL` | `https://storage.yandexcloud.net` |
| `S3_BUCKET` | `mlops26-course-bucket` |
| `S3_KEY` | `prepared/listings.csv` |
| `MLOPS_USE_LOCAL_COPY` | `0` — обычное чтение S3 |
| `LOCAL_DATA_PATH` | `data/train.csv`, для `load_data` при явном локальном режиме |
| `MODEL_DIR` | `/dir_for_docker_volume_1`, для `train.py` и API |

Для Docker скопируйте `.env.example` в `.env`, заполните ключи локально и укажите `S3_KEY=prepared/listings.csv`. Настройки существующего `.env` имеют приоритет над значениями по умолчанию. Содержимое `.env` не публикуется в Git и не копируется в Docker-образы.

Ноутбуки получают окружение своего ядра. Для запуска из терминала с локальным `.env` можно заранее экспортировать его настройки:

```bash
set -a
source .env
set +a
```

Не печатайте значения ключей и не вставляйте их в ноутбук. Файл `.env` не требуется хранить в репозитории.

## Ноутбуки

1. `01_read_data.ipynb`: проверить S3 и сохранить `data/train.csv` для того же `prepared/listings.csv`.
2. `01_training.ipynb`: выполнить сверху вниз для подготовки данных и сравнения моделей.
3. `02_pipeline.ipynb`: выполнить сверху вниз для обучения полного Pipeline и сохранения `model.pkl`.

Ручное скачивание CSV не обязательно: обычный режим обоих обучающих ноутбуков читает S3 через boto3. Для `01_training.ipynb` и `02_pipeline.ipynb` предусмотрен явный режим без сети; перед запуском ячеек установите:

```python
import os
os.environ["MLOPS_USE_LOCAL_COPY"] = "1"
```

В сохранённых проверочных прогонах обучающих ноутбуков использована актуальная локальная копия: 20 151 строка, все три даты. Не подменяйте её старой копией на 5 724 строки: в ней нет всех групп train/valid/test.

После запуска ключи и локальная копия не нужны для загрузки готовой модели:

```python
import pickle
import pandas as pd

with open("model.pkl", "rb") as file:
    pipeline = pickle.load(file)

prediction = pipeline.predict(pd.DataFrame([{
    "latitude": 51.5074,
    "longitude": -0.1278,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
}]))
```

При загрузке должны быть доступны `train.py` и установленные зависимости. Пользовательские классы принадлежат модулю `train`; выполнять их определения из ноутбука и повторять обучение не требуется.

## Модель и качество

Полный Pipeline: `GroupModeImputer → AddFeatures → ColumnTransformer → RandomForestRegressor`.

- Моды заполнения пропусков, StandardScaler и OneHotEncoder обучаются только на train.
- Семь дополнительных признаков: расстояние до центра, три отношения к числу гостей, флаги студии и целого жилья, `log1p(minimum_nights)`.
- Лес: `n_estimators=200`, `max_depth=None`, `min_samples_leaf=8`, `max_features=0.7`, `random_state=42`, `n_jobs=1`.
- Таргет выбранного леса остаётся в исходной шкале. Hyperopt и выбор модели используют validation, не test.

| Модель в исследовательском ноутбуке | RMSE valid |
|---|---:|
| RandomForest | 266,0478 |
| LinearRegression | 267,3751 |
| CatBoost | 275,8014 |

Полный Pipeline воспроизводит исследовательский лес: **RMSE valid = 266,0478, test = 247,7047**. Проверено совпадение прогнозов до и после pickle, а также между `01_training.ipynb` и `02_pipeline.ipynb`.

В Linux-контейнере при тех же параметрах получено RMSE valid = 266,0319 и test = 247,6596. Небольшие численные различия относятся к разным платформам. Старые RMSE 766/355 рассчитаны на другой выгрузке и случайном разбиении, поэтому не являются прямым сравнением качества моделей на одной выборке.

## Docker Batch

Нужны запущенный Docker и Compose. Из корня проекта с подготовленным `.env`:

```bash
docker compose up --build --exit-code-from train train
```

Чтобы явно указать используемый объект S3:

```bash
S3_KEY=prepared/listings.csv docker compose up --build --exit-code-from train train
```

Контейнер читает S3, применяет общую подготовку и фиксированный сплит, обучает выбранный Pipeline, оценивает valid/test и записывает `/dir_for_docker_volume_1/model.pkl`. В логах видны источник, размеры частей, старт обучения, RMSE и путь артефакта. При ошибке процесс завершается с ненулевым кодом.

Проверка:

```bash
docker compose ps -a
docker compose logs train
docker compose run --rm --no-deps --entrypoint ls train -lh /dir_for_docker_volume_1/model.pkl
```

Модель хранится в `docker_volume_1` и сохраняется после завершения train. По желанию скопируйте её на компьютер:

```bash
docker compose cp train:/dir_for_docker_volume_1/model.pkl ./model.pkl
```

## Docker API

```bash
docker compose up --build
```

Compose сначала запускает train и дожидается кода 0. Затем api загружает полный Pipeline из того же volume, подключённого только для чтения. Обучение и обращение к S3 в `POST /predict` не выполняются, ключи передаются только train. Для загрузки обновлённого файла модели API нужно перезапустить.

Swagger UI: http://localhost:8000/docs

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "latitude": 51.5074,
    "longitude": -0.1278,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

В проверенном Linux-контейнере ответ:

```json
{"prediction": 369.3251479810944}
```

В запросе нужны десять исходных признаков; ID, дата, `group`, `price` и сгенерированные признаки не передаются. `bathrooms`, `bedrooms`, `beds`, `minimum_nights` можно пропустить или передать как `null`: Pipeline заполнит их по train. Координаты, вместимость и три непустых категориальных поля обязательны. Некорректный запрос, например `accommodates: 0` или лишняя `group`, возвращает 422.

## MLflow — ДЗ2, часть 1

03_mlflow.ipynb переиспользует загрузку, подготовку, разбиение и Pipeline из train.py
Два запуска отличаются параметрами леса, данные и SEED = 42 одинаковые
Для каждого сохраняются гиперпараметры, RMSE/MAE на valid и test и полный обученный Pipeline

Установка в окружение выбранного ядра Python 3.11:

```bash
python3.11 -m pip install -r requirements-mlflow.txt
```

Открыть 03_mlflow.ipynb из корня проекта и выполнить Restart Kernel → Run All
Обычный режим использует S3 и переменные окружения, как остальные ноутбуки
Для работы без сети перед чтением данных включить локальную копию:

```python
os.environ["MLOPS_USE_LOCAL_COPY"] = "1"
```

Копия data/train.csv должна содержать актуальные 20 151 строку и все три снимка
В сохранённом проверочном прогоне использована эта локальная копия

Ожидаемый результат:

- Два запуска со статусом FINISHED и разными max_depth/min_samples_leaf
- Таблица сравнения параметров и метрик, полученная через mlflow.search_runs()
- Для каждого запуска сохранён Pipeline с train.py и описанием зависимостей
- Загрузка модели запуска воспроизводит исходные предсказания без повторного fit()

На проверенной локальной копии получены результаты:

| Запуск | RMSE valid | MAE valid | RMSE test | MAE test |
|---|---:|---:|---:|---:|
| forest_baseline | 264.1982 | 92.0328 | 248.6164 | 95.2177 |
| forest_depth12_leaf4 | 273.3000 | 92.5445 | 256.4380 | 96.6209 |

По validation лучше базовый вариант, его артефакт использован для проверки загрузки
Проверены повторный Run All и загрузка модели в отдельном Python-процессе вне папки проекта

Метаданные хранятся в локальном mlflow.db, артефакты — в mlartifacts
Они исключены из Git, в репозитории сохраняется ноутбук с выполненными ячейками и таблицей сравнения
При повторном Run All история пополняется, таблица показывает только два новых запуска текущего выполнения
Если выбираем вариант модели, сравниваем RMSE на valid, test не используем для подбора параметров

## Тестирование — ДЗ2, часть 2

Тесты запускаются локально на небольших искусственных данных
Доступ к S3, .env, data/train.csv, готовый model.pkl, MLflow и Docker не нужны

Из корня проекта в окружении Python 3.11:

```bash
python -m pip install -r requirements-test.txt
pytest
```

Подробный вывод или запуск отдельной части:

```bash
pytest -v
pytest tests/test_api.py -v
```

| Файл | Проверки |
|---|---|
| tests/conftest.py | Общие искусственные данные, Pipeline с 5 деревьями, временная модель для API и изоляция внешних сервисов |
| tests/test_data.py | Чтение mock S3 и временного CSV, дубли, последний снимок, корректность данных и разбиение |
| tests/test_pipeline.py | Моды только по train, новые признаки, пропуски, неизвестные категории и количество предсказаний |
| tests/test_serialization.py | Сохранение и загрузка полного Pipeline с совпадением предсказаний |
| tests/test_api.py | POST /predict через TestClient, ошибки 422, загрузка модели один раз без обучения и проверка артефакта |

S3 подменяется mock-объектом, случайный вызов настоящего boto3-клиента прерывает тест
Для API используется FastAPI TestClient внутри процесса Python, сервер на порту 8000 не требуется
Временные CSV и pickle создаются средствами pytest, рабочие данные и модель не изменяются
Лес обучается на 12 строках с 5 деревьями и SEED = 42

pytest.ini задаёт папку tests и импорт модулей из корня проекта
Ожидаемый результат — все проверки PASSED и код завершения 0

Текущий набор содержит 35 проверок
Проверены обычный запуск и отдельная чистая копия с новым окружением без .env, secretkeys.py, датасета, model.pkl и MLflow: 35 passed

## CI — GitHub Actions, ДЗ2, часть 3

Workflow .github/workflows/tests.yml автоматически запускается при push и pull_request
GitHub поднимает Ubuntu, получает код репозитория, устанавливает Python 3.11 и зависимости из requirements-test.txt, затем выполняет pytest
Кеш pip учитывает requirements.txt, requirements-api.txt и requirements-test.txt

CI использует те же 35 тестов из папки tests
Ключи S3, .env, локальный датасет, готовая модель, Docker и MLflow-сервер для этого не нужны

После коммита и push открыть вкладку Actions в репозитории и выбрать workflow Python tests
Успешный запуск отмечается зелёной галочкой, в шаге Run pytest ожидаем 35 passed
В Pull Request эта же проверка отображается в списке checks
Если установка зависимостей или тесты завершаются ошибкой, workflow становится красным, подробности видны в логах соответствующего шага

Локальная проверка использует ту же команду:

```bash
python -m pip install -r requirements-test.txt
pytest
```

Для выполнения пункта задания нужен успешный запуск на GitHub после отправки workflow в репозиторий
