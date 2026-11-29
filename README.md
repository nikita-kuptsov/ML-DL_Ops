# Airbnb MLOps

Курсовой проект ML/DLOps на данных Inside Airbnb
Задача — предсказать цену объявления по расположению, характеристикам жилья и условиям аренды

## Структура проекта

- 01_read_data.ipynb — чтение CSV из S3 и переход к локальной копии при ошибке доступа или сети
- 01_training.ipynb — анализ данных, генерация признаков, подбор параметров LinearRegression, Random Forest и CatBoost через Hyperopt
- 02_pipeline.ipynb — объединение предобработки и выбранного леса в единый sklearn Pipeline, сохранение и загрузка модели
- model.pkl — артефакт, создаваемый при выполнении ноутбука
- data/train.csv — локальная копия исходного снимка данных
- train.py — обучение полного Pipeline из S3 с логами и сохранением модели
- Dockerfile.train — образ Python с зависимостями и скриптом обучения
- requirements.txt — версии зависимостей обучения
- api.py — загрузка Pipeline при старте и POST /predict
- requirements-api.txt — зависимости API
- Dockerfile.api — образ FastAPI-приложения
- compose.yaml — сервисы train и api, их порядок запуска и общий volume docker_volume_1
- .env.example — шаблон настроек S3 без ключей
- .dockerignore — исключения из контекста сборки образа

## Данные и доступ к S3

- Источник: Inside Airbnb, учебный набор объявлений Лондона
- Endpoint: https://storage.yandexcloud.net
- Bucket: mlops26-course-bucket
- Key: prepared/train.csv
- Целевая колонка: price, в первом обучающем ноутбуке переименована в target

Для чтения из S3 нужны выданные ключи доступа

В 01_read_data.ipynb и 01_training.ipynb пока используется локальный secretkeys.py с переменными KEY_ID и ACCESS_KEY — идентификатором и секретной частью ключа

В 02_pipeline.ipynb используются переменные окружения AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY
Если они не заданы, ноутбук предлагает ввести значения через скрытые поля
Необязательные переменные S3_BUCKET, S3_KEY и S3_ENDPOINT_URL позволяют заменить настройки хранилища

## Окружение и зависимости

Работаю в VS Code на macOS, ядро ноутбука — Python 3.11

Установка из терминала в выбранное окружение Python 3.11:

```bash
python3.11 -m pip install boto3 pandas numpy matplotlib scikit-learn catboost hyperopt ipykernel
```

## Порядок запуска

1. Открыть корень репозитория в VS Code и выбрать ядро Python 3.11 с установленными зависимостями
2. При необходимости выполнить 01_read_data.ipynb для проверки доступа и создания локальной копии CSV
3. Выполнить 01_training.ipynb сверху вниз для сравнения моделей
4. Выполнить 02_pipeline.ipynb сверху вниз для обучения и сохранения полного Pipeline

Обучающие ноутбуки читают данные из S3, предварительное ручное скачивание не требуется
В обоих используется SEED = 42 и разбиение train/valid/test в пропорции 60/20/20
Параметры моделей выбираются по validation, test используется для финальной оценки

Для запуска 02_pipeline.ipynb без сети нужна готовая копия data/train.csv
Перед ячейкой чтения данных можно выполнить:

```python
os.environ["MLOPS_USE_LOCAL_COPY"] = "1"
```

В сохранённых результатах 02_pipeline.ipynb использована локальная копия того же снимка

## Pipeline и model.pkl

Pipeline включает заполнение пропусков модами групп, генерацию семи новых признаков, ColumnTransformer и RandomForestRegressor
Статистики заполнения пропусков, масштабирование и кодирование категорий обучаются только на train
На вход predict() передаются исходные признаки объявления, без целевой колонки и без ручной предобработки

Результат на текущем разбиении: RMSE 766.00 на validation и 355.46 на test

После перезапуска ядра для загрузки model.pkl нужно выполнить импорты и определения классов GroupModeImputer и AddFeatures из 02_pipeline.ipynb
После этого можно выполнить ячейку загрузки и вызвать predict(), повторное обучение не требуется

Оба обучающих ноутбука записывают model.pkl
Для получения итогового артефакта с полной предобработкой последним нужно выполнить 02_pipeline.ipynb

## Docker Batch

Нужны установленный и запущенный Docker Desktop и Docker Compose
Команды выполняются из корня репозитория

1. Подготовить .env из существующего локального secretkeys.py

Если .env уже подготовлен, этот шаг можно пропустить
Для переноса значений из secretkeys.py выполнить на компьютере:

```bash
python3.11 - <<'PY'
from pathlib import Path
from secretkeys import KEY_ID, ACCESS_KEY

path = Path(".env")
text = path.read_text() if path.exists() else Path(".env.example").read_text()
values = {"AWS_ACCESS_KEY_ID": KEY_ID, "AWS_SECRET_ACCESS_KEY": ACCESS_KEY}
lines = [line for line in text.splitlines() if line.split("=", 1)[0].strip() not in values]
lines.extend(f"{name}={value}" for name, value in values.items())
path.touch(mode=0o600, exist_ok=True)
path.chmod(0o600)
path.write_text("\n".join(lines) + "\n")
print(".env подготовлен")
PY
```

Значения ключей не выводятся в терминал, остальные настройки существующего .env сохраняются
secretkeys.py в Docker-образ не копируется

2. При необходимости проверить настройки S3 в .env
   По умолчанию используются endpoint, bucket и key учебного хранилища
   Если secretkeys.py нет, можно создать .env по .env.example и заполнить ключи вручную
   Файл .env остаётся локально, его значения передаются контейнеру при запуске

3. Собрать образ и запустить обучение

```bash
docker compose up --build --exit-code-from train train
```

Образ содержит Python, зависимости из requirements.txt и train.py
Скрипт сам читает S3, удаляет дубли как в ноутбуке, делит данные 60/20/20 с SEED = 42 и обучает выбранный RandomForestRegressor
Предобработка обучается только на train
Готовая модель с компьютера и запуск Jupyter внутри контейнера не требуются

В терминале последовательно появятся сообщения:

```text
датасет прочитан: 5724 строк, 13 колонок
данные предобработаны: train=3426, valid=1142, test=1142, признаков после кодирования=...
старт обучения: RandomForestRegressor
качество RandomForestRegressor: RMSE valid=..., RMSE test=...
сохранена модель RandomForestRegressor: каталог=/dir_for_docker_volume_1, файл=model.pkl
```

После успешного сохранения контейнер завершается с кодом 0
На текущем снимке в Linux-контейнере получены RMSE 766.26 на validation и 356.34 на test
В macOS-ноутбуке значения немного отличаются: 766.00 и 355.46
Повторный запуск в том же контейнерном окружении с SEED = 42 воспроизводит результат
При ошибке доступа, чтения данных или обучения запуск завершается с ненулевым кодом

4. Проверить состояние контейнера, логи и файл

```bash
docker compose ps -a
docker compose logs train
docker compose run --rm --no-deps --entrypoint ls train -lh /dir_for_docker_volume_1/model.pkl
```

В compose.yaml volume docker_volume_1 подключён к /dir_for_docker_volume_1 внутри контейнера
Поэтому записанный туда model.pkl сохраняется после завершения контейнера
Физическое имя volume обычно состоит из имени Compose-проекта и суффикса _docker_volume_1

5. При необходимости скопировать модель на компьютер

```bash
docker compose cp train:/dir_for_docker_volume_1/model.pkl ./model_from_docker.pkl
```

Docker-артефакт содержит полный Pipeline и принимает исходные признаки с пропусками
Классы трансформеров доступны в модуле train, поэтому при загрузке такого pickle этот модуль должен быть доступен в Python
Импорт train не запускает обучение
Модель из volume не перезаписывает model.pkl в корне проекта

.env, secretkeys.py, локальные данные, ноутбуки и pickle-файлы исключены из контекста сборки
В Dockerfile и compose.yaml значения ключей не записываются

Сборка и полный контейнерный запуск проверены как с тестовым HTTP-источником, так и с настоящим учебным S3
Ключи для рабочего запуска импортированы из secretkeys.py в .env, контейнер завершился с кодом 0 и сохранил модель в volume

## Docker API

Запуск обучения и API одной командой:

```bash
docker compose up --build
```

Сначала train читает S3, обучает Pipeline, записывает model.pkl и завершается с кодом 0
После этого Compose запускает api благодаря depends_on с condition: service_completed_successfully
API подключает тот же docker_volume_1 к /dir_for_docker_volume_1 только для чтения

При старте API один раз загружает готовый Pipeline и пишет в лог сообщение «Pipeline загружен из /dir_for_docker_volume_1/model.pkl»
Обучение и доступ к S3 при обработке запросов не выполняются, ключи передаются только в train
Если заменить файл модели в volume, для загрузки новой версии нужно перезапустить API

Для запросов открыть второй терминал из папки проекта
Или запустить сервисы в фоне:

```bash
docker compose up -d --build
docker compose ps -a
```

Ожидаем train со статусом Exited (0) и api со статусом Up
Флаг --exit-code-from train применяется только к отдельному запуску train, для общего запуска его не используем

Swagger UI: http://localhost:8000/docs

### Пример запроса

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

Ответ — JSON с числовым полем prediction, предсказанной ценой в исходной шкале
Для приведённого запроса на текущей модели получен ответ:

```json
{
  "prediction": 282.9588499999997
}
```

price, listing_id, snapshot_date и сгенерированные фичи в запросе не нужны
bathrooms, bedrooms, beds и minimum_nights можно пропустить или передать как null, Pipeline заполнит их по статистикам train
Обязательны координаты, вместимость и три непустых категориальных признака

Некорректный запрос, например accommodates: 0, возвращает HTTP 422 с описанием ошибки
Логи API:

```bash
docker compose logs api
```

Проверены полный запуск из настоящего S3, ответы 200 на корректные запросы и пропуски, ошибки 422 и запрет старта API при неуспешном обучении

Остановить и удалить контейнеры, сохранив volume с моделью:

```bash
docker compose down
```


## Git

Данные, secretkeys.py, .env, окружение и служебные файлы ноутбуков остаются локально и исключены через .gitignore
model.pkl создаётся при запуске и не обязателен для хранения в Git
