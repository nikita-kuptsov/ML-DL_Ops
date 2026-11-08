# Airbnb MLOps

Курсовой проект ML/DLOps
Данные : Inside Airbnb
Задача семинара : чтение CSV из S3

## pip-команды

Для установки из ячейки ноутбука:

```python
%pip install boto3 pandas ipykernel
```

## Источник данных

- S3 endpoint: https://storage.yandexcloud.net
- Bucket: `mlops26-course-bucket`
- Key: `prepared/train.csv`
- Локальная копия: `data/train.csv`

## Среда открытия ноутбука

VS Code на macOS, ядро ноутбука — Python 3.11