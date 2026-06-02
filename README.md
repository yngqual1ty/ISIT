# SignatureGuard

SignatureGuard — учебный проект по автоматизированной проверке подлинности подписи на изображении документа. Модель решает бинарную задачу `genuine` vs `forged` и показывает, как можно построить базовый pipeline для первичной проверки подписей в электронном документообороте.

Проект включает полный цикл работы: подготовку датасета, обучение, сохранение лучшего чекпоинта, одиночный инференс, веб-интерфейс на Gradio и HTTP API на FastAPI. Это не судебно-криминалистическая экспертиза, а прикладная ML-демонстрация, которую можно использовать как основу для дальнейшего развития в сторону Siamese/metric learning.

## Что умеет проект

- Обучает модель на изображениях подписей в режиме transfer learning.
- Поддерживает `EfficientNet-B0`, `ResNet18` и `MobileNetV3-Small`.
- Работает с папками классов, `train/val/test`, CSV/TSV-разметкой и структурой Kaggle-датасета `real/fake`.
- Сохраняет лучший чекпоинт и список классов.
- Запускает предсказание по одному изображению из CLI.
- Поднимает Gradio-интерфейс для проверки подписи в браузере.
- Отдаёт предсказания через FastAPI endpoint.

## Стек

- Python 3.10+
- PyTorch
- Torchvision
- Pillow
- Gradio
- FastAPI
- Uvicorn

## Структура проекта

```text
SignatureGuard/
  data/
    raw/               # исходный датасет
  models/
    best.pt            # лучший чекпоинт после обучения
    classes.json       # порядок классов для инференса
  runs/
    metrics.json       # история обучения и итоговые метрики
  src/
    api.py             # FastAPI API
    app.py             # Gradio UI
    config.py          # общие пути и параметры
    data.py            # загрузка датасета
    model.py           # создание, сохранение и загрузка модели
    predict.py         # CLI-инференс
    train.py           # обучение
  requirements.txt
  README.md
```

## Какой датасет нужен

Проще всего использовать структуру ImageFolder, где у каждого класса есть своя папка:

```text
data/raw/
  genuine/
    img1.jpg
    img2.jpg
  forged/
    img1.jpg
```

Также поддерживается типичная структура Kaggle-датасета с подписями:

```text
data/raw/
  data/
    real/
    fake/
  assignments_07-02-2022.tsv
```

Если у вас уже есть `train/val/test`, можно положить данные сразу в такое дерево:

```text
data/raw/
  train/
    genuine/
    forged/
  val/
    genuine/
    forged/
  test/
    genuine/
    forged/
```

CSV/TSV-режим поддерживается только если в таблице есть колонки `filename` и `label`.

## Как скачать данные

Для Kaggle-датасета используйте Python-вариант CLI, чтобы не зависеть от наличия отдельной команды в PATH:

```powershell
python -m kaggle datasets download -d tienen/handwritten-signature-verification -p data/raw
```

После распаковки проверьте, что внутри есть `data/raw/data/real` и `data/raw/data/fake`, либо обычные папки классов.

## Установка

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Если PyTorch не ставится обычным способом, установите его по инструкции с официального сайта PyTorch под вашу платформу и CPU/CUDA.

## Проверка работоспособности

Перед запуском убедитесь, что в корне проекта есть либо обученные артефакты `models/best.pt` и `models/classes.json`, либо вы готовы сначала обучить модель.

### 1. Обучение

```powershell
python -m src.train --data-root data/raw --output-dir models --epochs 12 --batch-size 16
```

Команда сохранит лучший чекпоинт в `models/best.pt`, список классов в `models/classes.json` и историю в `runs/metrics.json`.

### 2. Проверка одного изображения

```powershell
python -m src.predict --image path\to\signature.jpg --checkpoint models\best.pt
```

### 3. Gradio-интерфейс

```powershell
python -m src.app
```

### 4. HTTP API

```powershell
uvicorn src.api:app --reload
```

Эндпоинт `POST /predict` принимает изображение и возвращает top-5 предсказаний с confidence.

## Что загружать на GitHub

Для учебной защиты лучше разделить исходники и обученные артефакты.

- В GitHub заливать код, `README.md`, `requirements.txt` и, при необходимости, пример структуры датасета.
- Обученные веса и метаданные лучше держать отдельно в архиве или GitHub Release, а не хранить в обычном git-репозитории.

Рекомендуемая схема для проверки:

1. Скачать репозиторий.
2. Распаковать архив с артефактами в корень проекта так, чтобы появился `models/best.pt`.
3. Запустить `python -m src.predict ...`, `python -m src.app` или `uvicorn src.api:app --reload`.


## Что происходит внутри

- Модель обучается как бинарный классификатор на изображениях подписей.
- На этапе инференса возвращается наиболее вероятный класс и confidence.
- Если понадобится более строгая верификация по паре "эталонная подпись + проверяемая подпись", проект можно расширить до Siamese-сети.

## Краткий сценарий запуска

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.train --data-root data/raw --output-dir models --epochs 12 --batch-size 16
python -m src.predict --image path\to\signature.jpg --checkpoint models\best.pt
```
