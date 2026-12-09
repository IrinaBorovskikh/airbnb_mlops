# Прогноз цены жилья Airbnb

Проект решает задачу регрессии: по характеристикам объявления Airbnb модель
Ridge предсказывает цену `price`. Данные читаются напрямую из S3 с помощью `boto3`.

## Данные и доступ к S3

- Файл данных: `s3://mlops26-course-bucket/prepared/train.csv`
- Endpoint: `https://storage.yandexcloud.net`
- Для запуска нужен ключ с правом чтения этого файла.

Создайте в корне проекта файл `.env` со своими ключами:

```dotenv
AWS_ACCESS_KEY_ID=ваш_идентификатор_ключа
AWS_SECRET_ACCESS_KEY=ваш_секретный_ключ
```

Файл `.env` добавлен в `.gitignore`.

## Запуск

Из корня проекта активируйте Python-окружение с Jupyter и выполните:

```bash
python -m pip install -r requirements.txt
set -a
source .env
set +a
jupyter notebook
```

Откройте нужный ноутбук и выполните все ячейки сверху вниз.

| Ноутбук | Что делает |
|---|---|
| `01_training.ipynb` | Читает данные из S3, готовит признаки, обучает Ridge и выводит MAE, RMSE и R² на тестовой выборке. |
| `02_pipeline.ipynb` | Объединяет предобработку и Ridge в sklearn Pipeline, подбирает `alpha`, сохраняет `model.pkl` и проверяет прогнозы после загрузки. |

## Обучение в Docker

Из корня проекта с заполненным файлом `.env` выполните:

```bash
docker compose up --build train
docker compose ps -a
docker compose run --rm --no-deps train ls -lh /artifacts/model.pkl
```

Compose читает ключи из `.env`. Адрес хранилища, бакет и ключ объекта по умолчанию
соответствуют данным курса. Их можно изменить через `S3_ENDPOINT_URL`, `S3_BUCKET`
и `S3_KEY` в том же файле.

Сервис `train` обучает Ridge с выбранным в ноутбуке `alpha=100`, печатает метрики
и завершает работу с кодом 0. Файл `/artifacts/model.pkl` сохраняется в томе `model-data`.

## Запуск API и прогноз цены

Из корня проекта с заполненным файлом `.env` запустите:

```bash
docker compose up --build -d
docker compose ps -a
```

После завершения обучения у сервиса `train` появится статус `Exited (0)`, а у `api` — `Up`.
Отправьте признаки одного объявления:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"latitude":52.37,"longitude":4.90,"accommodates":2,"bathrooms":1,"bedrooms":1,"beds":1,"minimum_nights":2,"neighbourhood_cleansed":"Centrum-West","property_type":"Entire rental unit","room_type":"Entire home/apt"}'
```

Пример ответа:

```json
{"predicted_price":403.9014026574836}
```

Запрос также можно выполнить через [Swagger UI](http://127.0.0.1:8000/docs).

## Тестирование

Из корня проекта выполните:

```bash
python -m pip install -r requirements-test.txt
pytest
```

Тесты используют небольшую таблицу в памяти и временный файл модели.

## Сравнение прогнозов в Streamlit

Из корня проекта выполните:

```bash
python -m pip install -r requirements-streamlit.txt
streamlit run streamlit_app.py
```

Загрузите базовый и новый CSV со столбцом `predicted_price`. Для учебной проверки
можно разделить тестовые прогнозы из последней ячейки `02_pipeline.ipynb` на две части:

```python
prices = pd.DataFrame({"predicted_price": loaded_predictions})
middle = len(prices) // 2
prices.iloc[:middle].to_csv("baseline.csv", index=False)
prices.iloc[middle:].to_csv("new.csv", index=False)
```

Это две части одной тестовой выборки. Для сравнения периодов используйте прогнозы
одной модели на данных за соответствующие периоды.
