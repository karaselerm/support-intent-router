# Локальный API Support Intent Router

Команды выполняются из корня проекта. Понадобятся Python 3.11–3.13, uv и
`data/raw/banking77/train.csv`. Если CSV уже скачан для EDA, шаг с curl можно пропустить.

```bash
uv sync --frozen
mkdir -p data/raw/banking77
curl -fsSL https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/train.csv -o data/raw/banking77/train.csv
uv run --frozen python -m hw_4.train
uv run --frozen python -m unittest hw_4.test_api
uv run --frozen uvicorn hw_4.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Обучение проверяет SHA-256 исходных данных и использует [разбиение](../hw_2/split_manifest.csv).
По умолчанию создаётся `artifacts/hw_4/m1.joblib`. Для запуска сервиса достаточно этого
файла и кода проекта. Загружайте только самостоятельно созданные файлы joblib.
После замены файла перезапустите процесс.

Откройте [страницу демонстрации](http://127.0.0.1:8000/) в браузере.
Первый пример обрабатывается при открытии. Выберите другой пример или введите
своё сообщение на английском и нажмите «Определить тему».

## Проверка из второго терминала

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/ready
curl -sS http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"text":"When will my card arrive?"}'
curl -sS http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"text":"I lost my card"}'
```

На стенде M1 первый запрос к `/predict` вернул следующий ответ.

```json
{
  "intent": "card_delivery_estimate",
  "score": 0.7553113462966347,
  "needs_review": false,
  "queue_id": "demo.card_delivery_estimate",
  "model_version": "m1-6f5a91c2cfe1",
  "policy_version": "demo-precision-95-v1",
  "mapping_version": "demo-banking77-v1"
}
```

Версия зависит от содержимого артефакта. Второй пример попадает в `manual_review`
даже при высоком score. Интерактивная схема API доступна на [localhost](http://127.0.0.1:8000/docs).

## Нагрузочный тест

При запущенном API выполните команду ниже. Для измерения RSS на macOS или Linux
добавьте `--pid N`, где N — номер процесса из строки Uvicorn `Started server process [N]`.
Без этого параметра поле памяти в отчёте будет равно `null`.

```bash
uv run --frozen python -m hw_4.load_test --port 8000 --seconds 60 --output artifacts/hw_4/run_m1.json
```

Для сравнения с B1 остановите сервер, затем выполните следующие команды.

```bash
uv run --frozen python -m hw_4.train --model b1
ROUTER_ARTIFACT=artifacts/hw_4/router.joblib uv run --frozen uvicorn hw_4.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Повторите тест с `--output artifacts/hw_4/run_b1.json` и новым PID.
[Методика и выводы](../docs/ml_system_design_doc.md#operations) ·
[Замеры M1](load_m1.json) · [Замеры B1](load_b1.json).
