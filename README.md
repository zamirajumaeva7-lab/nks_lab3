# ЛР3: Развертывание дообученной языковой модели
**Дисциплина:** Нейрокомпьютерные системы | **Вариант 13** (NLP: BoW и TF-IDF)

## Состав проекта
| Файл | Описание |
|------|----------|
| `LR3_variant13.ipynb` | Основной ноутбук (все шаги) |
| `api_server.py` | FastAPI веб-сервер |
| `static/index.html` | Веб-интерфейс чата |
| `requirements.txt` | Зависимости |

## Получение модели
Файлы весов не включены в репозиторий.
Базовая модель: `unsloth/gemma-2-2b-it-bnb-4bit`
LoRA-адаптер: `lora_adapter_gemma_variant_13_v2` (Google Drive)

## Быстрый старт
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python api_server.py
# Открыть: http://localhost:8000
```
