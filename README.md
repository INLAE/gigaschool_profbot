# GigaSchool - бот профориентации

Telegram-бот, который помогает выбрать профессию. Задает вопросы, проводит тест и дает 5 конкретных рекомендаций с планом обучения - курсами, вакансиями и PDF-отчетом.

Попробовать: **@gigaschool_bot**

---

## Что делает бот

Общается с пользователем в 5 этапах:

1. **Знакомство** - имя, возраст, статус (школьник / студент / работающий)
2. **О себе** - интересы, хобби, цели и чего хочется от работы
3. **Тест** - один из пяти психологических тестов (MBTI, Холланд, Шейн и др.)
4. **Профессии** - 5 рекомендаций именно под этого человека, не шаблонных
5. **Роудмап** - план обучения с реальными курсами, ссылками на вакансии и PDF-отчетом

---

## Как запустить

Нужны: [Docker](https://www.docker.com/products/docker-desktop/) и [Docker Compose](https://docs.docker.com/compose/).

**1. Скачать проект**
```bash
git clone git@github.com:INLAE/gigaschool_profbot.git
cd gigaschool_profbot
```

**2. Создать файл `.env`** (скопировать из примера и заполнить)
```bash
cp env.example .env
```

Открыть `.env` и вставить свои ключи:
```
TELEGRAM_BOT_TOKEN=токен_от_botfather
OPENAI_API_KEY=sk-...
LLM_PROVIDER=openai
```

**3. Запустить**
```bash
docker compose up -d
```

Бот запустится через 30-40 секунд. Написать `/start` в Telegram.

**Остановить:**
```bash
docker compose down
```

---

## Структура проекта

```
gigaschool_profbot/
- model/          # AI-логика: диалог, тесты, рекомендации
- tg-module/      # Telegram-бот
- repo/           # База данных (история диалогов)
- web_search/     # Поиск курсов и вакансий в интернете
- diagrams/       # Схемы архитектуры проекта
- data/           # Данные о профессиях и курсах
```

---

## Технологии

- **Python** + **FastAPI** - серверная часть
- **aiogram 3** - Telegram-бот
- **OpenAI / YandexGPT** - языковая модель
- **FAISS** - поиск по базе профессий
- **SearXNG + Tavily** - поиск курсов и вакансий в интернете
- **SQLite** - хранение диалогов
- **ReportLab** - генерация PDF
- **Docker Compose** - запуск всего одной командой

---

## Переменные окружения

| Переменная | Описание |
|---|---|
| `TELEGRAM_BOT_TOKEN` | Токен бота от @BotFather |
| `OPENAI_API_KEY` | Ключ OpenAI |
| `LLM_PROVIDER` | `openai` или `yandex` |
| `YANDEX_CLOUD_API_KEY` | Ключ Yandex Cloud (если используется) |
| `YANDEX_CLOUD_FOLDER` | ID папки Yandex Cloud |

---

## Просмотр диалогов пользователей

Все сообщения сохраняются в базу данных. Посмотреть можно через API:

```bash
# Список всех пользователей
curl http://localhost:8000/get_dialogs/

# Диалог конкретного пользователя
curl "http://localhost:8000/get_dialog/?user_id=123456789"
```
