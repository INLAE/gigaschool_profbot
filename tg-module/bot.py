"""
Telegram бот профориентации — tg-module/bot.py
"""
import asyncio
import logging
import re
from typing import Dict, Any, Optional

from aiogram import Bot, Dispatcher
from aiogram.filters import Command, CommandStart
from aiogram.types import (
    Message, CallbackQuery,
    ReplyKeyboardRemove, KeyboardButton, BufferedInputFile,
)
from aiogram.utils.keyboard import InlineKeyboardBuilder, ReplyKeyboardBuilder

from config import config
from llm_client import LLMClient, LLMResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ── Константы UX ──────────────────────────────────────────────────────────────

STAGE_ICONS = {1: "🎯", 2: "💬", 3: "🧪", 4: "⭐", 5: "🗺"}

# Подсказки как отвечать — показываются под прогресс-баром
STAGE_HINTS = {
    1: 'Отвечай коротко или развёрнуто · напиши "дальше" — следующий вопрос',
    2: '"следующий" — другой вопрос · "к тесту" или "достаточно" — перейти к тестированию',
}

# Периодические напоминания зачем мы знакомимся (каждые 3 вопроса)
PURPOSE_NOTES = [
    "🎯 На основе твоих ответов подберу профессии именно для тебя — не шаблонные, а под твой профиль",
    "⭐ Чем точнее ответы — тем точнее рекомендации. Я анализирую тебя, а не просто провожу опрос",
    "🧭 В конце получишь 5 профессий + роудмап обучения с реальными курсами и ссылками",
    "💡 Другие боты дают одинаковые советы всем. Я строю рекомендацию под твою конкретную ситуацию",
]

WELCOME_TEXT = (
    "Привет! Я — навигатор по профессиям 🧭\n\n"
    "Помогу разобраться, что тебе подходит, и составить план обучения.\n\n"
    "Нас ждут 5 этапов:\n"
    "🎯 Знакомство\n"
    "💬 О тебе — интересы и цели\n"
    "🧪 Тест — профориентационная диагностика\n"
    "⭐ Профессии — 5 вариантов специально для тебя\n"
    "🗺 Роудмап — план обучения с курсами\n\n"
    "Начнём! Первый вопрос уже готов 👇"
)

HELP_TEXT = (
    "Доступные команды:\n\n"
    "/start — начать или продолжить диалог\n"
    "/clean_history — сбросить историю и начать заново\n"
    "/help — эта справка\n\n"
    "Просто отвечай на вопросы — я веду тебя по этапам."
)

CLEAN_HISTORY_TEXT = (
    "История сброшена. Начнём сначала?\n"
    "Напиши /start чтобы запустить новый диалог."
)

NO_SESSION_TEXT = (
    "Привет! Напиши /start чтобы начать 🙂"
)


# ── Прогресс-бар ──────────────────────────────────────────────────────────────

def render_progress(progress: dict) -> str:
    """
    Рендерит блок прогресс-бара с подсказкой и периодическим напоминанием
    зачем бот знакомится с пользователем.

    Пример:
        🎯 Этап 1/5 · Кто ты?   ▰▰▰▱▱▱▱▱▱▱  вопрос 2/4
        💡 Отвечай коротко или развёрнуто · "дальше" — следующий вопрос
        🎯 На основе твоих ответов подберу профессии именно для тебя
    """
    stage = progress.get("stage", 1)
    stage_name = progress.get("stage_name", "")
    question = progress.get("question", 0)
    total = progress.get("total_questions", 0)

    icon = STAGE_ICONS.get(stage, "•")

    BAR_LEN = 10
    question = min(question, total) if total > 0 else question   # защита от 6/5
    if total > 0 and question > 0:
        filled = round(BAR_LEN * question / total)
        bar = "▰" * filled + "▱" * (BAR_LEN - filled)
        q_str = f"вопрос {question}/{total}"
    else:
        bar = "▱" * BAR_LEN
        q_str = ""

    progress_line = f"{icon} Этап {stage}/5 · {stage_name}   {bar}  {q_str}".rstrip()

    # Подсказка как отвечать (только на ранних этапах WHO и ABOUT)
    hint = STAGE_HINTS.get(stage, "")

    # Каждые 3 вопроса показываем зачем знакомимся (только на этапах 1 и 2)
    purpose = ""
    if stage <= 2 and question > 0 and question % 3 == 0:
        idx = (question // 3 - 1) % len(PURPOSE_NOTES)
        purpose = f"\n{PURPOSE_NOTES[idx]}"

    out = f"\n\n─────────────────────────\n{progress_line}"
    if hint:
        out += f"\n💡 {hint}"
    if purpose:
        out += purpose
    out += "\n─────────────────────────"
    return out


# ── Основной класс ────────────────────────────────────────────────────────────

class TelegramBot:
    def __init__(self):
        if not config.validate():
            raise ValueError("Некорректная конфигурация бота")

        self.bot = Bot(token=config.bot_token)
        self.dp = Dispatcher()
        self.user_sessions: Dict[int, Dict[str, Any]] = {}

        self._register_handlers()

        # Regex для очистки markdown-артефактов из ответов LLM
        self.cleanup_re = re.compile(r"#+\s|\*\*")
        self.link_re = re.compile(r"\[(.+?)\]\(.+?\)")  # [текст](url) → текст

    # ── Регистрация хендлеров ─────────────────────────────────────────────────

    def _register_handlers(self):
        @self.dp.message(CommandStart())
        async def start_handler(message: Message):
            await self._handle_start(message)

        @self.dp.message(Command("help"))
        async def help_handler(message: Message):
            await self._handle_help(message)

        @self.dp.message(Command("clean_history"))
        async def clean_handler(message: Message):
            await self._handle_clean_history(message)

        @self.dp.message()
        async def message_handler(message: Message):
            await self._handle_message(message)

        @self.dp.callback_query()
        async def callback_handler(callback_query: CallbackQuery):
            await self._handle_callback(callback_query)

    # ── Команды ───────────────────────────────────────────────────────────────

    async def _handle_start(self, message: Message):
        user_id = message.from_user.id
        self.user_sessions[user_id] = {"active": True, "message_count": 0}

        await self.bot.send_chat_action(user_id, "typing")
        await message.answer(WELCOME_TEXT)

        # Сразу вызываем LLM — бот задаёт первый вопрос не ожидая
        typing_task = asyncio.create_task(self._show_typing_indicator(user_id))
        try:
            async with LLMClient() as llm_client:
                llm_response = await llm_client.generate_start_message(user_id)
            await self._send_response_with_professions(message, llm_response)
        except Exception as e:
            logger.error(f"Ошибка при старте диалога: {e}")
            await message.answer("Готов начать! Напиши что-нибудь о себе.")
        finally:
            typing_task.cancel()

        logger.info(f"Пользователь {user_id} запустил бота")

    async def _handle_help(self, message: Message):
        await self.bot.send_chat_action(message.from_user.id, "typing")
        await message.answer(HELP_TEXT)

    async def _handle_clean_history(self, message: Message):
        user_id = message.from_user.id
        await self.bot.send_chat_action(user_id, "typing")

        async with LLMClient() as llm_client:
            await llm_client.clean_user_history(user_id)

        remove_keyboard = ReplyKeyboardRemove()
        if user_id in self.user_sessions:
            self.user_sessions[user_id].pop("testing_process", None)

        await message.answer(CLEAN_HISTORY_TEXT, reply_markup=remove_keyboard)
        logger.info(f"Пользователь {user_id} сбросил историю")

    # ── Основной обработчик сообщений ─────────────────────────────────────────

    async def _handle_message(self, message: Message):
        user_id = message.from_user.id
        user_message = message.text

        # Нет сессии — приглашаем начать
        if user_id not in self.user_sessions or not self.user_sessions[user_id].get("active"):
            await message.answer(NO_SESSION_TEXT)
            return

        # Тестирование: ждём ответа на вопрос теста
        session = self.user_sessions[user_id]
        testing = session.get("testing_process", {})
        if testing.get("enabled") and testing.get("awaiting_answer"):
            await self._process_test_answer(message)
            return

        # Тестирование: следующий вопрос
        if testing.get("enabled"):
            await self.run_test(message)

        session["message_count"] += 1
        typing_task = asyncio.create_task(self._show_typing_indicator(user_id))

        try:
            async with LLMClient() as llm_client:
                llm_response = await llm_client.generate_response(user_message, user_id)

            if llm_response.test_info:
                session["testing_process"] = {
                    "enabled": True,
                    "test_info": llm_response.test_info,
                    "answers": [],
                    "awaiting_answer": False,
                }
                await self.run_test(message)
            else:
                await self._send_response_with_professions(message, llm_response)
        except Exception as e:
            logger.error(f"Ошибка генерации ответа: {e}")
            await message.answer(
                "Что-то пошло не так. Попробуй ещё раз или напиши /clean_history"
            )
        finally:
            typing_task.cancel()

        logger.info(f"Ответ пользователю {user_id}, сообщение #{session['message_count']}")

    # ── Тестирование ──────────────────────────────────────────────────────────

    async def run_test(self, message: Message):
        user_id = message.from_user.id
        tp = self.user_sessions[user_id]["testing_process"]
        test_info = tp["test_info"]

        if "current_question_index" not in tp:
            tp["current_question_index"] = 0
            tp["answers"] = []
            tp["awaiting_answer"] = False
            await message.answer(
                "Спасибо! Сейчас проведём небольшой тест 🧪\n\n"
                + test_info["test_description"]
            )

        if tp["awaiting_answer"]:
            await self._process_test_answer(message)
            return

        idx = tp["current_question_index"]
        questions = test_info["test_questions"]

        if idx < len(questions):
            builder = ReplyKeyboardBuilder()
            for btn in test_info["test_bottoms"]:
                builder.button(text=btn)
            builder.row(KeyboardButton(text="🚫 Завершить тест"))

            # Прогресс теста в тексте вопроса
            total = len(questions)
            filled = round(10 * idx / total)
            bar = "▰" * filled + "▱" * (10 - filled)
            progress_line = f"\n\n🧪 Этап 3/5 · Тест   {bar}  вопрос {idx + 1}/{total}"

            await message.answer(
                questions[idx] + progress_line,
                reply_markup=builder.as_markup(resize_keyboard=True),
            )
            tp["awaiting_answer"] = True
        else:
            await self.finish_test(message)

    async def _process_test_answer(self, message: Message):
        user_id = message.from_user.id
        tp = self.user_sessions[user_id]["testing_process"]
        test_info = tp["test_info"]

        if message.text == "🚫 Завершить тест":
            await self.finish_test(message)
            return

        if message.text in test_info["test_bottoms"]:
            tp["answers"].append(message.text)
            tp["current_question_index"] += 1
            tp["awaiting_answer"] = False

            if tp["current_question_index"] < len(test_info["test_questions"]):
                await self.run_test(message)
            else:
                await self.finish_test(message)
        else:
            await message.answer("Пожалуйста, выбери один из вариантов на кнопках.")

    async def finish_test(self, message: Message):
        user_id = message.from_user.id
        tp = self.user_sessions[user_id]["testing_process"]
        answers = tp["answers"]
        questions = tp["test_info"]["test_questions"]

        remove_keyboard = ReplyKeyboardRemove()
        await message.answer(
            "Тест завершён! Анализирую результаты и подбираю профессии... ⭐",
            reply_markup=remove_keyboard,
        )

        self.user_sessions[user_id]["testing_process"] = {"enabled": False, "test_info": None}

        async with LLMClient() as llm_client:
            llm_response = await llm_client.generate_response(
                "", user_id,
                parameters={"test_results": list(zip(questions, answers))},
            )
        await self._send_response_with_professions(message, llm_response)

    # ── Отправка ответа с прогресс-баром и кнопками профессий ─────────────────

    async def _send_response_with_professions(
        self, original_message: Message, llm_response: LLMResponse
    ):
        # Собираем текст: ответ LLM + прогресс-бар (если есть)
        text = llm_response.msg
        if llm_response.progress:
            text += render_progress(llm_response.progress)

        await self._send_long_message(original_message, text)

        # Кнопки профессий
        if llm_response.professions:
            user_id = original_message.from_user.id
            if user_id not in self.user_sessions:
                self.user_sessions[user_id] = {"active": True, "message_count": 0}

            profession_list = list(llm_response.professions.items())
            self.user_sessions[user_id]["professions"] = profession_list

            builder = InlineKeyboardBuilder()
            for idx, (name, _) in enumerate(profession_list):
                builder.button(text=name, callback_data=f"prof:{idx}")
            builder.adjust(2)

            await original_message.answer(
                "💼 Выбери профессию — расскажу подробнее:",
                reply_markup=builder.as_markup(),
            )

            # PDF-отчёт
            pdf_builder = InlineKeyboardBuilder()
            pdf_builder.button(text="📄 Скачать PDF-отчёт", callback_data="pdf")
            await original_message.answer(
                "📊 Хочешь сохранить полный отчёт о профориентации?",
                reply_markup=pdf_builder.as_markup(),
            )

    # ── Callback: детали профессии ────────────────────────────────────────────

    async def _handle_callback(self, callback_query: CallbackQuery):
        user_id = callback_query.from_user.id
        data = callback_query.data
        await callback_query.answer()

        if data == "back_to_professions":
            await self._show_professions_list(callback_query)
            return

        if data == "pdf":
            await self._send_pdf_report(callback_query)
            return

        try:
            idx = int(data.split(":")[1])
            sessions = self.user_sessions.get(user_id, {})
            professions = sessions.get("professions", [])

            if not (0 <= idx < len(professions)):
                await callback_query.message.answer("Профессия не найдена. Попробуй заново.")
                return

            name, _ = professions[idx]

            if data.startswith("prof:"):
                await self._show_profession_details(callback_query, name, idx)
            elif data.startswith("road:"):
                await self._show_profession_roadmap(callback_query, name)
            elif data.startswith("voice:"):
                await self._show_voice_of_profession(callback_query, name, idx)
        except (ValueError, IndexError) as e:
            logger.error(f"Callback error {data}: {e}")
            await callback_query.message.answer("Ошибка при обработке выбора.")

    async def _show_profession_details(
        self, callback_query: CallbackQuery, name: str, idx: int
    ):
        user_id = callback_query.from_user.id
        typing_task = asyncio.create_task(self._show_typing_indicator(user_id))

        builder = InlineKeyboardBuilder()
        builder.button(text="🔙 Назад к профессиям", callback_data="back_to_professions")

        try:
            async with LLMClient() as llm_client:
                resp = await llm_client.get_profession_info(name, user_id)
            builder.button(text="🎙 Голос профессии", callback_data=f"voice:{idx}")
            builder.button(text="📈 Роудмап", callback_data=f"road:{idx}")
            builder.adjust(1, 2)
            await self._send_long_message(callback_query.message, resp.msg, builder)
        except Exception as e:
            logger.error(f"Ошибка деталей профессии {name}: {e}")
            await callback_query.message.answer(
                f"Не удалось получить информацию о профессии «{name}».",
                reply_markup=builder.as_markup(),
            )
        finally:
            typing_task.cancel()

    async def _show_profession_roadmap(
        self, callback_query: CallbackQuery, name: str
    ):
        user_id = callback_query.from_user.id
        typing_task = asyncio.create_task(self._show_typing_indicator(user_id))

        builder = InlineKeyboardBuilder()
        builder.button(text="🔙 Назад к профессиям", callback_data="back_to_professions")

        try:
            async with LLMClient() as llm_client:
                resp = await llm_client.get_profession_roadmap(name, user_id)
            await self._send_long_message(callback_query.message, resp.msg, builder)
        except Exception as e:
            logger.error(f"Ошибка роудмапа {name}: {e}")
            await callback_query.message.answer(
                f"Не удалось получить роудмап для «{name}».",
                reply_markup=builder.as_markup(),
            )
        finally:
            typing_task.cancel()

    async def _show_voice_of_profession(
        self, callback_query: CallbackQuery, name: str, idx: int
    ):
        user_id = callback_query.from_user.id
        typing_task = asyncio.create_task(self._show_typing_indicator(user_id))

        builder = InlineKeyboardBuilder()
        builder.button(text="🔙 Назад к профессиям", callback_data="back_to_professions")
        builder.button(text="📈 Роудмап", callback_data=f"road:{idx}")
        builder.adjust(1, 1)

        try:
            async with LLMClient() as llm_client:
                resp = await llm_client.get_voice_of_profession(name, user_id)
            header = f"🎙 *Голос профессии: {name}*\n\n"
            await self._send_long_message(
                callback_query.message, header + resp.msg, builder
            )
        except Exception as e:
            logger.error(f"Ошибка voice_of_profession {name}: {e}")
            await callback_query.message.answer(
                f"Не удалось получить рассказ о профессии «{name}».",
                reply_markup=builder.as_markup(),
            )
        finally:
            typing_task.cancel()

    async def _send_pdf_report(self, callback_query: CallbackQuery):
        user_id = callback_query.from_user.id
        typing_task = asyncio.create_task(self._show_typing_indicator(user_id))
        try:
            async with LLMClient() as llm_client:
                pdf_bytes = await llm_client.get_pdf_report(user_id)
            doc = BufferedInputFile(pdf_bytes, filename="gigaschool_report.pdf")
            await callback_query.message.answer_document(
                doc,
                caption="📄 Твой профориентационный отчёт от GigaSchool",
            )
        except Exception as e:
            logger.error(f"Ошибка PDF {user_id}: {e}")
            await callback_query.message.answer(
                "Не удалось создать PDF. Попробуй после получения рекомендаций."
            )
        finally:
            typing_task.cancel()

    async def _show_professions_list(self, callback_query: CallbackQuery):
        user_id = callback_query.from_user.id
        professions = self.user_sessions.get(user_id, {}).get("professions", [])

        if not professions:
            await callback_query.message.answer(
                "Список профессий не найден. Начни заново: /start"
            )
            return

        builder = InlineKeyboardBuilder()
        for idx, (name, _) in enumerate(professions):
            builder.button(text=name, callback_data=f"prof:{idx}")
        builder.adjust(2)

        try:
            await callback_query.message.edit_text(
                "💼 Выбери профессию — расскажу подробнее:",
                reply_markup=builder.as_markup(),
            )
        except Exception:
            await callback_query.message.answer(
                "💼 Выбери профессию — расскажу подробнее:",
                reply_markup=builder.as_markup(),
            )

    # ── Утилиты ───────────────────────────────────────────────────────────────

    def sanitize_text(self, text: str) -> str:
        """Убирает markdown-разметку, которую Telegram может не распознать."""
        text = self.cleanup_re.sub("", text)
        text = self.link_re.sub(r"\1", text)   # [текст](url) → текст
        text = text.replace("*", "-")
        return text

    async def _send_long_message(
        self,
        original_message: Message,
        text: str,
        buttons: Optional[InlineKeyboardBuilder] = None,
    ):
        """Разбивает длинный текст на части и отправляет последовательно."""
        text = self.sanitize_text(text)
        parts = [
            text[i : i + config.max_message_length]
            for i in range(0, max(len(text), 1), config.max_message_length)
        ]
        for i, part in enumerate(parts):
            if i > 0:
                await asyncio.sleep(config.message_delay)
            if i == len(parts) - 1 and buttons:
                await original_message.answer(part, reply_markup=buttons.as_markup())
            else:
                await original_message.answer(part)

    async def _show_typing_indicator(self, user_id: int):
        """Держит индикатор «печатает» активным."""
        while True:
            try:
                await self.bot.send_chat_action(user_id, "typing")
                await asyncio.sleep(4)
            except asyncio.CancelledError:
                break
            except Exception:
                break

    # ── Запуск / остановка ────────────────────────────────────────────────────

    async def start_polling(self):
        logger.info("Запуск бота...")
        await self.dp.start_polling(self.bot)

    async def stop(self):
        logger.info("Остановка бота...")
        await self.bot.session.close()


async def main():
    bot = TelegramBot()
    try:
        await bot.start_polling()
    except KeyboardInterrupt:
        logger.info("Остановлен по Ctrl+C")
    finally:
        await bot.stop()


if __name__ == "__main__":
    asyncio.run(main())
