"""
LLMStructuredWrapper
====================
Оборачивает любой LLMAdapter, гарантируя возврат валидного LLMStructuredResponse.

Поведение:
- Для OpenAI использует native JSON mode (response_format={"type":"json_object"})
- Для других провайдеров — prompt engineering (суффикс с форматом)
- При сбое парсинга: инжектирует напоминание и повторяет запрос
- После max_retries исчерпаний: возвращает безопасный fallback-ответ

Использование:
    wrapper = LLMStructuredWrapper(llm_adapter)
    response, tokens = await wrapper.chat_structured(messages)
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Dict, List, Optional, Tuple

from pydantic import ValidationError

from schemas import LLMStructuredResponse

logger = logging.getLogger(__name__)


# ── Инструкции для промптов ───────────────────────────────────────────────────

JSON_FORMAT_INSTRUCTION = """
===== ОБЯЗАТЕЛЬНЫЙ ФОРМАТ ОТВЕТА =====
Отвечай СТРОГО валидным JSON-объектом. Никакого текста снаружи JSON.

{
  "message": "<твой ответ пользователю>",
  "next_state": null,
  "data": {}
}

Допустимые значения next_state:
  null              — продолжаем диалог на текущем этапе
  "ABOUT"           — переход: кто пользователь — определено
  "TEST"            — переход: личная информация собрана
  "RECOMMENDATION"  — переход: тест завершён
  "TALK"            — переход: рекомендации выданы

При переходе WHO→ABOUT добавь в data: {"user_type": "school"|"student"|"worker"}
=======================================
"""

_RETRY_REMINDER = """\
ОШИБКА: твой предыдущий ответ не является валидным JSON.
Ответь ТОЛЬКО JSON-объектом без пояснительного текста вокруг.
Минимально допустимый пример:
{"message": "текст ответа", "next_state": null, "progress": null, "data": {}}
"""


# ── Исключения ────────────────────────────────────────────────────────────────

class JSONParseError(Exception):
    """LLM-ответ не прошёл валидацию как LLMStructuredResponse."""


# ── Основной класс ────────────────────────────────────────────────────────────

class LLMStructuredWrapper:
    """
    Обёртка над LLMAdapter с retry-логикой и валидацией JSON.

    Атрибуты:
        adapter      — любой LLMAdapter (Yandex, Langchain, ...)
        max_retries  — макс. число попыток при сбое парсинга (default 3)
    """

    def __init__(self, llm_adapter, max_retries: int = 3) -> None:
        self.adapter = llm_adapter
        self.max_retries = max_retries
        # chat_sync_json доступен только у LangchainAdapter (OpenAI)
        self._has_json_mode = hasattr(llm_adapter, "chat_sync_json")

    # ── Парсинг ───────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_json_str(text: str) -> str:
        """Извлечь строку JSON из текста, который может содержать лишний текст."""
        text = text.strip()
        if text.startswith("{"):
            return text
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise JSONParseError(f"JSON-объект не найден в ответе: {text[:300]!r}")
        return text[start : end + 1]

    @classmethod
    def _parse(cls, raw: str) -> LLMStructuredResponse:
        """Распарсить и валидировать сырой текст LLM как LLMStructuredResponse."""
        json_str = cls._extract_json_str(raw)
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as exc:
            raise JSONParseError(
                f"JSON decode error: {exc}. Фрагмент: {json_str[:200]!r}"
            )
        try:
            return LLMStructuredResponse.model_validate(data)
        except ValidationError as exc:
            raise JSONParseError(f"Pydantic validation failed: {exc}")

    # ── Основной вызов ────────────────────────────────────────────────────────

    def chat_structured_sync(
        self,
        messages: List[Dict[str, str]],
    ) -> Tuple[LLMStructuredResponse, int]:
        """
        Синхронный вызов LLM с retry при сбое парсинга.
        Возвращает (распарсенный_ответ, кол-во_токенов).
        """
        working = list(messages)
        last_error: Optional[Exception] = None

        for attempt in range(self.max_retries):
            if attempt > 0:
                logger.warning(
                    "llm_structured_retry attempt=%d error=%s",
                    attempt,
                    last_error,
                )
                # Добавляем напоминание о формате как системное сообщение
                working = list(messages) + [{"role": "system", "text": _RETRY_REMINDER}]

            try:
                if self._has_json_mode:
                    # OpenAI JSON mode — гарантирует валидный JSON на уровне API
                    raw, tokens = self.adapter.chat_sync_json(working)
                else:
                    # Прочие провайдеры — полагаемся на промпт-инженерию
                    raw, tokens = self.adapter.chat_sync(working)

                result = self._parse(raw)
                if attempt > 0:
                    logger.info(
                        "llm_structured_recovered attempt=%d", attempt + 1
                    )
                return result, tokens

            except (JSONParseError, Exception) as exc:
                last_error = exc
                logger.error(
                    "llm_structured_fail attempt=%d/%d error=%s",
                    attempt + 1,
                    self.max_retries,
                    exc,
                )

        logger.error(
            "llm_structured_exhausted max_retries=%d last_error=%s",
            self.max_retries,
            last_error,
        )
        # Безопасный fallback — не роняем бота
        return (
            LLMStructuredResponse(
                message=(
                    "Произошла техническая ошибка. "
                    "Пожалуйста, напишите ещё раз или попробуйте /clean_history."
                ),
                next_state=None,
            ),
            0,
        )

    async def chat_structured(
        self,
        messages: List[Dict[str, str]],
    ) -> Tuple[LLMStructuredResponse, int]:
        """
        Асинхронная обёртка: запускает синхронный вызов в thread pool,
        чтобы не блокировать event loop aiogram.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, lambda: self.chat_structured_sync(messages)
        )

    # ── Вспомогательные ──────────────────────────────────────────────────────

    @staticmethod
    def inject_format_instruction(system_prompt: str) -> str:
        """
        Добавить инструкцию JSON-формата к системному промпту.
        Используется при инициализации нового этапа диалога.
        """
        return system_prompt.rstrip() + "\n" + JSON_FORMAT_INSTRUCTION
