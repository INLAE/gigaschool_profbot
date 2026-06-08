"""
Pydantic-схемы для структурированных ответов LLM.
Заменяет хрупкий парсинг строки [EXIT] валидированным JSON.
"""
from __future__ import annotations

from typing import Any, Dict, Literal, Optional
from pydantic import BaseModel, Field


class ProgressInfo(BaseModel):
    """Данные для отрисовки прогресс-бара в Telegram."""

    stage: int = Field(ge=1, le=5, description="1=WHO 2=ABOUT 3=TEST 4=RECOMMENDATION 5=TALK")
    stage_name: str = Field(description="Читаемое название этапа")
    question: int = Field(ge=0, default=0, description="Текущий номер вопроса внутри этапа")
    total_questions: int = Field(ge=0, default=0, description="Всего вопросов на этапе (0 = свободный диалог)")


class LLMStructuredResponse(BaseModel):
    """
    Единый структурированный ответ от всех диалоговых вызовов LLM.

    Заменяет regex-парсинг маркера [EXIT] валидированным JSON с явным
    полем next_state. Позволяет LLM сигнализировать о переходе состояния
    прямо в ответе, без дополнительного tool-call.

    Поля:
        message      — текст для отображения пользователю
        next_state   — целевое состояние (null = остаёмся на месте)
        progress     — данные для прогресс-бара
        data         — произвольный payload для конкретных переходов:
                         WHO→ABOUT: {"user_type": "school"|"student"|"worker"}
    """

    message: str = Field(description="Текст ответа для пользователя")
    next_state: Optional[Literal["ABOUT", "TEST", "RECOMMENDATION", "TALK"]] = Field(
        default=None,
        description=(
            "Целевое состояние после этого ответа. "
            "null = остаёмся в текущем. "
            "Устанавливать ТОЛЬКО когда этап полностью завершён."
        ),
    )
    progress: Optional[ProgressInfo] = Field(
        default=None,
        description="Данные прогресс-бара для tg-module",
    )
    data: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Структурированный payload для переходов. "
            'WHO→ABOUT: {"user_type": "school"|"student"|"worker"}. '
            "Остальные переходы: {}."
        ),
    )
