"""
Быстрые unit-тесты — без сети, без LLM, без Docker.
Запуск: pytest tests/test_units.py -v
"""
import json
import sys
import os
import pytest

# Добавляем пути чтобы импортировать модули напрямую
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tg-module"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))


# ── Тесты render_progress (tg-module/bot.py) ─────────────────────────────────

from bot import render_progress

class TestRenderProgress:
    def _progress(self, stage=1, name="Кто ты?", question=2, total=5):
        return {"stage": stage, "stage_name": name,
                "question": question, "total_questions": total}

    def test_contains_stage_info(self):
        out = render_progress(self._progress(stage=2, name="О себе"))
        assert "Этап 2/5" in out
        assert "О себе" in out

    def test_bar_not_empty(self):
        out = render_progress(self._progress(question=3, total=5))
        assert "▰" in out or "▱" in out

    def test_question_numbers_shown(self):
        out = render_progress(self._progress(question=4, total=8))
        assert "4" in out
        assert "8" in out

    def test_question_never_exceeds_total(self):
        """Вопрос 6/5 — было раньше, теперь не должно быть."""
        out = render_progress(self._progress(question=6, total=5))
        # question зажат до total (min в _build_progress)
        assert "6/5" not in out

    def test_stage1_hint_present(self):
        out = render_progress(self._progress(stage=1))
        assert "дальше" in out.lower()

    def test_stage2_hint_present(self):
        out = render_progress(self._progress(stage=2, name="О себе"))
        assert "к тесту" in out.lower() or "следующий" in out.lower()

    def test_stage3_no_hint(self):
        """На этапе теста подсказок нет."""
        out = render_progress(self._progress(stage=3, name="Тест"))
        # STAGE_HINTS не содержит stage=3
        assert "дальше" not in out.lower()

    def test_purpose_note_every_3_questions(self):
        """Каждый 3-й вопрос появляется мотивационная подсказка."""
        out_q3 = render_progress(self._progress(stage=1, question=3, total=5))
        out_q2 = render_progress(self._progress(stage=1, question=2, total=5))
        assert "🎯" in out_q3 or "⭐" in out_q3 or "🧭" in out_q3 or "💡" in out_q3
        # На q=2 мотивационной нет (2 % 3 != 0)
        purpose_markers = ["🎯 На основе", "⭐ Чем точнее", "🧭 В конце", "💡 Другие"]
        for marker in purpose_markers:
            assert marker not in out_q2

    def test_separator_present(self):
        out = render_progress(self._progress())
        assert "─" in out


# ── Тесты LLMStructuredWrapper (model/llm_wrapper.py) ────────────────────────

from llm_wrapper import LLMStructuredWrapper
from schemas import LLMStructuredResponse

class TestLLMStructuredWrapperParse:
    def test_clean_json(self):
        raw = '{"message": "Привет!", "next_state": null, "data": {}}'
        result = LLMStructuredWrapper._parse(raw)
        assert result.message == "Привет!"
        assert result.next_state is None

    def test_json_with_surrounding_text(self):
        """LLM иногда пишет текст вокруг JSON — должны вытащить его."""
        raw = 'Конечно! {"message": "Ок", "next_state": "TEST", "data": {}} Готово!'
        result = LLMStructuredWrapper._parse(raw)
        assert result.next_state == "TEST"

    def test_all_valid_next_states(self):
        for state in ("ABOUT", "TEST", "RECOMMENDATION", "TALK"):
            raw = json.dumps({"message": "ok", "next_state": state, "data": {}})
            r = LLMStructuredWrapper._parse(raw)
            assert r.next_state == state

    def test_null_next_state(self):
        raw = json.dumps({"message": "ok", "next_state": None, "data": {}})
        r = LLMStructuredWrapper._parse(raw)
        assert r.next_state is None

    def test_invalid_json_raises(self):
        from llm_wrapper import JSONParseError
        with pytest.raises(JSONParseError):
            LLMStructuredWrapper._parse("это не json")

    def test_invalid_next_state_raises(self):
        """Несуществующее состояние должно вызвать ошибку."""
        from llm_wrapper import JSONParseError
        raw = json.dumps({"message": "ok", "next_state": "INVALID_STATE", "data": {}})
        with pytest.raises(JSONParseError):
            LLMStructuredWrapper._parse(raw)

    def test_who_to_about_with_user_type(self):
        raw = json.dumps({
            "message": "Ясно!",
            "next_state": "ABOUT",
            "data": {"user_type": "school"}
        })
        r = LLMStructuredWrapper._parse(raw)
        assert r.data["user_type"] == "school"

    def test_extract_json_str_clean(self):
        assert LLMStructuredWrapper._extract_json_str('{"a":1}') == '{"a":1}'

    def test_extract_json_str_with_prefix(self):
        result = LLMStructuredWrapper._extract_json_str('Вот ответ: {"a":1} конец')
        assert result == '{"a":1}'

    def test_extract_json_str_no_json_raises(self):
        from llm_wrapper import JSONParseError
        with pytest.raises(JSONParseError):
            LLMStructuredWrapper._extract_json_str("нет никакого json здесь")


# ── Тесты безопасности user_metadata join ────────────────────────────────────

class TestUserMetadataFilter:
    """
    Воспроизводит баг: _turn_count (int) и _last_progress (dict) попадали
    в "\n".join(user_metadata.values())" и ронял сервер.
    """

    def _safe_join(self, metadata: dict) -> str:
        return "\n".join(
            v for k, v in metadata.items()
            if not k.startswith("_") and isinstance(v, str)
        )

    def test_no_crash_with_int_value(self):
        meta = {"who_user": "Алекс, 25 лет", "_turn_count": 3}
        result = self._safe_join(meta)
        assert "Алекс" in result
        assert "3" not in result

    def test_no_crash_with_dict_value(self):
        meta = {"who_user": "текст", "_last_progress": {"stage": 2, "question": 4}}
        result = self._safe_join(meta)
        assert "текст" in result

    def test_private_keys_excluded(self):
        meta = {
            "who_user": "Иван",
            "about_user": "любит Python",
            "_turn_count": 5,
            "_last_progress": {},
        }
        result = self._safe_join(meta)
        assert "Иван" in result
        assert "Python" in result
        assert "5" not in result

    def test_only_strings_included(self):
        meta = {"a": "строка", "b": 42, "c": ["list"], "d": None}
        result = self._safe_join(meta)
        assert result == "строка"


# ── Тесты LLMStructuredResponse схемы ────────────────────────────────────────

class TestLLMStructuredResponseSchema:
    def test_minimal_valid(self):
        r = LLMStructuredResponse(message="ok")
        assert r.message == "ok"
        assert r.next_state is None
        assert r.data == {}

    def test_model_copy_update(self):
        """Используем model_copy при принудительном переходе в start_llm.py."""
        r = LLMStructuredResponse(message="ok", next_state=None)
        r2 = r.model_copy(update={"next_state": "TEST"})
        assert r2.next_state == "TEST"
        assert r.next_state is None   # оригинал не изменился
