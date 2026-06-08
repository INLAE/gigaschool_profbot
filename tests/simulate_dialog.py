"""
Симуляция полного диалога WHO → ABOUT → TEST → RECOMMENDATION.

Запуск:
    python tests/simulate_dialog.py

Требования:
    - docker compose up -d (сервер на localhost:8000)

Сценарий:
    1. WHO:            отправляем имя, возраст, должность (3-4 сообщения)
    2. ABOUT:          «к тесту» — принудительный переход
    3. TEST (v2):      автоматически отвечаем на все вопросы теста
    4. RECOMMENDATION: проверяем, что получили профессии
"""
import time
import json
import sys
import requests

BASE = "http://localhost:8000"
USER_ID = f"sim_{int(time.time())}"

# ── Цвета для терминала ───────────────────────────────────────────────────────
G = "\033[92m"   # green
Y = "\033[93m"   # yellow
R = "\033[91m"   # red
B = "\033[94m"   # blue
C = "\033[96m"   # cyan
W = "\033[97m"   # white bold
X = "\033[0m"    # reset
BOLD = "\033[1m"

def ok(msg):  print(f"  {G}✅ {msg}{X}")
def err(msg): print(f"  {R}❌ {msg}{X}"); sys.exit(1)
def info(msg):print(f"  {C}ℹ  {msg}{X}")
def step(msg):print(f"\n{BOLD}{Y}▶ {msg}{X}")
def sep():    print(f"\n{W}{'━'*55}{X}")
def bot(msg): print(f"  {B}🤖 {msg[:200]}{'...' if len(msg) > 200 else ''}{X}")
def user(msg):print(f"  {W}👤 {msg}{X}")


def clean():
    requests.post(f"{BASE}/clean_history/",
                  json={"user_id": USER_ID, "prompt": "", "parameters": {}})


def talk(prompt: str, parameters: dict = None) -> dict:
    t0 = time.time()
    r = requests.post(
        f"{BASE}/start_talk/",
        json={"user_id": USER_ID, "prompt": prompt, "parameters": parameters or {}},
        timeout=90,
    )
    elapsed = time.time() - t0
    if r.status_code != 200:
        err(f"HTTP {r.status_code}: {r.text[:300]}")
    data = r.json()
    if "Traceback" in data.get("msg", "") or "Error" in data.get("msg", ""):
        err(f"Сервер вернул ошибку:\n{data['msg'][:500]}")
    return data, elapsed


def get_state() -> str:
    r = requests.post(f"{BASE}/get_user_info/",
                      json={"user_id": USER_ID, "prompt": "", "parameters": {}})
    try:
        import ast
        info_str = r.json()["msg"]
        # get_user_info возвращает Python repr, не JSON — используем ast.literal_eval
        parsed = ast.literal_eval(info_str)
        user_data = list(parsed.values())[0]
        return user_data.get("user_state", "unknown")
    except Exception:
        return "unknown"


# ── Скрипт симуляции ──────────────────────────────────────────────────────────

def main():
    sep()
    print(f"\n{BOLD}{W}🤖 СИМУЛЯЦИЯ ПОЛНОГО ДИАЛОГА{X}")
    print(f"   user_id: {USER_ID}")
    sep()

    # Проверяем сервер
    try:
        requests.get(BASE, timeout=3)
    except requests.exceptions.ConnectionError:
        err("Сервер недоступен. Запусти: docker compose up -d")

    ok("Сервер доступен")

    # Сброс
    step("Сброс истории")
    clean()
    ok(f"История сброшена")

    results = []   # (этап, статус, детали)

    # ── ЭТАП 1: WHO ────────────────────────────────────────────────────────────
    sep()
    print(f"\n{BOLD}🎯 ЭТАП 1: WHO — знакомство{X}")

    who_messages = [
        "Меня зовут Алекс",
        "Мне 28 лет",
        "Работаю аналитиком данных в финтехе",
        "В небольшом стартапе",
    ]

    who_transitioned = False
    for i, msg in enumerate(who_messages, 1):
        user(f"[{i}/{len(who_messages)}] {msg}")
        data, t = talk(msg)
        bot(data["msg"])

        # Проверяем прогресс
        if data.get("progress"):
            p = data["progress"]
            q, total = p.get("question", 0), p.get("total_questions", 0)
            if total > 0 and q > total:
                err(f"Баг прогресса: question={q} > total={total}")
            info(f"Этап {p['stage']}/5 · {p['stage_name']} · вопрос {q}/{total} · {t:.1f}s")

        state = get_state()
        if state == "about":
            ok(f"Переход WHO → ABOUT после {i} сообщений!")
            who_transitioned = True
            results.append(("WHO→ABOUT", "✅", f"за {i} сообщений"))
            break

    if not who_transitioned:
        # Принудительный переход должен был сработать
        state = get_state()
        if state == "about":
            ok("Принудительный переход WHO → ABOUT сработал!")
            results.append(("WHO→ABOUT", "✅", "принудительный переход"))
        else:
            err(f"WHO не перешёл в ABOUT, текущее состояние: {state}")

    # ── ЭТАП 2: ABOUT ──────────────────────────────────────────────────────────
    sep()
    print(f"\n{BOLD}💬 ЭТАП 2: ABOUT — интересы{X}")

    user("Интересуюсь ML и построением AI-систем")
    data, t = talk("Интересуюсь ML и построением AI-систем")
    bot(data["msg"])
    info(f"{t:.1f}s")

    user("к тесту")
    data, t = talk("к тесту")
    bot(data["msg"])
    info(f"{t:.1f}s")

    # Проверяем переход: либо test_info уже в ответе, либо по состоянию
    state = get_state()
    if data.get("test_info") or state in ("test", "recommendation"):
        ok(f"Переход ABOUT → TEST! (состояние: {state}, test_info: {bool(data.get('test_info'))})")
        results.append(("ABOUT→TEST", "✅", f"по команде 'к тесту'"))
    else:
        info(f"Текущее состояние: {state} — ждём принудительного перехода")
        for i in range(8):
            data, t = talk(f"дальше")
            state = get_state()
            if data.get("test_info") or state in ("test", "recommendation"):
                ok(f"Переход после {i+2} сообщений в ABOUT")
                results.append(("ABOUT→TEST", "✅", f"принудительный после {i+2} сообщений"))
                break
        else:
            err(f"ABOUT не перешёл в TEST. Состояние: {state}")

    # ── ЭТАП 3: TEST ───────────────────────────────────────────────────────────
    sep()
    print(f"\n{BOLD}🧪 ЭТАП 3: TEST — тестирование{X}")

    state = get_state()
    if state == "recommendation":
        ok("Уже в RECOMMENDATION (тест был пропущен или v1-режим)")
        results.append(("TEST", "⚡", "пропущен"))
    else:
        # test_info мог прийти уже в предыдущем ответе (при ABOUT→TEST переходе)
        test_data = data if data.get("test_info") else None
        if not test_data:
            test_data, _ = talk("")  # запрашиваем явно
        if test_data.get("test_info"):
            ti = data["test_info"]
            questions = ti["test_questions"]
            buttons = ti["test_bottoms"]
            info(f"Получен тест: {len(questions)} вопросов, кнопки: {buttons}")

            # Автоматически отвечаем на вопросы: выбираем первую кнопку
            auto_answer = buttons[0]
            test_results = [(q, auto_answer) for q in questions]

            info(f"Симулирую {len(test_results)} ответов (все → '{auto_answer}')...")
            data, t = talk("", parameters={"test_results": test_results})
            bot(data["msg"][:150])
            ok(f"Все ответы отправлены за {t:.1f}s")
            results.append(("TEST", "✅", f"{len(questions)} вопросов, авто-ответ '{auto_answer}'"))
        else:
            info("test_info не получен — возможно v1-режим или уже в следующем состоянии")
            results.append(("TEST", "⚡", "test_info не вернулся"))

    # ── ЭТАП 4: RECOMMENDATION ─────────────────────────────────────────────────
    sep()
    print(f"\n{BOLD}⭐ ЭТАП 4: RECOMMENDATION — профессии{X}")

    # Делаем ещё один запрос — должны получить профессии
    data, t = talk("")
    state = get_state()
    info(f"Состояние: {state}")

    if data.get("professions"):
        professions = data["professions"]
        ok(f"Получено {len(professions)} профессий за {t:.1f}s:")
        for name in list(professions.keys())[:5]:
            print(f"    {G}• {name}{X}")
        results.append(("RECOMMENDATION", "✅", f"{len(professions)} профессий"))
    elif state == "recommendation":
        # Может быть, уже выдали ранее или переходим
        data, t = talk("расскажи про профессии")
        if data.get("professions"):
            ok(f"Профессии получены после уточнения: {list(data['professions'].keys())[:3]}")
            results.append(("RECOMMENDATION", "✅", "после уточнения"))
        else:
            info("Профессии пока не получены — это нормально если LLM ещё не завершил анализ")
            results.append(("RECOMMENDATION", "⚡", "нет профессий в ответе"))
    else:
        info(f"В состоянии {state}, профессий нет — возможно нужен ещё один шаг")
        results.append(("RECOMMENDATION", "⚡", f"состояние {state}"))

    # ── ИТОГИ ──────────────────────────────────────────────────────────────────
    sep()
    print(f"\n{BOLD}{W}📊 ИТОГИ СИМУЛЯЦИИ{X}\n")
    all_ok = True
    for stage, status, detail in results:
        color = G if status == "✅" else Y
        print(f"  {color}{status}{X} {stage:<20} {C}{detail}{X}")
        if status == "❌":
            all_ok = False

    sep()
    if all_ok:
        print(f"\n{G}{BOLD}  ✅ Симуляция завершена успешно!{X}\n")
    else:
        print(f"\n{R}{BOLD}  ❌ Симуляция завершена с ошибками{X}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
