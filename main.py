# main.py — бот-фільтр валютних пар (Telegram + Gemini через OpenAI-сумісний API)
#
# Змінні середовища (Railway → Variables):
#   TELEGRAM_TOKEN    — токен бота від @BotFather (обов'язково)
#   GEMINI_API_KEY    — ключ Gemini з Google AI Studio (обов'язково)
#   GEMINI_MODEL      — модель, за замовчуванням gemini-2.5-flash
#   GEMINI_THINKING   — глибина «думання»: low (за замовчуванням, як у Мії), medium; none — лише для Gemini 2.5
#   ALLOWED_USERS     — необов'язково: Telegram ID через кому, кому можна користуватись ботом
#   DATA_DIR          — папка для бази, за замовчуванням /data (Railway volume)

import os
import re
import time
import base64
import asyncio
import sqlite3
import logging

from openai import AsyncOpenAI, BadRequestError
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.constants import ChatAction
from telegram.ext import (Application, CommandHandler, MessageHandler, CallbackQueryHandler,
                          ContextTypes, filters)

from prompts import SYSTEM_PROMPT, RED_COOLDOWN_TEXT, DETAIL_REQUEST, SCENARIO_REQUEST, CHECK_PROMPT

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("filter-bot")

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
# Чистимо назву моделі: пробіли, лапки і префікси з інших сайтів («google/…», «models/…»)
# невидимі символи (zero-width space тощо), які потрапляють при копіюванні
MODEL = re.sub(r"[\u200b\u200c\u200d\u2060\ufeff\u00a0]", "", MODEL)
MODEL = MODEL.strip().strip('"').strip("'").strip()
for _prefix in ("google/", "models/"):
    if MODEL.lower().startswith(_prefix):
        MODEL = MODEL[len(_prefix):]
MODEL = MODEL.replace(" ", "-").lower()
THINKING = os.environ.get("GEMINI_THINKING", "low").strip().lower()
# Резервна швидка модель: якщо основна не відповіла за PRIMARY_TIMEOUT секунд або впала
FALLBACK_MODEL = re.sub(r"[\u200b\u200c\u200d\u2060\ufeff\u00a0\s\"']", "",
                        os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite"))
PRIMARY_TIMEOUT = int(os.environ.get("PRIMARY_TIMEOUT", "40"))
ALLOWED = {int(x) for x in os.environ.get("ALLOWED_USERS", "").replace(" ", "").split(",") if x}
DATA_DIR = os.environ.get("DATA_DIR", "/data")

RED_COOLDOWN_SEC = 15 * 60   # скільки чекати після червоної
ALBUM_WAIT_SEC = 2.5         # скільки чекати решту фото альбому
MIN_SHOTS, MAX_SHOTS = 3, 6
HISTORY_TURNS = 12
REPEAT_WINDOW_SEC = 15 * 60  # повторний пакет тієї ж пари в межах 15 хв — Ray бачить свій минулий вердикт           # скільки останніх реплік розмови пам'ятати

ai = AsyncOpenAI(api_key=GEMINI_API_KEY,
                 base_url="https://generativelanguage.googleapis.com/v1beta/openai/")

# ---------- база ----------
try:
    os.makedirs(DATA_DIR, exist_ok=True)
except OSError:
    DATA_DIR = "."  # якщо /data недоступна (наприклад, локальний запуск)
DB_PATH = os.path.join(DATA_DIR, "filter.db")
db = sqlite3.connect(DB_PATH, check_same_thread=False)
db.execute("""CREATE TABLE IF NOT EXISTS verdicts(
    id INTEGER PRIMARY KEY, user_id INTEGER, pair TEXT, pair_key TEXT,
    verdict TEXT, ts REAL)""")
db.execute("""CREATE TABLE IF NOT EXISTS trades(
    id INTEGER PRIMARY KEY, user_id INTEGER, pair TEXT, verdict TEXT,
    m15 TEXT, direction TEXT, against INTEGER,
    entry TEXT, result TEXT, detail_used INTEGER DEFAULT 0, ts REAL)""")
try:  # нова колонка для кнопки «Сценарії» (стара база на Railway її ще не має)
    db.execute("ALTER TABLE trades ADD COLUMN scen_used INTEGER DEFAULT 0")
except sqlite3.OperationalError:
    pass
db.commit()

def save_verdict(user_id, pair, verdict):
    db.execute("INSERT INTO verdicts(user_id,pair,pair_key,verdict,ts) VALUES(?,?,?,?,?)",
               (user_id, pair, pair_key(pair), verdict, time.time()))
    db.commit()

def red_left(user_id, pair):
    """Скільки секунд лишилось до кінця паузи для червоної пари (0 — паузи немає)."""
    row = db.execute("""SELECT verdict, ts FROM verdicts WHERE user_id=? AND pair_key=?
                        ORDER BY ts DESC LIMIT 1""", (user_id, pair_key(pair))).fetchone()
    if not row or row[0] != "ЧЕРВОНА":
        return 0
    return max(0, int(row[1] + RED_COOLDOWN_SEC - time.time()))

def pair_key(pair):
    return re.sub(r"[^A-ZА-Я0-9]", "", pair.upper())

# ---------- стан розмови ----------
# chat_id -> {"pair": str, "verdict": str, "messages": [...]}
sessions = {}
# chat_id -> {"photos": [bytes], "task": asyncio.Task}
pending = {}

RANK = {"ЗЕЛЕНА": 0, "ЖОВТА": 1, "ЧЕРВОНА": 2}
VERDICT_RE = re.compile(r"ВЕРДИКТ:\s*\**\s*(ЗЕЛЕНА|ЖОВТА|ЧЕРВОНА|🟢|🟡|🔴)\s*\**\s*\|\s*ПАРА:\s*(.+)", re.I)
EMOJI_VERDICT = {"🟢": "ЗЕЛЕНА", "🟡": "ЖОВТА", "🔴": "ЧЕРВОНА"}

def parse_verdict(text):
    m = VERDICT_RE.search(text)
    if not m:
        return None, None, text
    clean = VERDICT_RE.sub("", text, count=1).strip()
    v = EMOJI_VERDICT.get(m.group(1), m.group(1).upper())
    return v, m.group(2).strip().strip("*").strip(), clean

def img_part(data: bytes):
    b64 = base64.b64encode(data).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}

async def _ask_once(model, messages, max_tokens=8000, thinking=None):
    # Різні моделі Gemini приймають різні параметри (напр. Gemini 3 не приймає
    # reasoning_effort="none", а деякі нові моделі — temperature чи max_tokens).
    # Тому якщо модель відхиляє запит (400), пробуємо простіші варіанти по черзі.
    effort = thinking or THINKING
    base = dict(model=model, messages=messages)
    variants = []
    for e in [effort] + [x for x in ("low",) if x != effort]:
        variants.append({**base, "max_tokens": max_tokens, "temperature": 0.3, "reasoning_effort": e})
    variants += [
        {**base, "max_tokens": max_tokens, "temperature": 0.3},
        {**base, "max_tokens": max_tokens},
        {**base, "max_completion_tokens": max_tokens},
        {**base},
    ]
    last_err = None
    for kw in variants:
        try:
            r = await ai.chat.completions.create(**kw)
            break
        except BadRequestError as err:
            keys = [k for k in kw if k not in ("model", "messages")]
            log.warning("Gemini 400 з параметрами %s: %s", keys, err)
            last_err = err
    else:
        raise last_err
    text = (r.choices[0].message.content or "").strip()
    if not text:
        log.warning("empty reply, finish_reason=%s", r.choices[0].finish_reason)
    return text

async def ask_ex(messages, max_tokens=8000, thinking=None):
    """Питає основну модель; якщо вона мовчить довше PRIMARY_TIMEOUT або падає —
    питає резервну. Повертає (текст, яка модель відповіла)."""
    if not FALLBACK_MODEL or FALLBACK_MODEL == MODEL:
        return await _ask_once(MODEL, messages, max_tokens, thinking), MODEL
    try:
        text = await asyncio.wait_for(_ask_once(MODEL, messages, max_tokens, thinking),
                                      timeout=PRIMARY_TIMEOUT)
        if text:
            return text, MODEL
        log.warning("%s дав порожню відповідь — пробую %s", MODEL, FALLBACK_MODEL)
    except asyncio.TimeoutError:
        log.warning("%s не відповів за %s с — пробую %s", MODEL, PRIMARY_TIMEOUT, FALLBACK_MODEL)
    except Exception as e:
        log.warning("%s впав (%s) — пробую %s", MODEL, e, FALLBACK_MODEL)
    return await _ask_once(FALLBACK_MODEL, messages, max_tokens, thinking), FALLBACK_MODEL + " (резерв)"

async def ask(messages, max_tokens=8000, thinking=None):
    return (await ask_ex(messages, max_tokens, thinking))[0]

def _arrow(text):
    if "⬆" in text: return "up"
    if "⬇" in text: return "down"
    if "↔" in text: return "flat"
    return None

def parse_trend(text: str):
    """Дістає з відповіді Ray тренд M15 і напрям: up/down/flat/None."""
    m15 = direction = None
    for ln in text.splitlines():
        low = ln.strip().lower()
        if low.startswith("тренд:"):
            m = re.search(r"M15\s*([^\s·]+)", ln, re.I)
            if m:
                m15 = _arrow(m.group(1))
        elif low.startswith("напрям"):
            direction = _arrow(ln.split("—")[0])
    return m15, direction

def to_html(text: str) -> str:
    """**жирний** від моделі → <b>жирний</b> для Telegram. Решта тексту екранується."""
    import html
    t = html.escape(text, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t, flags=re.S)
    return t.replace("**", "")  # непарні зірочки просто прибираємо

def plain(text: str) -> str:
    return text.replace("**", "")

async def send_long(update: Update, text: str, status=None, markup=None):
    """Надсилає відповідь. Якщо є статус-повідомлення («Дивлюсь…») — замінює його першим шматком.
    Кнопки (markup) чіпляються до останнього шматка. Жирний шрифт — через HTML,
    а якщо Telegram його не прийме — той самий текст без розмітки."""
    if not text:
        text = "Модель повернула порожню відповідь. Спробуй надіслати скріни ще раз."
    chunks = [text[i:i + 3500] for i in range(0, len(text), 3500)]

    async def put(chunk, mk, edit_msg=None):
        for body, mode in ((to_html(chunk), "HTML"), (plain(chunk), None)):
            try:
                if edit_msg is not None:
                    await edit_msg.edit_text(body, reply_markup=mk, parse_mode=mode)
                else:
                    await update.effective_chat.send_message(body, reply_markup=mk, parse_mode=mode)
                return True
            except Exception:
                log.warning("send failed (parse_mode=%s), retry", mode)
        return False

    if status is not None:
        if await put(chunks[0], markup if len(chunks) == 1 else None, edit_msg=status):
            chunks = chunks[1:]
    for n, c in enumerate(chunks):
        await put(c, markup if n == len(chunks) - 1 else None)

def new_trade(user_id, pair, verdict, text):
    m15, direction = parse_trend(text)
    against = None
    if m15 in ("up", "down") and direction in ("up", "down"):
        against = int(m15 != direction)
    cur = db.execute("""INSERT INTO trades(user_id,pair,verdict,m15,direction,against,ts)
                        VALUES(?,?,?,?,?,?,?)""",
                     (user_id, pair, verdict, m15, direction, against, time.time()))
    db.commit()
    return cur.lastrowid

def get_trade(tid):
    return db.execute("SELECT id,pair,entry,result,detail_used,scen_used FROM trades WHERE id=?",
                      (tid,)).fetchone()

def trade_markup(tid):
    """Кнопки під вердиктом залежно від того, що вже натиснуто."""
    row = get_trade(tid)
    if not row:
        return None
    _, _, entry, result, detail_used, scen_used = row
    rows = []
    info = []
    if not detail_used:
        info.append(InlineKeyboardButton("📖 Детальніше", callback_data=f"more:{tid}"))
    if not scen_used:
        info.append(InlineKeyboardButton("🎲 Інші сценарії", callback_data=f"scen:{tid}"))
    if info:
        rows.append(info)
    if entry is None:
        rows.append([InlineKeyboardButton("✅ Після тригера", callback_data=f"entry:{tid}:trigger"),
                     InlineKeyboardButton("⚡ Одразу", callback_data=f"entry:{tid}:instant")])
        rows.append([InlineKeyboardButton("⏭️ Не заходила", callback_data=f"entry:{tid}:skip")])
    elif entry != "skip" and result is None:
        rows.append([InlineKeyboardButton("➕ Плюс", callback_data=f"res:{tid}:plus"),
                     InlineKeyboardButton("➖ Мінус", callback_data=f"res:{tid}:minus")])
    return InlineKeyboardMarkup(rows) if rows else None

async def detect_meta(photos: list):
    """Швидко визначає назву пари і таймфрейм кожного скріну. Повертає (pair, [таймфрейми]) або ("", [])."""
    try:
        text = await _ask_once(FALLBACK_MODEL or MODEL, [{"role": "user", "content": [
            {"type": "text", "text":
                f"Тут {len(photos)} скрінів графіка. Відповідай ОДНИМ рядком у форматі:\n"
                "НАЗВА ПАРИ | ТФ1, ТФ2, ...\n"
                "де ТФ — таймфрейм кожного скріну по черзі, як він підписаний на графіку "
                "(M15, M5, M3, M1 тощо). Без пояснень. Якщо чогось не видно — пиши НЕВІДОМО."},
            *[img_part(p) for p in photos]]}], max_tokens=2000)
    except Exception:
        log.exception("detect_meta failed")
        return "", []
    line = text.strip().splitlines()[0] if text.strip() else ""
    if "|" not in line:
        return "", []
    pair, tfs = line.split("|", 1)
    pair = pair.strip().strip(".")
    if not pair or "НЕВІДОМО" in pair.upper():
        pair = ""
    tfs = [t.strip().upper().replace(" ", "") for t in tfs.split(",") if t.strip()]
    return pair, tfs

def has_senior(tfs: list) -> bool:
    """Чи є старший таймфрейм: M15 (основний) або H1."""
    return any(t in ("M15", "15M", "15ХВ", "H1", "1H", "60M", "M60", "1Г", "Г1") for t in tfs)

def allowed(update: Update):
    return not ALLOWED or update.effective_user.id in ALLOWED

# ---------- команди ----------
async def start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    await update.message.reply_text(
        "Привіт! Я Ray 🐈‍⬛\n\n"
        "Надішли альбомом 3–6 скрінів ОДНІЄЇ пари: M15, M5, M3, M1.\n"
        "Я скажу:\n"
        "🟢 графік зрозумілий — тренд, напрям і ідея входу\n"
        "🟡 адекватно, але фаза неясна — за чим стежити\n"
        "🔴 шум — пропускаємо (повторно через 15 хв)\n\n"
        "Кнопка «📖 Детальніше» — повний розбір. Після вердикту можна зі мною обговорити пару.\n"
        "/stats — статистика за сьогодні, /new — почати з чистого аркуша.")

async def unblock(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """/unblock — знімає 15-хв паузу з усіх пар (наприклад, після хибної червоної)."""
    if not allowed(update):
        return
    cur = db.execute("DELETE FROM verdicts WHERE user_id=? AND verdict='ЧЕРВОНА' AND ts>=?",
                     (update.effective_user.id, time.time() - RED_COOLDOWN_SEC))
    db.commit()
    await update.message.reply_text(f"Паузу знято з пар: {cur.rowcount}. Можна надсилати скріни знову.")

async def new(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    sessions.pop(update.effective_chat.id, None)
    await update.message.reply_text("Чистий аркуш. Надсилай скріни наступної пари.")

def _pct(rows):
    """rows: список result ('plus'/'minus'). Повертає текст «N угод — X% плюсів»."""
    n = len(rows)
    if not n:
        return "немає даних"
    plus = sum(1 for r in rows if r == "plus")
    return f"{round(plus * 100 / n)}% плюсів ({plus}➕ {n - plus}➖, усього {n})"

async def stats(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    uid = update.effective_user.id
    lt = time.localtime()
    day_start = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1))
    c = dict(db.execute("""SELECT verdict, COUNT(*) FROM verdicts WHERE user_id=? AND ts>=?
                           GROUP BY verdict""", (uid, day_start)).fetchall())

    done = db.execute("""SELECT verdict, against, entry, result FROM trades
                         WHERE user_id=? AND result IS NOT NULL""", (uid,)).fetchall()
    skipped = db.execute("SELECT COUNT(*) FROM trades WHERE user_id=? AND entry='skip'",
                         (uid,)).fetchone()[0]
    pick = lambda cond: [r[3] for r in done if cond(r)]
    text = (
        f"📊 Сьогодні перевірено пар: {sum(c.values())}\n"
        f"🟢 {c.get('ЗЕЛЕНА', 0)}   🟡 {c.get('ЖОВТА', 0)}   🔴 {c.get('ЧЕРВОНА', 0)}\n\n"
        f"Угоди за весь час (з результатом): {len(done)}, пропущено: {skipped}\n\n"
        f"Як заходила:\n"
        f"✅ Після тригера: {_pct(pick(lambda r: r[2] == 'trigger'))}\n"
        f"⚡ Одразу: {_pct(pick(lambda r: r[2] == 'instant'))}\n\n"
        f"Тренд M15:\n"
        f"За трендом: {_pct(pick(lambda r: r[1] == 0))}\n"
        f"Проти тренду: {_pct(pick(lambda r: r[1] == 1))}\n\n"
        f"За кольором Ray:\n"
        f"🟢 {_pct(pick(lambda r: r[0] == 'ЗЕЛЕНА'))}\n"
        f"🟡 {_pct(pick(lambda r: r[0] == 'ЖОВТА'))}\n"
        f"🔴 {_pct(pick(lambda r: r[0] == 'ЧЕРВОНА'))}"
    )
    await update.message.reply_text(text)

# ---------- скріни ----------
async def on_photo(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    msg = update.message
    f = await (msg.photo[-1].get_file() if msg.photo else msg.document.get_file())
    data = bytes(await f.download_as_bytearray())

    chat_id = update.effective_chat.id
    p = pending.setdefault(chat_id, {"photos": [], "task": None})
    p["photos"].append(data)
    if p["task"]:
        p["task"].cancel()
    p["task"] = asyncio.create_task(flush_album(update, chat_id))

async def flush_album(update: Update, chat_id: int):
    try:
        await asyncio.sleep(ALBUM_WAIT_SEC)
    except asyncio.CancelledError:
        return
    photos = pending.pop(chat_id, {}).get("photos", [])
    if not photos:
        return
    try:
        await asyncio.wait_for(analyze(update, chat_id, photos), timeout=180)
    except asyncio.TimeoutError:
        await update.effective_chat.send_message("Gemini думає надто довго (понад 3 хв). Спробуй ще раз.")
    except Exception as e:
        log.exception("analyze failed")
        await update.effective_chat.send_message(
            f"Не вдалося зробити аналіз ({type(e).__name__}). Спробуй ще раз.\n\n"
            f"Деталі: {str(e)[:300]}")

async def quick_check(update: Update, prev: dict, photos: list):
    """Режим «стежу за M1»: 1–2 свіжі скріни звіряються з умовою з попереднього вердикту."""
    status = await update.effective_chat.send_message(f"👀 Звіряю з умовою по {prev['pair']}…")
    t0 = time.monotonic()
    mins = max(1, round((time.time() - prev["ts"]) / 60))
    messages = [
        {"role": "system", "content": CHECK_PROMPT},
        {"role": "user", "content": [
            {"type": "text", "text": f"Твій вердикт по {prev['pair']} ({mins} хв тому):\n{prev['text']}\n\n"
                                     f"Ось свіжі скріни. Умова вже є чи ще ні?"},
            *[img_part(p) for p in photos]]}]
    reply, used_model = await ask_ex(messages, max_tokens=3000)
    await send_long(update, (reply or "Не вдалося звірити — надішли скрін ще раз.")
                    + f"\n\n⚙️ {used_model}, {round(time.monotonic() - t0)} с", status)

async def analyze(update: Update, chat_id: int, photos: list):
    user_id = update.effective_user.id
    if len(photos) < MIN_SHOTS:
        prev = sessions.get(chat_id)
        if prev and prev.get("ts") and time.time() - prev["ts"] <= REPEAT_WINDOW_SEC and prev.get("text"):
            await quick_check(update, prev, photos)
        else:
            await update.effective_chat.send_message(
                f"Отримала {len(photos)} скрін(и). Потрібно хоча б {MIN_SHOTS}: M15 і два молодших.\n"
                f"(1–2 скріни я дивлюсь як швидку перевірку лише протягом 15 хв після вердикту.)")
        return
    if len(photos) > MAX_SHOTS:
        await update.effective_chat.send_message(
            f"Скрінів {len(photos)} — забагато. Надішли до {MAX_SHOTS}: M15, M5, M3, M1.")
        return

    status = await update.effective_chat.send_message("🔍 Дивлюсь пару…")
    t0 = time.monotonic()

    # Назву пари (для перевірки паузи) і повний аналіз запускаємо ОДНОЧАСНО
    intro = f"Ось {len(photos)} скрінів однієї пари. Зроби аналіз за чеклістом."
    prev = sessions.get(chat_id)
    if prev and prev.get("ts") and time.time() - prev["ts"] <= REPEAT_WINDOW_SEC and prev.get("text"):
        mins = max(1, round((time.time() - prev["ts"]) / 60))
        intro = (f"[Твій попередній вердикт по парі {prev['pair']} ({mins} хв тому):\n"
                 f"{prev['text']}\n"
                 f"Якщо на нових скрінах ТА САМА пара — це ПОВТОРНИЙ АНАЛІЗ: дій за розділом "
                 f"ПОВТОРНИЙ АНАЛІЗ. Якщо пара інша — ігноруй цей блок.]\n\n") + intro
    user_msg = {"role": "user", "content": [
        {"type": "text", "text": intro},
        *[img_part(p) for p in photos]]}
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, user_msg]
    pair_task = asyncio.create_task(detect_meta(photos))
    analysis_task = asyncio.create_task(ask_ex(messages))
    try:
        pair, tfs = await pair_task
        # Немає старшого (M15/H1) — аналіз не робимо і червону НЕ ставимо (інакше пара зависне на 15 хв)
        # Блокуємо, лише якщо швидка перевірка розпізнала КОЖЕН скрін (кількість збігається).
        # Якщо якийсь скрін вона пропустила — їй не віримо, рішення лишаємо повному аналізу.
        if (tfs and len(tfs) == len(photos) and "НЕВІДОМО" not in ",".join(tfs)
                and not has_senior(tfs)):
            analysis_task.cancel()
            await send_long(update, f"Бачу таймфрейми: {', '.join(tfs)}. Без M15 фазу не визначити — "
                                    "надішли альбом ще раз разом із M15, і я подивлюсь.", status)
            return
        if pair:
            left = red_left(user_id, pair)
            if left:  # пара ще на паузі — аналіз не потрібен
                analysis_task.cancel()
                await send_long(update, RED_COOLDOWN_TEXT.format(
                    pair=pair, minutes=max(1, round(left / 60))), status)
                return
            try:
                await status.edit_text(f"🔍 Дивлюсь {pair}…")
            except Exception:
                pass
        reply, used_model = await analysis_task
    finally:
        for t in (pair_task, analysis_task):
            if not t.done():
                t.cancel()

    verdict, vpair, clean = parse_verdict(reply)
    if verdict:
        vpair = vpair or pair
        left = red_left(user_id, vpair)
        if left:  # назва з аналізу збіглась із червоною парою, яку перша перевірка не впізнала
            await send_long(update, RED_COOLDOWN_TEXT.format(
                pair=vpair, minutes=max(1, round(left / 60))), status)
            return
        save_verdict(user_id, vpair, verdict)
        tid = new_trade(user_id, vpair, verdict, clean)
        sessions[chat_id] = {"pair": vpair, "verdict": verdict, "ts": time.time(), "text": clean,
                             "messages": messages + [{"role": "assistant", "content": reply}]}
    else:
        # бот попросив уточнення (немає H1, не видно пари тощо) — вердикту немає
        sessions.pop(chat_id, None)
    footer = f"\n\n⚙️ {used_model}, {round(time.monotonic() - t0)} с"
    await send_long(update, (clean or reply) + footer, status,
                    markup=trade_markup(tid) if verdict else None)

# ---------- розмова ----------
async def chat_reply(update: Update, chat_id: int, user_text: str):
    s = sessions.get(chat_id)
    await update.effective_chat.send_action(ChatAction.TYPING)
    note = (f"[Поточний вердикт по {s['pair']}: {s['verdict']}. У розмові його можна лише погіршити. "
            f"Якщо погіршуєш — почни відповідь рядком 'ВЕРДИКТ: <колір> | ПАРА: {s['pair']}'. "
            f"Інакше цей рядок не пиши.]\n\n")
    s["messages"].append({"role": "user", "content": note + user_text})

    # тримаємо системний промпт і скріни (перші 2 повідомлення) + останні репліки
    head, tail = s["messages"][:2], s["messages"][2:]
    s["messages"] = head + tail[-HISTORY_TURNS:]

    t0 = time.monotonic()
    try:
        reply, used_model = await ask_ex(s["messages"])
    except Exception as e:
        log.exception("chat failed")
        s["messages"].pop()
        await update.effective_chat.send_message(f"Не вдалося відповісти ({type(e).__name__}). Спробуй ще раз.")
        return

    verdict, _, clean = parse_verdict(reply)
    if verdict and RANK[verdict] > RANK[s["verdict"]]:
        s["verdict"] = verdict
        save_verdict(update.effective_user.id, s["pair"], verdict)
        icon = {"ЖОВТА": "🟡", "ЧЕРВОНА": "🔴"}[verdict]
        clean = f"{icon} Вердикт по {s['pair']} змінено: {verdict}\n\n" + clean
    s["messages"].append({"role": "assistant", "content": reply})
    await send_long(update, (clean or reply) + f"\n\n⚙️ {used_model}, {round(time.monotonic() - t0)} с")

async def on_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    chat_id = update.effective_chat.id
    if not sessions.get(chat_id):
        await update.message.reply_text("Спершу надішли альбом скрінів пари (M15, M5, M3, M1).")
        return
    await chat_reply(update, chat_id, update.message.text)

async def on_more(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """Кнопка «Детальніше» під вердиктом."""
    q = update.callback_query
    if not allowed(update):
        await q.answer()
        return
    chat_id = update.effective_chat.id
    try:
        tid = int((q.data or "").split(":")[1])
    except (IndexError, ValueError):
        tid = 0  # стара кнопка з попередньої версії бота
    row = get_trade(tid)
    s = sessions.get(chat_id)
    if not row or not s or pair_key(s["pair"]) != pair_key(row[1]):
        await q.answer("Ця пара вже неактуальна — надішли свіжі скріни.", show_alert=True)
        return
    await q.answer()
    is_scen = (q.data or "").startswith("scen:")
    col = "scen_used" if is_scen else "detail_used"
    db.execute(f"UPDATE trades SET {col}=1 WHERE id=?", (tid,))
    db.commit()
    try:
        await q.edit_message_reply_markup(reply_markup=trade_markup(tid))
    except Exception:
        pass
    await chat_reply(update, chat_id, SCENARIO_REQUEST if is_scen else DETAIL_REQUEST)

async def on_trade_button(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """Кнопки «як зайшла» і «результат»."""
    q = update.callback_query
    if not allowed(update):
        await q.answer()
        return
    kind, tid, value = (q.data or "").split(":")
    tid = int(tid)
    if not get_trade(tid):
        await q.answer("Угоду не знайдено.")
        return
    if kind == "entry":
        db.execute("UPDATE trades SET entry=? WHERE id=?", (value, tid))
        note = {"trigger": "Записала: після тригера. Як закінчилась?",
                "instant": "Записала: одразу. Як закінчилась?",
                "skip": "Записала: не заходила."}[value]
    else:
        db.execute("UPDATE trades SET result=? WHERE id=?", (value, tid))
        note = "Записала ➕" if value == "plus" else "Записала ➖"
    db.commit()
    await q.answer(note)
    try:
        await q.edit_message_reply_markup(reply_markup=trade_markup(tid))
    except Exception:
        pass

def main():
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("new", new))
    app.add_handler(CommandHandler("stats", stats))
    app.add_handler(CommandHandler("unblock", unblock))
    app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, on_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_handler(CallbackQueryHandler(on_more, pattern=r"^(more|scen):"))
    app.add_handler(CallbackQueryHandler(on_trade_button, pattern=r"^(entry|res):"))
    log.info("Filter bot started, model=%s, thinking=%s, db=%s", MODEL, THINKING, DB_PATH)
    app.run_polling()

if __name__ == "__main__":
    main()
