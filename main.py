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

from prompts import SYSTEM_PROMPT, RED_COOLDOWN_TEXT, DETAIL_REQUEST

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("filter-bot")

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
THINKING = os.environ.get("GEMINI_THINKING", "low").strip().lower()
ALLOWED = {int(x) for x in os.environ.get("ALLOWED_USERS", "").replace(" ", "").split(",") if x}
DATA_DIR = os.environ.get("DATA_DIR", "/data")

RED_COOLDOWN_SEC = 15 * 60   # скільки чекати після червоної
ALBUM_WAIT_SEC = 2.5         # скільки чекати решту фото альбому
MIN_SHOTS, MAX_SHOTS = 3, 6
HISTORY_TURNS = 12           # скільки останніх реплік розмови пам'ятати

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
VERDICT_RE = re.compile(r"ВЕРДИКТ:\s*(ЗЕЛЕНА|ЖОВТА|ЧЕРВОНА)\s*\|\s*ПАРА:\s*(.+)", re.I)

def parse_verdict(text):
    m = VERDICT_RE.search(text)
    if not m:
        return None, None, text
    clean = VERDICT_RE.sub("", text, count=1).strip()
    return m.group(1).upper(), m.group(2).strip(), clean

def img_part(data: bytes):
    b64 = base64.b64encode(data).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}

async def ask(messages, max_tokens=8000, thinking=None):
    # Нові моделі Gemini спершу «думають», і це думання теж рахується в max_tokens.
    # Тому ліміт великий. Глибина думання — змінна GEMINI_THINKING (low — як у Мії).
    # Різні моделі підтримують різні значення (напр. Gemini 3 не приймає "none"),
    # тому якщо модель відхиляє запит — пробуємо "low", а потім зовсім без параметра.
    effort = thinking or THINKING
    tries = [effort] + [e for e in ("low", None) if e != effort]
    last_err = None
    for e in tries:
        kwargs = dict(model=MODEL, messages=messages, max_tokens=max_tokens, temperature=0.3)
        if e:
            kwargs["reasoning_effort"] = e
        try:
            r = await ai.chat.completions.create(**kwargs)
            break
        except BadRequestError as err:
            log.warning("Gemini відхилив reasoning_effort=%s: %s", e, err)
            last_err = err
    else:
        raise last_err
    text = (r.choices[0].message.content or "").strip()
    if not text:
        log.warning("empty reply, finish_reason=%s", r.choices[0].finish_reason)
    return text

async def send_long(update: Update, text: str, status=None, markup=None):
    """Надсилає відповідь. Якщо є статус-повідомлення («Дивлюсь…») — замінює його першим шматком.
    Кнопки (markup) чіпляються до останнього шматка."""
    if not text:
        text = "Модель повернула порожню відповідь. Спробуй надіслати скріни ще раз."
    chunks = [text[i:i + 4000] for i in range(0, len(text), 4000)]
    if status is not None:
        try:
            await status.edit_text(chunks[0], reply_markup=markup if len(chunks) == 1 else None)
            chunks = chunks[1:]
        except Exception:
            pass
    for i, c in enumerate(chunks):
        await update.effective_chat.send_message(c, reply_markup=markup if i == len(chunks) - 1 else None)

def detail_button(pair: str):
    return InlineKeyboardMarkup([[InlineKeyboardButton(
        "📖 Детальніше", callback_data=f"more:{pair_key(pair)}"[:64])]])

async def detect_meta(photos: list):
    """Швидко визначає назву пари і таймфрейм кожного скріну. Повертає (pair, [таймфрейми]) або ("", [])."""
    try:
        text = await ask([{"role": "user", "content": [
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

async def new(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    sessions.pop(update.effective_chat.id, None)
    await update.message.reply_text("Чистий аркуш. Надсилай скріни наступної пари.")

async def stats(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    lt = time.localtime()
    day_start = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1))
    rows = db.execute("""SELECT verdict, COUNT(*) FROM verdicts WHERE user_id=? AND ts>=?
                         GROUP BY verdict""", (update.effective_user.id, day_start)).fetchall()
    c = dict(rows)
    await update.message.reply_text(
        f"Сьогодні перевірено пар: {sum(c.values())}\n"
        f"🟢 {c.get('ЗЕЛЕНА', 0)}   🟡 {c.get('ЖОВТА', 0)}   🔴 {c.get('ЧЕРВОНА', 0)}")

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
        await update.effective_chat.send_message(f"Не вдалося зробити аналіз ({type(e).__name__}). Спробуй ще раз.")

async def analyze(update: Update, chat_id: int, photos: list):
    user_id = update.effective_user.id
    if len(photos) < MIN_SHOTS:
        await update.effective_chat.send_message(
            f"Отримала {len(photos)} скрін(и). Потрібно хоча б {MIN_SHOTS}: M15 і два молодших.")
        return
    if len(photos) > MAX_SHOTS:
        await update.effective_chat.send_message(
            f"Скрінів {len(photos)} — забагато. Надішли до {MAX_SHOTS}: M15, M5, M3, M1.")
        return

    status = await update.effective_chat.send_message("🔍 Дивлюсь пару…")

    # Назву пари (для перевірки паузи) і повний аналіз запускаємо ОДНОЧАСНО
    user_msg = {"role": "user", "content": [
        {"type": "text", "text": f"Ось {len(photos)} скрінів однієї пари. Зроби аналіз за чеклістом."},
        *[img_part(p) for p in photos]]}
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, user_msg]
    pair_task = asyncio.create_task(detect_meta(photos))
    analysis_task = asyncio.create_task(ask(messages))
    try:
        pair, tfs = await pair_task
        # Немає старшого (M15/H1) — аналіз не робимо і червону НЕ ставимо (інакше пара зависне на 15 хв)
        if tfs and "НЕВІДОМО" not in ",".join(tfs) and not has_senior(tfs):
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
        reply = await analysis_task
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
        sessions[chat_id] = {"pair": vpair, "verdict": verdict,
                             "messages": messages + [{"role": "assistant", "content": reply}]}
    else:
        # бот попросив уточнення (немає H1, не видно пари тощо) — вердикту немає
        sessions.pop(chat_id, None)
    await send_long(update, clean or reply, status,
                    markup=detail_button(vpair) if verdict else None)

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

    try:
        reply = await ask(s["messages"])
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
    await send_long(update, clean or reply)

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
    s = sessions.get(chat_id)
    key = (q.data or "").split(":", 1)[-1]
    if not s or pair_key(s["pair"]) != key:
        await q.answer("Ця пара вже неактуальна — надішли свіжі скріни.", show_alert=True)
        return
    await q.answer()
    try:
        await q.edit_message_reply_markup(reply_markup=None)  # прибираємо кнопку, щоб не тиснути двічі
    except Exception:
        pass
    await chat_reply(update, chat_id, DETAIL_REQUEST)

def main():
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("new", new))
    app.add_handler(CommandHandler("stats", stats))
    app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, on_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_handler(CallbackQueryHandler(on_more, pattern=r"^more:"))
    log.info("Filter bot started, model=%s, thinking=%s, db=%s", MODEL, THINKING, DB_PATH)
    app.run_polling()

if __name__ == "__main__":
    main()
