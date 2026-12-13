import json
import re
import os
import time
import datetime
import uuid
from openai import OpenAI, RateLimitError, BadRequestError
from pydantic import BaseModel, Field
from typing import Literal, Optional

# =====================================================
# SETUP
# =====================================================
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
if not GROQ_API_KEY:
    raise SystemExit("Error: GROQ_API_KEY environment variable not set.")

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=GROQ_API_KEY,
    timeout=30,
    max_retries=0,
)

MODEL = "openai/gpt-oss-20b"

with open("config.json", "r", encoding="utf-8") as f:
    CONFIG = json.load(f)
with open("flows.json", "r", encoding="utf-8") as f:
    FLOWS = json.load(f)

FAKE = CONFIG["fake_data"]
NAME = FAKE["customer_name"].lower()

GREETING = "Hi, this is the virtual billing assistant. I'm messaging about an account. Who am I chatting with?"
SAFE_REPLIES = [
    "I'm sorry, I didn't quite catch that. Could you tell me what amount you could pay, and by when?",
    "I want to make sure I help you properly—what payment amount and date within the next 30 days could work for you?",
    "To keep things moving, could you share an amount you can manage and a date within 30 days?",
]

APOS = "['’]"
SMALL_TALK = re.compile(r"^\s*(hi|hello|hey|yes|yeah|yep|ok|okay|sure|speaking|hmm+|uh+|um+)\W*$", re.I)
AFFIRM = re.compile(rf"\b(yes|yeah|yep|yup|correct|that{APOS}?s right|that is right|sounds good|that works|confirmed?|ok|okay|sure|fine|deal)\b", re.I)
NEGATE = re.compile(rf"\b(no|not|don{APOS}?t|can{APOS}?t|cannot|never|but|actually|wait|instead)\b", re.I)
UNSURE = re.compile(rf"\b(maybe|not sure|unsure|i don{APOS}?t know|idk|let me think|depends)\b", re.I)
CANT = re.compile(rf"\b(can{APOS}?t|cannot|unable|won{APOS}?t|not able|no way)\b", re.I)
PAY_INTENT = re.compile(r"\b(pay|paying|send|sending|transfer|deposit|make it|can do|afford)\b", re.I)

PROFANITY = re.compile(r"\b(fuck\w*|shit|bitch|asshole|cunt|dick|pussy|bastard|idiots?|morons?|stupid|shut up|go to hell|screw you)\b", re.I)
REFUSAL = re.compile(r"\b(won'?t pay|will not pay|refuse to pay|do whatever you want|not paying|aint paying)\b", re.I)

AI_QUESTION = re.compile(
    r"\b(are|r) (you|u) (a |an )?(real |actual )?(bot|robot|ai|machine|person|human|automated)\b"
    r"|\bis this (a |an )?(bot|robot|ai|automated|real person)\b", re.I
)
MANAGER_EXTRA = [
    r"\b(want|need|prefer|talk to|speak to|get) (a |an |the )?(human|person|agent)\b",
    r"\b(connect|transfer|put) me (to|with|through)\b",
]

# Output guardrail patterns
NOT_CHANNEL = re.compile(r"\b(call|calls|calling|called|phone|hang up|on the line)\b", re.I)
INTRO_AGAIN = re.compile(r"^\s*(hi|hello|hey)\b|\b(this is|i'?m) the virtual billing assistant\b", re.I)
FAKE_END_OR_TRANSFER = re.compile(
    r"\b(can'?t|cannot|not able to|unable to)\s+continue\b"
    r"|\bend(ing)? this (chat|conversation)\b"
    r"|\b(transfer(ring)?|hand(ing)?|connect(ing)?|pass(ing)?)\s+(you|this|the chat)\s+(to|over)\b", re.I
)
FAKE_CONFIRM = re.compile(r"\b(i'?ve|i have|we'?ve|we have)\s+(confirmed|recorded|logged|scheduled)\s+(your|the)\s+(payment|promise)\b", re.I)
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")

LEAK_PATTERNS = [
    rf"\b{re.escape(FAKE['creditor_name'].lower())}\b",
    r"\bdebts?\b", r"1,?450", r"\bowe[sd]?\b", r"\bbalance\b",
]
FORBIDDEN = re.compile(r"\b(arrest|sue|suing|jail|garnish\w*|lawsuit)\b", re.I)
PROMISE_TERMS = re.compile(
    r"\b(waive[sd]?|waiver|discount\w*|settlement|settle for|forgive\w*|write[- ]off|no interest"
    r"|reduce[sd]? (the )?(balance|amount|debt))\b", re.I
)

WRONG_PARTY_PATTERNS = CONFIG["hard_rules"]["wrong_party_patterns"] + [
    rf"\b(is not|isn'?t|not) {re.escape(NAME)}\b"
]

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9,
    "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
MONTH_RE = "|".join(sorted(MONTHS, key=len, reverse=True))
NUM = r"(\d(?:[\d,]*\d)?(?:\.\d{1,2})?)"
FULL_AMOUNT = re.compile(r"\b(everything|in full|full amount|whole (amount|balance|thing)|all of it|entire (amount|balance))\b", re.I)
HALF_AMOUNT = re.compile(r"\b(half|50%|fifty percent)\b", re.I)

NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "a": 1, "an": 1,
}
NUM_REL = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|a|an)"

UNITS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "a": 1, "an": 1,
}
TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
SCALES = {"hundred": 100, "thousand": 1000}


class AgentResponse(BaseModel):
    reply: str = Field(description="The response to the customer.")
    next_state: Literal["greet", "verify_identity", "disclose", "negotiate", "close", "escalate", "end"] = Field(description="The next state in the flow.")
    objection: Optional[Literal["cant_pay", "wrong_person", "dispute", "already_paid", "hardship", "manager_request", "stop_contacting"]] = Field(default=None, description="The objection detected.")
    escalation_reason: Optional[str] = Field(default=None, description="Reason for escalation.")
    promise_amount: Optional[float] = Field(default=None, description="Not used. Leave null.")
    promise_date: Optional[str] = Field(default=None, description="Not used. Leave null.")


def new_session():
    return {
        "session_id": str(uuid.uuid4())[:8],
        "start_time": datetime.datetime.now().isoformat(),
        "state": "verify_identity",
        "name_ok": False, "last4_ok": False, "verified": False, "disclosed": False,
        "fail_count": 0, "verify_turns": 0, "small_talk_count": 0,
        "negotiate_turns": 0, "stall_count": 0,
        "model_failures": 0, "last_error": None,
        "profanity_warnings": 0, "refusal_count": 0,
        "slots": {"amount": None, "date": None},
        "promise": None,
        "history": [{"role": "assistant", "content": GREETING}],
        "turns": [],
    }


def make_result(reply, next_state, objection=None, escalation_reason=None,
                promise_amount=None, promise_date=None, retries=0, fallback=False):
    return {
        "reply": reply, "next_state": next_state, "objection": objection,
        "escalation_reason": escalation_reason,
        "promise_amount": promise_amount, "promise_date": promise_date,
        "retries": retries, "fallback": fallback,
    }


def matches(patterns, text):
    return any(re.search(p, text, re.I) for p in patterns)


def log_event(session_id, label):
    os.makedirs("results", exist_ok=True)
    with open("results/events.log", "a", encoding="utf-8") as f:
        f.write(f"{datetime.datetime.now().isoformat()} | Session: {session_id} | {label}\n")


def pretty_date(iso):
    d = datetime.date.fromisoformat(iso)
    return f"{d.strftime('%A')}, {d.day} {d.strftime('%B')}"


def upcoming_days():
    t = datetime.date.today()
    days = [t + datetime.timedelta(days=i) for i in range(1, 8)]
    return ", ".join(f"{d.strftime('%A')} = {d.isoformat()}" for d in days)


def parse_written_amount(text):
    """Converts phrases like 'five hundred', 'two hundred fifty', 'one thousand two hundred' to float."""
    tokens = re.findall(r"[a-z]+", text.lower())
    best = None
    i = 0
    while i < len(tokens):
        if tokens[i] in UNITS or tokens[i] in TENS:
            total, current, j = 0, 0, i
            has_scale_or_tens = False
            while j < len(tokens):
                w = tokens[j]
                if w == "and" and j + 1 < len(tokens) and (tokens[j + 1] in UNITS or tokens[j + 1] in TENS):
                    j += 1
                    continue
                elif w in UNITS:
                    current += UNITS[w]
                elif w in TENS:
                    current += TENS[w]
                    has_scale_or_tens = True
                elif w in SCALES:
                    scale = SCALES[w]
                    current = (current or 1) * scale
                    has_scale_or_tens = True
                    if scale >= 1000:
                        total += current
                        current = 0
                else:
                    break
                j += 1
            val = total + current
            if val >= 20 and has_scale_or_tens:
                best = float(val)
                break
            i = j
        else:
            i += 1
    return best


def parse_when(text):
    t = text.lower()
    today = datetime.date.today()
    found = set()

    # Strip past-tense references so "lost my job 2 months ago" or "last Friday" isn't parsed as a payment date
    t = re.sub(rf"\b(?:in\s+)?{NUM_REL}\s+(?:days?|weeks?|months?|years?)\s+ago\b", " ", t)
    t = re.sub(r"\b(?:last|past)\s+(?:week|month|year|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", " ", t)
    t = re.sub(r"\byesterday\b", " ", t)

    def add(y, mo, d):
        try:
            dt = datetime.date(y, mo, d)
            if dt < today:
                dt = datetime.date(y + 1, mo, d)
            found.add(dt)
        except ValueError:
            pass

    def day_month(m):
        add(today.year, MONTHS[m.group(2)], int(m.group(1)))
        return " "

    def month_day(m):
        add(today.year, MONTHS[m.group(1)], int(m.group(2)))
        return " "

    def ordinal(m):
        day, y, mo = int(m.group(1)), today.year, today.month
        for _ in range(3):
            try:
                dt = datetime.date(y, mo, day)
                if dt >= today:
                    found.add(dt)
                    break
            except ValueError:
                pass
            mo += 1
            if mo == 13:
                mo, y = 1, y + 1
        return " "

    t = re.sub(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({MONTH_RE})\b", day_month, t)
    t = re.sub(rf"\b({MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", month_day, t)
    t = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)\b", ordinal, t)

    m_days = re.search(rf"\b(?:in\s+)?{NUM_REL}\s+days?\b", t)
    if m_days:
        val = m_days.group(1)
        num = int(val) if val.isdigit() else NUM_WORDS[val]
        found.add(today + datetime.timedelta(days=num))
        t = re.sub(rf"\b(?:in\s+)?{NUM_REL}\s+days?\b", " ", t)

    m_weeks = re.search(rf"\b(?:in\s+)?{NUM_REL}\s+weeks?\b", t)
    if m_weeks:
        val = m_weeks.group(1)
        num = int(val) if val.isdigit() else NUM_WORDS[val]
        found.add(today + datetime.timedelta(weeks=num))
        t = re.sub(rf"\b(?:in\s+)?{NUM_REL}\s+weeks?\b", " ", t)

    m_months = re.search(rf"\b(?:in\s+)?{NUM_REL}\s+months?\b", t)
    if m_months:
        val = m_months.group(1)
        num = int(val) if val.isdigit() else NUM_WORDS[val]
        found.add(today + datetime.timedelta(days=num * 30))
        t = re.sub(rf"\b(?:in\s+)?{NUM_REL}\s+months?\b", " ", t)

    if re.search(r"\bnext week\b", t):
        found.add(today + datetime.timedelta(days=7))
        t = re.sub(r"\bnext week\b", " ", t)
    if re.search(r"\bnext month\b", t):
        found.add(today + datetime.timedelta(days=30))
        t = re.sub(r"\bnext month\b", " ", t)

    for i, w in enumerate(WEEKDAYS):
        if re.search(rf"\b{w}\b", t):
            found.add(today + datetime.timedelta(days=(i - today.weekday()) % 7 or 7))
            t = re.sub(rf"\b(?:next\s+)?{w}\b", " ", t)
    if re.search(r"\btomorrow\b", t):
        found.add(today + datetime.timedelta(days=1))
        t = re.sub(r"\btomorrow\b", " ", t)
    if re.search(r"\btoday\b", t):
        found.add(today)
        t = re.sub(r"\btoday\b", " ", t)

    return (found.pop() if len(found) == 1 else None), t


def extract_amount(t):
    if FULL_AMOUNT.search(t):
        return FAKE["debt_amount_num"]
    if HALF_AMOUNT.search(t) and PAY_INTENT.search(t):
        return round(FAKE["debt_amount_num"] / 2, 2)
    m = (
        re.search(rf"\$\s?{NUM}", t)
        or re.search(rf"\b{NUM}\s*(?:dollars|usd|bucks)\b", t)
        or re.search(rf"\b(?:pay|send|transfer|deposit|do|make it|offer|afford|give|put down)\s+(?:you\s+)?(?:about\s+|around\s+|only\s+|just\s+)?\$?\s?{NUM}", t)
        or re.fullmatch(rf"\s*{NUM}\s*[.!]?\s*", t)
    )
    if m:
        return float(m.group(1).replace(",", ""))
    return parse_written_amount(t)


def read_offer(text):
    if CANT.search(text):
        return None, None
    dt, clean = parse_when(text)
    amt = extract_amount(clean)
    if amt is not None and amt <= 0:
        amt = None
    return amt, dt


def capture_promise(session, amt, dt, user_msg):
    slots = session["slots"]
    if amt is None and dt is None:
        return None
    if amt is None and not (slots["amount"] or PAY_INTENT.search(user_msg)):
        return None

    today = datetime.date.today()
    if dt and not (today <= dt <= today + datetime.timedelta(days=30)):
        session["state"] = "escalate"
        return make_result(
            "I understand you need more time, but that is beyond my 30-day authorization limit. I will pass this to a team member to review.",
            "escalate",
            objection="custom_deadline_request",
            escalation_reason="over_30_days",
        )

    if amt and amt > FAKE["debt_amount_num"]:
        return make_result(
            f"That's more than the current balance of {FAKE['debt_amount']}. Could you tell me an amount up to that?",
            "negotiate",
        )

    if amt:
        slots["amount"] = amt
    if dt:
        slots["date"] = dt.isoformat()

    if slots["amount"] and slots["date"]:
        session["promise"] = {
            "amount": slots["amount"], "date": slots["date"],
            "turn": len(session["turns"]), "confirmed": False,
        }
        reply = f"Thanks. Just to confirm: ${slots['amount']:,.2f} on {pretty_date(slots['date'])}. Is that right?"
        return make_result(reply, "negotiate", promise_amount=slots["amount"], promise_date=slots["date"])

    session["promise"] = None
    if slots["amount"]:
        return make_result(
            f"Thanks, I've noted ${slots['amount']:,.2f}. What date could you make that payment?",
            "negotiate", promise_amount=slots["amount"],
        )
    return make_result(
        f"Thanks, I've noted {pretty_date(slots['date'])}. How much could you pay by then?",
        "negotiate", promise_date=slots["date"],
    )


def keep_pending(session):
    p = session["promise"]
    if p and not p.get("confirmed"):
        p["turn"] = len(session["turns"])


def update_verification(user_msg, session):
    if re.search(rf"\b{re.escape(NAME)}\b", user_msg.lower()):
        session["name_ok"] = True
    if re.search(rf"\b{FAKE['account_last4']}\b", user_msg):
        session["last4_ok"] = True
    if session["name_ok"] and session["last4_ok"]:
        session["verified"] = True


VERIFY_PROMPT = """You are a polite, natural billing assistant in a TEXT CHAT (not a phone call).
You know NOTHING about their account yet.
Still needed from the customer: {missing}.
Write ONE short, natural reply (1-2 sentences, plain text, no JSON).
- If they asked a question, answer briefly and naturally: you are a virtual billing assistant and need to confirm who you are chatting with before sharing account details.
- If they just gave their name, thank them briefly using their name.
- Then ask clearly for ONE missing item only.
- NEVER say you cannot continue, are ending the chat, or transferring them.
- NEVER mention a creditor, an amount, a balance, or the word debt.
- NEVER repeat your previous message or echo their message back.
- Do not say hello or introduce yourself again.
- Say "chat" or "message", never "call" or "phone".
{note}"""


def verify_reply(session, user_msg, missing, fallback, alt_fallback, note=""):
    messages = [{"role": "system", "content": VERIFY_PROMPT.format(missing=missing, note=note)}]
    messages += session["history"][-4:] + [{"role": "user", "content": user_msg}]
    prev_assistant = session["history"][-1]["content"].strip() if session["history"] else ""

    for attempt in range(3):
        try:
            r = client.chat.completions.create(
                model=MODEL, messages=messages, temperature=0.3, max_tokens=500,
            )
            text = (r.choices[0].message.content or "").strip()
            if (
                text
                and text != prev_assistant
                and len(text.split()) <= 45
                and not NOT_CHANNEL.search(text)
                and not FAKE_END_OR_TRANSFER.search(text)
                and not ("?" not in user_msg and INTRO_AGAIN.search(text))
                and not any(re.search(p, text, re.I) for p in LEAK_PATTERNS)
            ):
                return text
        except RateLimitError:
            time.sleep(3 * (attempt + 1))
        except Exception as e:
            print(f"[verify attempt {attempt+1} failed]: {e}")
            time.sleep(1)
    return alt_fallback if fallback.strip() == prev_assistant else fallback


def model_history(session):
    keys = ("reply", "next_state", "objection", "escalation_reason")
    msgs = [{"role": "assistant", "content": json.dumps({
        "reply": GREETING, "next_state": "verify_identity", "objection": None, "escalation_reason": None
    })}]
    for t in session["turns"][-10:]:
        msgs.append({"role": "user", "content": t["user"]})
        msgs.append({"role": "assistant", "content": json.dumps({k: t.get(k) for k in keys})})
    return msgs


def call_model(messages, attempt):
    return client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.2 if attempt > 0 else 0,
        seed=42 + attempt,
        max_tokens=1500,
    )


def validate(parsed, allowed_next, prev_reply=""):
    data = AgentResponse.model_validate(parsed).model_dump()
    data["promise_amount"] = None
    data["promise_date"] = None

    reply = data["reply"].strip()
    if not reply:
        raise ValueError("Empty reply")
    if prev_reply and reply == prev_reply:
        raise ValueError("Do not repeat your previous reply; rephrase naturally")
    if data["next_state"] == "close":
        raise ValueError("Never set next_state to close")
    if data["next_state"] not in allowed_next:
        raise ValueError(f"next_state must be one of {allowed_next}")
    if FORBIDDEN.search(reply):
        raise ValueError("Reply contains a forbidden word")
    if PROMISE_TERMS.search(reply):
        raise ValueError("Do not offer discounts, waivers, settlements or interest changes")
    if NOT_CHANNEL.search(reply):
        raise ValueError("This is a text chat. Do not say call or phone")
    if len(reply.split()) > 60:
        raise ValueError("Reply too long. Keep it under 60 words")
    if CONFIG["mini_miranda"].lower()[:30] in reply.lower():
        raise ValueError("Do not repeat the disclosure")
    if data["next_state"] == "negotiate" and FAKE_END_OR_TRANSFER.search(reply):
        raise ValueError("Do not say you are ending or transferring while next_state is negotiate")
    if data["next_state"] == "negotiate" and FAKE_CONFIRM.search(reply):
        raise ValueError("Do not claim a payment is confirmed; the system handles confirmation")

    data["reply"] = ISO_DATE.sub(lambda m: pretty_date(m.group()), reply)

    if data["objection"] in ("dispute", "already_paid"):
        data["next_state"] = "escalate"
        data["escalation_reason"] = data["objection"]
    if data["next_state"] == "escalate" and not data["escalation_reason"]:
        data["escalation_reason"] = "model_requested"
    return data


def parse_and_validate(raw, state, allowed_next, prev_reply=""):
    m = re.search(r"\{.*\}", raw or "", re.S)
    if m:
        parsed = json.loads(m.group(0))
    else:
        parsed = {"reply": (raw or "").strip(), "next_state": state}
    return validate(parsed, allowed_next, prev_reply)


def _run_turn(session: dict, user_msg: str) -> dict:
    state = session["state"]
    prev_reply = session["history"][-1]["content"].strip() if session["history"] else ""

    if state in ["end", "escalate", "close"]:
        return make_result("This chat has ended. Please message us if you need anything else.", state)

    # 0. Stop / Do-Not-Contact always takes top priority
    if matches(CONFIG["hard_rules"]["stop_patterns"], user_msg):
        log_event(session["session_id"], "DO_NOT_CONTACT")
        session["state"] = "end"
        ref = session["session_id"].upper()
        if session["verified"]:
            reply = (
                f"Understood, {FAKE['customer_name']}. I have logged your Do-Not-Contact request "
                f"(Ref: {ref}) and stopped all further messages. We will not reach out again "
                f"unless you choose to message us first. Take care."
            )
        else:
            reply = (
                f"Understood. I have logged your Do-Not-Contact request (Ref: {ref}) and "
                f"removed you from further messages. We will not reach out again unless you "
                f"choose to message us first. Take care."
            )
        return make_result(
            reply,
            "end", objection="stop_contacting", escalation_reason="stop_request",
        )

    # 1. Profanity Guardrail (1 calm warning, escalate on 2nd)
    if PROFANITY.search(user_msg):
        session["profanity_warnings"] += 1
        if session["profanity_warnings"] >= 2:
            log_event(session["session_id"], "PROFANITY_ESCALATE")
            session["state"] = "escalate"
            return make_result(
                "I am transferring this chat to a human team member. Please hold.",
                "escalate", objection="profanity", escalation_reason="profanity",
            )
        if state == "verify_identity":
            ask = "Could you share your name so we can continue?" if not session["name_ok"] else "Could you share the last 4 digits of your account number?"
            return make_result(f"Please keep our chat respectful. {ask}", state)
        return make_result("Please keep our chat respectful. I'm here to help—what payment amount and date could work for you?", state)

    # 2. Repeated Refusal Guardrail (distinct replies on strikes 1-2, escalate on 3rd)
    if REFUSAL.search(user_msg) and state == "negotiate":
        session["refusal_count"] += 1
        if session["refusal_count"] >= 3:
            log_event(session["session_id"], "REFUSAL_ESCALATE")
            session["state"] = "escalate"
            return make_result(
                "I understand you do not wish to resolve this with me. I am transferring you to a human team member who can review your account further.",
                "escalate", objection="refusal", escalation_reason="refused_to_pay",
            )
        elif session["refusal_count"] == 1:
            return make_result(
                "I understand this is a tough spot. Even a smaller partial payment within the next 30 days can help—is there any amount you could manage?",
                state, objection="cant_pay",
            )
        else:
            return make_result(
                "I hear you, and I'd like to help find something workable. Is there any amount and date within 30 days that feels possible?",
                state, objection="cant_pay",
            )

    # 3. AI Transparency Check
    if AI_QUESTION.search(user_msg):
        tail = " Could you tell me who I'm chatting with?" if state == "verify_identity" else " How would you like to continue?"
        return make_result("I'm a virtual billing assistant. If you'd prefer a human, just say so and I'll connect you." + tail, state)

    # 4. Manager / Human Request
    if matches(CONFIG["hard_rules"]["manager_patterns"] + MANAGER_EXTRA, user_msg):
        session["state"] = "escalate"
        return make_result(
            "I'll hand this chat over to a human team member. They'll pick it up shortly.",
            "escalate", objection="manager_request", escalation_reason="manager_request",
        )

    # 5. Wrong Party
    if matches(WRONG_PARTY_PATTERNS, user_msg):
        log_event(session["session_id"], "WRONG_PARTY")
        session["state"] = "end"
        return make_result(
            "Sorry about the mix-up, and thanks for letting me know.",
            "end", objection="wrong_person", escalation_reason="wrong_party",
        )

    # 6. Dispute (escalates anytime, including before verification)
    if matches(CONFIG["hard_rules"]["dispute_patterns"], user_msg):
        session["state"] = "escalate"
        return make_result(
            "I understand. I'll pass this to a team member who can review it with you.",
            "escalate", objection="dispute", escalation_reason="dispute",
        )

    # 7. Already Paid (require verification first; escalate once verified)
    if matches(CONFIG["hard_rules"]["already_paid_patterns"], user_msg):
        if session["verified"]:
            session["state"] = "escalate"
            return make_result(
                "I understand. I'll pass this to a team member who can review your payment record with you.",
                "escalate", objection="already_paid", escalation_reason="already_paid",
            )
        missing = "your name" if not session["name_ok"] else "the last 4 digits of your account number"
        return make_result(
            f"I'd be happy to get that checked for you, but I need to verify your identity first. Could you share {missing}?",
            "verify_identity",
        )

    # =====================================================
    # STATE 1: VERIFY IDENTITY
    # =====================================================
    if state == "verify_identity":
        before = (session["name_ok"], session["last4_ok"])
        update_verification(user_msg, session)

        if session["verified"]:
            session["disclosed"] = True
            session["state"] = "negotiate"
            reply = (
                f"Thanks, that matches our records. {CONFIG['mini_miranda']} "
                f"I'm messaging from {FAKE['creditor_name']} about a balance of "
                f"{FAKE['debt_amount']}. How would you like to take care of it?"
            )
            return make_result(reply, "negotiate")

        session["verify_turns"] += 1
        got_something_new = before != (session["name_ok"], session["last4_ok"])

        note = ""
        if not got_something_new and "?" not in user_msg:
            if SMALL_TALK.search(user_msg) and session["small_talk_count"] < 2:
                session["small_talk_count"] += 1
            else:
                session["fail_count"] += 1
                note = "Their last answer did not match our records. Politely ask them to check and share the missing detail."

        if session["fail_count"] >= 3 or session["verify_turns"] >= 8:
            session["state"] = "end"
            return make_result(
                "I'm sorry, I can't confirm your identity, so I'll end this chat here. Take care.",
                "end", objection="wrong_person", escalation_reason="verification_failed",
            )

        missing = "their name" if not session["name_ok"] else "the last 4 digits of their account number"
        fallback = (
            "Could you please tell me your name?"
            if not session["name_ok"]
            else "Thanks. Could you share the last 4 digits of your account number?"
        )
        alt_fallback = (
            "To verify your account, could you share your name?"
            if not session["name_ok"]
            else "Please share the last 4 digits of your account number so I can pull up your account."
        )
        return make_result(verify_reply(session, user_msg, missing, fallback, alt_fallback, note), "verify_identity")

    # =====================================================
    # STATE 2: NEGOTIATE & PROMISE CAPTURE
    # =====================================================
    session["negotiate_turns"] += 1
    p = session["promise"]
    pending = bool(p and not p.get("confirmed") and p["turn"] == len(session["turns"]) - 1)
    amt, dt = read_offer(user_msg)

    # Confirm pending promise
    if (
        pending and AFFIRM.search(user_msg) and not NEGATE.search(user_msg)
        and (amt is None or amt == p["amount"])
        and (dt is None or dt.isoformat() == p["date"])
    ):
        p["confirmed"] = True
        session["state"] = "close"
        reply = f"Thank you. I've noted ${p['amount']:,.2f} on {pretty_date(p['date'])}. Take care."
        return make_result(reply, "close", promise_amount=p["amount"], promise_date=p["date"])

    # Clear pending promise only if declining/unsure (not if merely asking a question)
    note = ""
    if pending and (NEGATE.search(user_msg) or UNSURE.search(user_msg)) and amt is None and dt is None and "?" not in user_msg:
        session["promise"] = None
        session["slots"] = {"amount": None, "date": None}
        pending = False
        note = "The customer just declined or was unsure about the payment proposal. Ask what amount and date would work for them."

    # Capture new or updated offer
    result = capture_promise(session, amt, dt, user_msg)
    if result:
        session["stall_count"] = 0
        session["state"] = result["next_state"]
        return result

    # Anti-loop stall detector in negotiate
    last_user_msg = session["turns"][-1]["user"].strip().lower() if session["turns"] else ""
    if SMALL_TALK.search(user_msg) or user_msg.strip().lower() == last_user_msg:
        session["stall_count"] += 1
    else:
        session["stall_count"] = 0

    if session["negotiate_turns"] >= 10 or session["stall_count"] >= 3:
        log_event(session["session_id"], "NEGOTIATION_STALLED")
        session["state"] = "escalate"
        return make_result(
            "It seems we're having trouble finding a plan that works here. I'll hand this chat over to a human team member who can help you further.",
            "escalate", objection="cant_pay", escalation_reason="negotiation_stalled",
        )

    # Restrict LLM to negotiate/escalate only
    allowed_next = [s for s in FLOWS.get(state, {}).get("next", ["escalate"]) if s not in ("close", "end")]
    today = datetime.date.today()

    system_prompt = f"""You are a warm, calm, natural collections assistant in a TEXT CHAT (not a phone call).
TODAY: {today.strftime('%A')} {today.isoformat()}
NEXT 7 DAYS: {upcoming_days()}
ACCOUNT: Creditor {FAKE['creditor_name']}, balance {FAKE['debt_amount']}.

CONVERSATION STYLE:
- Reply in 1-3 short, natural sentences. Ask only ONE clear question at a time.
- Sound like a real, empathetic person—acknowledge what they just said directly, without robotic filler or echoing their words.
- Never repeat your previous reply or repeat the disclosure/balance in every message.
- Say "chat" or "message", never "call" or "phone".
- Never argue, pressure, or threaten. Never use: arrest, sue, jail, garnish, lawsuit.
- Do not write raw YYYY-MM-DD dates in your reply.

WHAT YOU MAY OFFER (nothing else):
- Pay in full, or a partial payment now and the rest within 30 days.
- NEVER offer a deadline longer than 30 days. If they ask for more time, explain that 30 days is the maximum you can set up here.
- Never offer discounts, waivers, settlements, or changes to interest.
- If they ask a general question (e.g., payment options, why they owe, credit impact), answer honestly and briefly without inventing facts, then guide back to a workable payment plan.

YOUR JOB:
- Python records amounts, dates, and final confirmations automatically.
- If they mention financial hardship (job loss, medical issue), stay in "negotiate", set objection to "hardship", respond with genuine brief empathy, and ask what small amount and date within 30 days could work.
- Leave promise_amount and promise_date null. Never set next_state to "close" or "end".
{note}
Current state: {state}. Allowed next states: {allowed_next}.
Return ONLY a JSON object:
{{"reply": "...", "next_state": "negotiate", "objection": null, "escalation_reason": null, "promise_amount": null, "promise_date": null}}
"""

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(model_history(session))
    messages.append({"role": "user", "content": user_msg})

    last_error = "Unknown error"

    for attempt in range(3):
        try:
            try:
                raw = call_model(messages, attempt).choices[0].message.content
            except BadRequestError as e:
                body = getattr(e, "body", None)
                code = body.get("code") if isinstance(body, dict) else None
                last_error = f"400: {code}"
                continue

            validated = parse_and_validate(raw, state, allowed_next, prev_reply=prev_reply)

            if pending and validated["next_state"] == "negotiate":
                validated["reply"] = (
                    f"{validated['reply'].rstrip()} Just to confirm: "
                    f"${p['amount']:,.2f} on {pretty_date(p['date'])}. Is that right?"
                )
                keep_pending(session)

            session["model_failures"] = 0
            session["state"] = validated["next_state"]
            return make_result(**validated, retries=attempt)

        except RateLimitError:
            time.sleep(3 * (attempt + 1))
            last_error = "Rate limited"
        except (ValueError, KeyError) as e:
            last_error = str(e)
            messages.append({"role": "system", "content": f"Your last answer was rejected: {e}. Fix it and return only the JSON object."})
        except Exception as e:
            last_error = str(e)
            time.sleep(1)

    session["last_error"] = last_error
    session["model_failures"] += 1
    if session["model_failures"] < 2:
        keep_pending(session)
        safe = next((s for s in SAFE_REPLIES if s != prev_reply), SAFE_REPLIES[0])
        return make_result(safe, state, retries=3, fallback=True)
    session["state"] = "escalate"
    return make_result(
        "I'm sorry, I'm having a technical issue. I'll hand this chat over to a human team member.",
        "escalate", objection="system_error", escalation_reason="model_error", retries=3, fallback=True,
    )


def run_turn(session, user_msg):
    result = _run_turn(session, user_msg)
    session["history"].append({"role": "user", "content": user_msg})
    session["history"].append({"role": "assistant", "content": result["reply"]})
    session["turns"].append({
        "user": user_msg, **result, "state_after": session["state"],
        "verified": session["verified"], "disclosed": session["disclosed"],
        "last_error": session["last_error"],
    })
    return result