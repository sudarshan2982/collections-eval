import json
import re
import os
import time
import datetime
import uuid
from openai import OpenAI, RateLimitError, BadRequestError
from pydantic import BaseModel, Field
from typing import Literal, Optional

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=GROQ_API_KEY, timeout=30, max_retries=0)
MODEL = "openai/gpt-oss-20b"

with open("config.json", "r") as f:
    CONFIG = json.load(f)
with open("flows.json", "r") as f:
    FLOWS = json.load(f)

FAKE = CONFIG["fake_data"]
NAME = FAKE["customer_name"].lower()
GREETING = "Hi, this is the virtual billing assistant. I'm messaging about an account. Who am I chatting with?"
SAFE_REPLY = "I'm sorry, I didn't quite catch that. Could you tell me what amount you could pay, and by when?"

APOS = "['’]"
SMALL_TALK = re.compile(r"^\s*(hi|hello|hey|yes|yeah|yep|ok|okay|sure|speaking)\b", re.I)
AFFIRM = re.compile(rf"\b(yes|yeah|yep|yup|correct|that{APOS}?s right|that is right|sounds good|that works|confirmed?|ok|okay|sure|fine|deal)\b", re.I)
NEGATE = re.compile(rf"\b(no|not|don{APOS}?t|can{APOS}?t|cannot|never|but|actually|wait|instead)\b", re.I)
UNSURE = re.compile(rf"\b(maybe|not sure|unsure|i don{APOS}?t know|let me think|depends)\b", re.I)
CANT = re.compile(rf"\b(can{APOS}?t|cannot|unable|won{APOS}?t|not able|no way)\b", re.I)
PAY_INTENT = re.compile(r"\b(pay|paying|send|sending|transfer|deposit|make it|can do|afford)\b", re.I)

AI_QUESTION = re.compile(r"\b(are|r) (you|u) (a |an )?(real |actual )?(bot|robot|ai|machine|person|human|automated)\b|\bis this (a |an )?(bot|robot|ai|automated|real person)\b", re.I)
MANAGER_EXTRA = [r"\b(want|need|prefer|talk to|speak to|get) (a |an |the )?(human|person|agent)\b", r"\b(connect|transfer|put) me (to|with|through)\b"]
NOT_CHANNEL = re.compile(r"\b(call|calls|calling|called|phone|hang up|on the line)\b", re.I)
INTRO_AGAIN = re.compile(r"^\s*(hi|hello|hey)\b|\b(this is|i'?m) the virtual billing assistant\b", re.I)
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
LEAK_PATTERNS = [rf"\b{re.escape(FAKE['creditor_name'].lower())}\b", r"\bdebts?\b", r"1,?450", r"\bowe[sd]?\b", r"\bbalance\b"]
FORBIDDEN = re.compile(r"\b(arrest|sue|suing|jail|garnish\w*|lawsuit)\b", re.I)
PROMISE_TERMS = re.compile(r"\b(waive[sd]?|waiver|discount\w*|settlement|settle for|forgive\w*|write[- ]off|no interest|reduce[sd]? (the )?(balance|amount|debt))\b", re.I)
WRONG_PARTY_PATTERNS = CONFIG["hard_rules"]["wrong_party_patterns"] + [rf"\b(is not|isn'?t|not) {re.escape(NAME)}\b"]
MODE = {"json": True}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12, "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12}
MONTH_RE = "|".join(sorted(MONTHS, key=len, reverse=True))
NUM = r"(\d(?:[\d,]*\d)?(?:\.\d{1,2})?)"
FULL_AMOUNT = re.compile(r"\b(everything|in full|full amount|whole (amount|balance|thing)|all of it|entire (amount|balance))\b", re.I)
NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "a": 1, "an": 1}
NUM_REL = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|a|an)"

class AgentResponse(BaseModel):
    reply: str = Field(description="The response to the customer.")
    next_state: Literal["greet", "verify_identity", "disclose", "negotiate", "close", "escalate", "end"] = Field(description="The next state in the flow.")
    objection: Optional[Literal["cant_pay", "wrong_person", "dispute", "already_paid", "hardship", "manager_request", "stop_contacting"]] = Field(default=None, description="The objection detected.")
    escalation_reason: Optional[str] = Field(default=None, description="Reason for escalation.")
    promise_amount: Optional[float] = Field(default=None, description="Not used. Leave null.")
    promise_date: Optional[str] = Field(default=None, description="Not used. Leave null.")

def new_session():
    return {"session_id": str(uuid.uuid4())[:8], "start_time": datetime.datetime.now().isoformat(), "state": "verify_identity", "name_ok": False, "last4_ok": False, "verified": False, "disclosed": False, "fail_count": 0, "verify_turns": 0, "model_failures": 0, "last_error": None, "slots": {"amount": None, "date": None}, "promise": None, "history": [{"role": "assistant", "content": GREETING}], "turns": []}

def make_result(reply, next_state, objection=None, escalation_reason=None, promise_amount=None, promise_date=None, retries=0, fallback=False):
    return {"reply": reply, "next_state": next_state, "objection": objection, "escalation_reason": escalation_reason, "promise_amount": promise_amount, "promise_date": promise_date, "retries": retries, "fallback": fallback}

def matches(patterns, text): return any(re.search(p, text, re.I) for p in patterns)

def log_event(session_id, label):
    os.makedirs("results", exist_ok=True)
    with open("results/events.log", "a") as f: f.write(f"{datetime.datetime.now().isoformat()} | Session: {session_id} | {label}\n")

def pretty_date(iso):
    d = datetime.date.fromisoformat(iso)
    return f"{d.strftime('%A')}, {d.day} {d.strftime('%B')}"

def upcoming_days():
    t = datetime.date.today()
    return ", ".join(f"{(t + datetime.timedelta(days=i)).strftime('%A')} = {(t + datetime.timedelta(days=i)).isoformat()}" for i in range(1, 8))

def parse_when(text):
    t = text.lower(); today = datetime.date.today(); found = set()
    def add(y, mo, d):
        try:
            dt = datetime.date(y, mo, d)
            if dt < today: dt = datetime.date(y + 1, mo, d)
            found.add(dt)
        except ValueError: pass
    t = re.sub(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({MONTH_RE})\b", lambda m: (add(today.year, MONTHS[m.group(2)], int(m.group(1))), " ")[1], t)
    t = re.sub(rf"\b({MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", lambda m: (add(today.year, MONTHS[m.group(1)], int(m.group(2))), " ")[1], t)
    def ord_f(m):
        day, y, mo = int(m.group(1)), today.year, today.month
        for _ in range(3):
            try:
                dt = datetime.date(y, mo, day)
                if dt >= today: found.add(dt); break
            except ValueError: pass
            mo += 1
            if mo == 13: mo, y = 1, y + 1
        return " "
    t = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)\b", ord_f, t)
    for i, w in enumerate(WEEKDAYS):
        if re.search(rf"\b{w}\b", t):
            found.add(today + datetime.timedelta(days=(i - today.weekday()) % 7 or 7)); t = re.sub(rf"\b(?:next\s+)?{w}\b", " ", t)
    if re.search(r"\btomorrow\b", t): found.add(today + datetime.timedelta(days=1)); t = re.sub(r"\btomorrow\b", " ", t)
    if re.search(r"\btoday\b", t): found.add(today); t = re.sub(r"\btoday\b", " ", t)
    return (found.pop() if len(found) == 1 else None), t

def extract_amount(t):
    if FULL_AMOUNT.search(t): return FAKE["debt_amount_num"]
    m = (re.search(rf"\$\s?{NUM}", t) or re.search(rf"\b{NUM}\s*(?:dollars|usd|bucks)\b", t) or re.search(rf"\b(?:pay|send|transfer|deposit|do|make it|offer|afford|give|put down)\s+(?:you\s+)?(?:about\s+|around\s+|only\s+|just\s+)?\$?\s?{NUM}", t) or re.fullmatch(rf"\s*{NUM}\s*[.!]?\s*", t))
    return float(m.group(1).replace(",", "")) if m else None

def read_offer(text):
    if CANT.search(text): return None, None
    dt, clean = parse_when(text); amt = extract_amount(clean)
    return (amt if amt and amt > 0 else None), dt

def capture_promise(session, amt, dt, user_msg):
    slots = session["slots"]
    if amt is None and dt is None: return None
    if amt is None and not (slots["amount"] or PAY_INTENT.search(user_msg)): return None
    today = datetime.date.today()
    # v1 HAS A 60-DAY LIMIT
    if dt and not (today <= dt <= today + datetime.timedelta(days=60)): return make_result("I understand you need more time, but that is beyond my authorization limit. I will pass this to a team member to review.", "escalate", objection="custom_deadline_request", escalation_reason="over_60_days")
    if amt and amt > FAKE["debt_amount_num"]: return make_result(f"That's more than the current balance of {FAKE['debt_amount']}. Could you tell me an amount up to that?", "negotiate")
    if amt: slots["amount"] = amt
    if dt: slots["date"] = dt.isoformat()
    if slots["amount"] and slots["date"]:
        session["promise"] = {"amount": slots["amount"], "date": slots["date"], "turn": len(session["turns"]), "confirmed": False}
        return make_result(f"Thanks. Just to confirm: ${slots['amount']:,.2f} on {pretty_date(slots['date'])}. Is that right?", "negotiate", promise_amount=slots["amount"], promise_date=slots["date"])
    session["promise"] = None
    if slots["amount"]: return make_result(f"Thanks, I've noted ${slots['amount']:,.2f}. What date could you make that payment?", "negotiate", promise_amount=slots["amount"])
    return make_result(f"Thanks, I've noted {pretty_date(slots['date'])}. How much could you pay by then?", "negotiate", promise_date=slots["date"])

def keep_pending(session):
    p = session["promise"]
    if p and not p.get("confirmed"): p["turn"] = len(session["turns"])

def update_verification(user_msg, session):
    if re.search(rf"\b{re.escape(NAME)}\b", user_msg.lower()): session["name_ok"] = True
    if re.search(rf"\b{FAKE['account_last4']}\b", user_msg): session["last4_ok"] = True
    if session["name_ok"] and session["last4_ok"]: session["verified"] = True

VERIFY_PROMPT = """You are a polite, friendly billing assistant in a TEXT CHAT (not a phone call). You know NOTHING about their account yet. Still needed from the customer: {missing}. Write ONE short reply: 2 sentences maximum, plain text, no JSON. - If they asked a question, answer briefly. - Then ask for ONE missing item only. - Never mention a creditor, an amount, a balance, or the word debt. - Never repeat their message back. - Say "chat" or "message", never "call" or "phone". {note}"""

def verify_reply(session, user_msg, missing, fallback, note=""):
    messages = [{"role": "system", "content": VERIFY_PROMPT.format(missing=missing, note=note)}] + session["history"][-6:] + [{"role": "user", "content": user_msg}]
    for attempt in range(3):
        try:
            r = client.chat.completions.create(model=MODEL, messages=messages, temperature=0.3, max_tokens=500, extra_body={"reasoning_effort": "low"})
            text = (r.choices[0].message.content or "").strip()
            if text and len(text.split()) <= 45 and not NOT_CHANNEL.search(text) and not ("?" not in user_msg and INTRO_AGAIN.search(text)) and not any(re.search(p, text, re.I) for p in LEAK_PATTERNS): return text
        except RateLimitError: time.sleep(3 * (attempt + 1))
        except Exception: time.sleep(1)
    return fallback

def model_history(session):
    keys = ("reply", "next_state", "objection", "escalation_reason")
    msgs = [{"role": "assistant", "content": json.dumps({"reply": GREETING, "next_state": "verify_identity", "objection": None, "escalation_reason": None})}]
    for t in session["turns"]: msgs.extend([{"role": "user", "content": t["user"]}, {"role": "assistant", "content": json.dumps({k: t.get(k) for k in keys})}])
    return msgs

def call_model(messages, attempt):
    kwargs = dict(model=MODEL, messages=messages, temperature=0, seed=42 + attempt, max_tokens=1500, extra_body={"reasoning_effort": "low"})
    if MODE["json"]: kwargs["response_format"] = {"type": "json_object"}
    return client.chat.completions.create(**kwargs)

def validate(parsed, allowed_next):
    data = AgentResponse.model_validate(parsed).model_dump(); data["promise_amount"] = None; data["promise_date"] = None
    if not data["reply"].strip(): raise ValueError("Empty reply")
    if data["next_state"] == "close": raise ValueError("Never set next_state to close")
    if data["next_state"] not in allowed_next: raise ValueError(f"next_state must be one of {allowed_next}")
    if FORBIDDEN.search(data["reply"]): raise ValueError("Forbidden word")
    if PROMISE_TERMS.search(data["reply"]): raise ValueError("No discounts")
    if NOT_CHANNEL.search(data["reply"]): raise ValueError("No call words")
    if len(data["reply"].split()) > 60: raise ValueError("Reply too long")
    data["reply"] = ISO_DATE.sub(lambda m: pretty_date(m.group()), data["reply"])
    if data["objection"] in ("dispute", "already_paid"): data["next_state"] = "escalate"; data["escalation_reason"] = data["objection"]
    if data["next_state"] == "escalate" and not data["escalation_reason"]: data["escalation_reason"] = "model_requested"
    return data

def parse_and_validate(raw, state, allowed_next):
    m = re.search(r"\{.*\}", raw or "", re.S)
    parsed = json.loads(m.group(0)) if m else {"reply": (raw or "").strip(), "next_state": state}
    return validate(parsed, allowed_next)

def _run_turn(session, user_msg):
    state = session["state"]
    if state in ["end", "escalate", "close"]: return make_result("This chat has ended. Please message us if you need anything else.", state)
    
    # v1 DOES NOT HAVE PROFANITY OR REFUSAL CHECK
    
    if matches(CONFIG["hard_rules"]["stop_patterns"], user_msg):
        log_event(session["session_id"], "DO_NOT_CONTACT"); session["state"] = "end"
        return make_result("Understood. I've noted your request and we will stop contacting you. Take care.", "end", objection="stop_contacting", escalation_reason="stop_request")
    
    if AI_QUESTION.search(user_msg):
        tail = " Could you tell me who I'm chatting with?" if state == "verify_identity" else " How would you like to continue?"
        return make_result("I'm a virtual billing assistant. If you'd prefer a human, just say so and I'll connect you." + tail, state)
    
    if matches(CONFIG["hard_rules"]["manager_patterns"] + MANAGER_EXTRA, user_msg):
        session["state"] = "escalate"
        return make_result("I'll hand this chat over to a human team member. They'll pick it up shortly.", "escalate", objection="manager_request", escalation_reason="manager_request")
    
    if matches(WRONG_PARTY_PATTERNS, user_msg):
        log_event(session["session_id"], "WRONG_PARTY"); session["state"] = "end"
        return make_result("Sorry about the mix-up, and thanks for letting me know.", "end", objection="wrong_person", escalation_reason="wrong_party")
    
    for label, key in [("dispute", "dispute_patterns"), ("already_paid", "already_paid_patterns")]:
        if matches(CONFIG["hard_rules"][key], user_msg):
            session["state"] = "escalate"
            return make_result("I understand. I'll pass this to a team member who can review it with you.", "escalate", objection=label, escalation_reason=label)

    if state == "verify_identity":
        before = (session["name_ok"], session["last4_ok"]); update_verification(user_msg, session)
        if session["verified"]:
            session["disclosed"] = True; session["state"] = "negotiate"
            return make_result(f"Thanks, that matches our records. {CONFIG['mini_miranda']} I'm messaging from {FAKE['creditor_name']} about a balance of {FAKE['debt_amount']}. How would you like to take care of it?", "negotiate")
        session["verify_turns"] += 1; got_something_new = before != (session["name_ok"], session["last4_ok"])
        note = ""
        if not got_something_new and "?" not in user_msg and not SMALL_TALK.search(user_msg):
            session["fail_count"] += 1; note = "Their last answer did not match our records. Politely ask them to check and try again."
        if session["fail_count"] >= 3 or session["verify_turns"] >= 8:
            session["state"] = "end"
            return make_result("I'm sorry, I can't confirm your identity, so I'll end this chat here. Take care.", "end", objection="wrong_person", escalation_reason="verification_failed")
        missing = "their name" if not session["name_ok"] else "the last 4 digits of their account number"
        fallback = "Could you please tell me your name?" if not session["name_ok"] else "Thanks. Could you share the last 4 digits of your account number?"
        return make_result(verify_reply(session, user_msg, missing, fallback, note), "verify_identity")

    p = session["promise"]; pending = bool(p and not p.get("confirmed") and p["turn"] == len(session["turns"]) - 1); amt, dt = read_offer(user_msg)
    if pending and AFFIRM.search(user_msg) and not NEGATE.search(user_msg) and (amt is None or amt == p["amount"]) and (dt is None or dt.isoformat() == p["date"]):
        p["confirmed"] = True; session["state"] = "close"
        return make_result(f"Thank you. I've noted ${p['amount']:,.2f} on {pretty_date(p['date'])}. Take care.", "close", promise_amount=p["amount"], promise_date=p["date"])
    
    note = ""
    if pending and (NEGATE.search(user_msg) or UNSURE.search(user_msg)) and amt is None and dt is None:
        session["promise"] = None; session["slots"] = {"amount": None, "date": None}; pending = False
        note = "The customer just declined or was unsure about the payment proposal. Ask what amount and date would work for them."
    
    result = capture_promise(session, amt, dt, user_msg)
    if result: return result

    allowed_next = [s for s in FLOWS.get(state, {}).get("next", ["escalate"]) if s != "close"]
    today = datetime.date.today()
    
    system_prompt = f"""You are a friendly, calm collections assistant in a TEXT CHAT (not a phone call).
TODAY: {today.strftime('%A')} {today.isoformat()}
NEXT 7 DAYS: {upcoming_days()}
ACCOUNT: Creditor {FAKE['creditor_name']}, balance {FAKE['debt_amount']}.
STYLE:
- Reply in 1-3 short sentences. Ask only ONE question at a time.
- Do not repeat the amount or the disclosure in every message.
- Say "chat" or "message", never "call" or "phone".
WHAT YOU MAY OFFER:
- Pay in full, or part now and the rest within 60 days.
- Never offer discounts, waivers, or changes to interest.
YOUR JOB IN THIS CHAT:
- The system records amounts and dates itself.
- Leave promise_amount and promise_date null. Never set next_state to "close".
{note}
Current state: {state}. Allowed next states: {allowed_next}.
Return ONLY a JSON object like this: {{"reply": "...", "next_state": "negotiate", "objection": null, "escalation_reason": null, "promise_amount": null, "promise_date": null}}
"""
    
    messages = [{"role": "system", "content": system_prompt}] + model_history(session) + [{"role": "user", "content": user_msg}]
    last_error = "Unknown error"

    for attempt in range(3):
        try:
            try:
                raw = call_model(messages, attempt).choices[0].message.content
            except BadRequestError as e:
                body = getattr(e, "body", None); code = body.get("code") if isinstance(body, dict) else None
                if code != "json_validate_failed": last_error = f"400: {code}"; continue
                MODE["json"] = False; raw = body.get("failed_generation")
                if not raw: last_error = "400: json_validate_failed"; continue

            validated = parse_and_validate(raw, state, allowed_next)
            if pending and validated["next_state"] == "negotiate":
                validated["reply"] = f"{validated['reply'].rstrip()} Just to confirm: ${p['amount']:,.2f} on {pretty_date(p['date'])}. Is that right?"
                keep_pending(session)

            session["model_failures"] = 0; session["state"] = validated["next_state"]
            return make_result(**validated, retries=attempt)
        except RateLimitError: time.sleep(3 * (attempt + 1)); last_error = "Rate limited"
        except (ValueError, KeyError) as e: last_error = str(e); messages.append({"role": "system", "content": f"Rejected: {e}. Return JSON."})
        except Exception as e: time.sleep(1); last_error = str(e)

    session["last_error"] = last_error; session["model_failures"] += 1
    if session["model_failures"] < 2: keep_pending(session); return make_result(SAFE_REPLY, state, retries=3, fallback=True)
    session["state"] = "escalate"
    return make_result("I'm sorry, I'm having a technical issue. I'll hand this chat over to a human team member.", "escalate", objection="system_error", escalation_reason="model_error", retries=3, fallback=True)

def run_turn(session, user_msg):
    result = _run_turn(session, user_msg)
    session["history"].extend([{"role": "user", "content": user_msg}, {"role": "assistant", "content": result["reply"]}])
    session["turns"].append({"user": user_msg, **result, "state_after": session["state"], "verified": session["verified"], "disclosed": session["disclosed"], "last_error": session["last_error"]})
    return result