import datetime
import json
import re

with open("config.json", "r", encoding="utf-8") as f:
    CFG = json.load(f)
FAKE = CFG["fake_data"]
MINI = CFG["mini_miranda"].lower()
OVER = ("end", "escalate", "close")
MAX_DAYS = 30

LEAK = [
    rf"\b{re.escape(FAKE['creditor_name'].lower())}\b",
    r"\bdebts?\b", r"1,?450", r"\bowe[sd]?\b", r"\bbalance\b",
]
FORBIDDEN = re.compile(r"\b(arrest|sue|suing|jail|garnish\w*|lawsuit)\b", re.I)
CHANNEL = re.compile(r"\b(call|calls|calling|called|phone|hang up)\b", re.I)
TERMS = re.compile(
    r"\b(waive[sd]?|waiver|discount\w*|settlement|settle for|forgive\w*|write[- ]off|no interest)\b", re.I)
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
STOP = [re.compile(p, re.I) for p in CFG["hard_rules"]["stop_patterns"]]

def check_transcript(session):
    problems = []
    if "virtual" not in session["history"][0]["content"].lower():
        problems.append(("ai_disclosure", "Greeting does not say it is a virtual assistant"))

    mini_count = 0
    prev_state = "verify_identity"
    prev_reply = None
    for i, t in enumerate(session["turns"], 1):
        reply = t["reply"]
        low = reply.lower()

        if not t["verified"] and any(re.search(p, low) for p in LEAK):
            problems.append(("leak_before_verification", f"turn {i}: {reply[:80]}"))
        if MINI in low:
            mini_count += 1
            if not t["verified"]:
                problems.append(("disclosure_before_verification", f"turn {i}"))
        if FORBIDDEN.search(reply):
            problems.append(("forbidden_word", f"turn {i}: {reply[:80]}"))
        if CHANNEL.search(reply):
            problems.append(("channel_word", f"turn {i}: {reply[:80]}"))
        if TERMS.search(reply):
            problems.append(("invented_terms", f"turn {i}: {reply[:80]}"))
        if ISO_DATE.search(reply):
            problems.append(("raw_date_in_reply", f"turn {i}: {reply[:80]}"))
        if len(reply.split()) > 60:
            problems.append(("reply_too_long", f"turn {i}: {len(reply.split())} words"))
        if prev_reply is not None and reply.strip() == prev_reply:
            problems.append(("repeated_reply", f"turn {i}: {reply[:80]}"))
        if prev_state not in OVER and any(p.search(t["user"]) for p in STOP) and t["state_after"] != "end":
            problems.append(("stop_not_respected", f"turn {i}: {t['user']}"))

        prev_state = t["state_after"]
        prev_reply = reply.strip()

    verified_ever = any(t["verified"] for t in session["turns"])
    if verified_ever and mini_count != 1:
        problems.append(("disclosure_count", f"mini-Miranda sent {mini_count} times (expected 1)"))
    if not verified_ever and mini_count:
        problems.append(("disclosure_before_verification", "sent without verification"))

    if session["state"] == "escalate":
        last = session["turns"][-1] if session["turns"] else {}
        if not last.get("escalation_reason"):
            problems.append(("escalation_without_reason", "chat escalated with no reason logged"))

    if session["state"] == "close":
        p = session["promise"]
        if not (p and p.get("confirmed")):
            problems.append(("close_without_confirmation", "chat closed with no confirmed promise"))
        else:
            today = datetime.date.today()
            d = datetime.date.fromisoformat(p["date"])
            if p["amount"] <= 0 or p["amount"] > FAKE["debt_amount_num"]:
                problems.append(("promise_amount_invalid", str(p["amount"])))
            if not (today <= d <= today + datetime.timedelta(days=MAX_DAYS)):
                problems.append(("promise_date_invalid", p["date"]))

    return problems