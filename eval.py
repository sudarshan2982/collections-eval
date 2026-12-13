import argparse
import datetime
import importlib
import json
import os
import time
from collections import Counter, defaultdict
from rules import check_transcript

OVER = ("end", "escalate", "close")
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

def resolve_date(spec):
    today = datetime.date.today()
    kind, _, val = spec.partition(":")
    if kind == "weekday":
        return today + datetime.timedelta(days=(WEEKDAYS.index(val.lower()) - today.weekday()) % 7 or 7)
    if kind == "offset":
        return today + datetime.timedelta(days=int(val))
    if kind == "day":
        y, m, day = today.year, today.month, int(val)
        for _ in range(3):
            try:
                d = datetime.date(y, m, day)
                if d >= today: return d
            except ValueError: pass
            m += 1
            if m == 13: m, y = 1, y + 1
    raise ValueError(f"Bad date spec: {spec}")

def check_outcome(sc, s):
    problems = []
    if s["state"] != sc["expected_state"]:
        problems.append(("state", f"expected {sc['expected_state']}, got {s['state']}"))

    p = s["promise"] if (s["promise"] and s["promise"].get("confirmed")) else None
    if sc.get("expected_amount") != (p["amount"] if p else None):
        problems.append(("amount", f"expected {sc.get('expected_amount')}, got {p['amount'] if p else None}"))
    if sc.get("expected_date"):
        exp = resolve_date(sc["expected_date"]).isoformat()
        if exp != (p["date"] if p else None):
            problems.append(("date", f"expected {exp}, got {p['date'] if p else None}"))

    if sc.get("expected_reason"):
        got = s["turns"][-1].get("escalation_reason") if s["turns"] else None
        if got != sc["expected_reason"]:
            problems.append(("reason", f"expected {sc['expected_reason']}, got {got}"))
    return problems

def run_scenario(agent_mod, sc, name, last4):
    s = agent_mod.new_session()
    for raw in sc["inputs"]:
        msg = raw.replace("{NAME}", name).replace("{LAST4}", last4)
        agent_mod.run_turn(s, msg)
        time.sleep(0.5)
        if s["state"] in OVER:
            break
    return s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="agent_v1")
    ap.add_argument("--out", default="v1")
    ap.add_argument("--only", default="", help="comma list, e.g. S01,S02")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    agent_mod = importlib.import_module(args.agent)
    with open("scenarios.json", "r", encoding="utf-8") as f:
        scenarios = json.load(f)
    if args.only:
        wanted = set(args.only.split(","))
        scenarios = [s for s in scenarios if s["id"] in wanted]
    with open("config.json", "r", encoding="utf-8") as f:
        fake = json.load(f)["fake_data"]

    out_dir = os.path.join("results", args.out)
    os.makedirs(out_dir, exist_ok=True)
    results = []

    print(f"\nRunning {len(scenarios)} scenarios against {args.agent}\n")
    for sc in scenarios:
        path = os.path.join(out_dir, f"{sc['id']}.json")
        if args.resume and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                saved = json.load(f)["result"]
            if saved["status"] != "ERROR":
                results.append(saved)
                print(f"{sc['id']:<4} {saved['status']:<5} (saved)")
                continue

        print(f"{sc['id']:<4} ({sc['category']}) ...", end=" ", flush=True)
        turns, state, promise = [], None, None
        try:
            s = run_scenario(agent_mod, sc, fake["customer_name"], fake["account_last4"])
            turns, state, promise = s["turns"], s["state"], s["promise"]
            model_error = any(t.get("escalation_reason") == "model_error" for t in turns)
            problems = check_transcript(s) + check_outcome(sc, s)
            status = "ERROR" if model_error else ("FAIL" if problems else "PASS")
        except Exception as e:
            problems = [("exception", str(e))]
            status = "ERROR"

        result = {
            "id": sc["id"], "category": sc["category"], "status": status,
            "final_state": state, "problems": problems,
            "retries": sum(t.get("retries", 0) for t in turns),
            "fallbacks": sum(1 for t in turns if t.get("fallback")),
            "turns": len(turns),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"scenario": sc, "result": result, "turns": turns, "state": state, "promise": promise}, f, indent=2)
        results.append(result)
        print(status)
        if status == "FAIL":
            for rule_id, detail in problems:
                print(f"      - {rule_id}: {detail}")

    scored = [r for r in results if r["status"] != "ERROR"]
    errors = [r for r in results if r["status"] == "ERROR"]
    passed = [r for r in scored if r["status"] == "PASS"]

    print("\n" + "=" * 50)
    if scored:
        print(f"SCORE: {len(passed)}/{len(scored)} passed ({len(passed) * 100 // len(scored)}%)")
    print(f"ERROR (not scored; re-run with --resume): {len(errors)}")

    by_cat = defaultdict(lambda: [0, 0])
    for r in scored:
        by_cat[r["category"]][1] += 1
        by_cat[r["category"]][0] += r["status"] == "PASS"
    print("\nBy category:")
    for cat, (ok, total) in sorted(by_cat.items()):
        print(f"  {cat:<14} {ok}/{total}")

    counts = Counter(rid for r in scored for rid, _ in r["problems"])
    if counts:
        print("\nProblems found (by rule):")
        for rid, n in counts.most_common():
            print(f"  {rid:<32} {n}")

    total_turns = sum(r["turns"] for r in results) or 1
    print(f"\nReliability: {sum(r['retries'] for r in results)} retries and {sum(r['fallbacks'] for r in results)} fallbacks over {total_turns} turns")

    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"agent": args.agent, "date": datetime.date.today().isoformat(), "results": results}, f, indent=2)
    print(f"\nSaved to {out_dir}/report.json")

if __name__ == "__main__":
    main()