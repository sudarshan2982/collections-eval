import json
from collections import defaultdict

def load(v):
    with open(f"results/{v}/report.json", encoding="utf-8") as f:
        return {r["id"]: r for r in json.load(f)["results"]}

try:
    a, b = load("v1"), load("v2")
except FileNotFoundError:
    print("Error: Make sure you have run eval for both v1 and v2 first.")
    exit(1)

def rate(d):
    scored = [r for r in d.values() if r["status"] != "ERROR"]
    return sum(r["status"] == "PASS" for r in scored), len(scored)

for name, d in (("v1", a), ("v2", b)):
    ok, n = rate(d)
    print(f"{name}: {ok}/{n} passed ({ok * 100 // max(n, 1)}%)")

both = [i for i in a if i in b and a[i]["status"] != "ERROR" and b[i]["status"] != "ERROR"]
print("\nFixed in v2:    ", [i for i in both if a[i]["status"] == "FAIL" and b[i]["status"] == "PASS"])
print("REGRESSIONS:    ", [i for i in both if a[i]["status"] == "PASS" and b[i]["status"] == "FAIL"])
print("Still failing:  ", [i for i in both if b[i]["status"] == "FAIL"])

cats = defaultdict(lambda: [0, 0, 0])
for i in both:
    c = a[i]["category"]
    cats[c][0] += a[i]["status"] == "PASS"
    cats[c][1] += b[i]["status"] == "PASS"
    cats[c][2] += 1

print("\nBy category (v1 -> v2):")
for c, (x, y, n) in sorted(cats.items()):
    print(f"  {c:<14} {x}/{n} -> {y}/{n}")