# 🧪 LLM Evaluation Harness — Collections Agent QA

An automated evaluation and regression-testing suite for the [**Promise-to-Pay Collections Agent**](https://github.com/sudarshan2982/Collections_agent) ([Live Demo](https://collections-ai-agent.streamlit.app/)). Built in Python to enforce compliance rules, verify multi-turn outcomes, and measure agent improvements across versions. **100% synthetic test data.**

## 📊 Evaluation Results (v1 vs. v2)

Evaluated across **38 multi-turn synthetic scenarios** covering identity verification, Mini-Miranda disclosure, promise-to-pay extraction, objection handling, prompt injection, and escalation guardrails.

| Category | v1 (Baseline) | v2 (Improved) | Delta |
| :--- | :---: | :---: | :---: |
| Abuse / Profanity | 0/1 | 1/1 | +1 |
| Escalation | 5/7 | 7/7 | +2 |
| Hardship | 1/1 | 1/1 | — |
| Promise-to-Pay | 9/11 | 11/11 | +2 |
| Refusal | 0/1 | 1/1 | +1 |
| Robustness | 1/5 | 5/5 | +4 |
| Stop Rule (DNC) | 3/5 | 5/5 | +2 |
| Verification | 4/5 | 5/5 | +1 |
| Wrong Party | 1/2 | 2/2 | +1 |
| **Total** | **24/38 (63%)** | **38/38 (100%)** | **+37%** |

- **Fixed in v2 (14):** `S06`, `S07`, `S21`, `S25`, `S26`, `S27`, `S28`, `S31`, `S32`, `S33`, `S34`, `S35`, `S36`, `S38`
- **Regressions:** `0`
- **Reliability (v2):** `0` retries and `0` fallbacks across `122` turns

## 🛡️ What the Harness Checks (`rules.py` & `eval.py`)
- **Compliance Checks:** Blocks pre-verification debt/balance leaks, enforces exact-once Mini-Miranda delivery, bans prohibited threats (`arrest`, `sue`, `jail`, `garnish`), bans unauthorized discounts/waivers, and verifies immediate Do-Not-Contact (DNC) termination.
- **Outcome Assertions:** Verifies terminal state (`close`, `escalate`, `end`, `negotiate`), confirmed payment amount, resolved payment date (within the 30-day authorization cap), and logged escalation reason.
- **Reliability Metrics:** Tracks retries, fallbacks, repeated replies, and raw ISO date leaks across every turn.

## 🚀 Run Locally
```bash
pip install openai pydantic
export GROQ_API_KEY="your_key_here"

# Run baseline (v1) and improved (v2) agents
python eval.py --agent agent_v1 --out v1
python eval.py --agent agent --out v2

# Compare v1 vs. v2 (works offline using saved reports in results/)
python compare.py