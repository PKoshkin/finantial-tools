"""Reference model of pages/pension_compare.html, in Python.

The page carries its own JavaScript copy of this model (the <script id="model"> block);
tests/test_pension_compare_page.py runs both on the same inputs and requires the same
numbers. The model is deliberately much simpler than src/model, by Pavel's decision on the
consultant-page board (05.12.2026): one person, a plan of N own euros a month for M years,
everything in today's euros under today's (2026) tax law, no forecast of wages or spending.
Every rule below is shown on the page as a step a reader can redo by hand.

The plan runs in calendar years from January 2027. In a year the contributions are paid
monthly; the model books them once a year and lets them grow half a year on average
(the square root of the year's growth). A Rürup contribution is the own money divided by
(1 - refund rate): the whole tax refund goes into the contract at once.

Floating-point conventions shared with the JavaScript copy, so that both give the same
doubles: sums run left to right in explicit loops (never sum(), which compensates since
Python 3.12), powers are repeated multiplications (pow is not correctly rounded and the two
runtimes may differ in the last bit), square roots use sqrt (correctly rounded in both).
"""
from __future__ import annotations

import math

RENTENWERT = 42.52        # € a month per Entgeltpunkt from 01.07.2026 (DRV)
DEDUCTIONS = 138.0        # 102 € Werbungskosten-Pauschbetrag for pensions + 36 € Sonderausgaben-Pauschbetrag
FLAT_TAX = 0.26375        # Abgeltungsteuer 25 % with Soli 5.5 %
TAXED_SHARE = 0.7         # equity fund: 30 % Teilfreistellung
BASISZINS = 0.032         # Vorabpauschale base rate 2026, kept for every year
VAP_SHARE = 0.7           # the Vorabpauschale is 70 % of the Basiszins return
SOLI_RATE, SOLI_PHASE, SOLI_FREE = 0.055, 0.119, 20_350.0
FIRST_YEAR = 2027
# A+V of the regular contract on top of the 4.5 %, as a share of the contribution of a plan
# month (0 = January 2027). Three modes:
# - "contract": the contract's dates, 97.50 + 48.23 € of 750 € to 10.2029, 48.23 € to 03.2030.
#   The A+V are 2.5 % of all contributions to the pension, collected in the contract's first
#   60 months; a month not paid carries none (AVB § 35 Abs. 2).
# - "now": today's 19.4 % on every month paid, as if today's terms never changed.
# - "none".
AV_TIERS = ((33, 0.194), (38, 0.064))
AV_NOW = AV_TIERS[0][1]
AV_MODES = ("none", "contract", "now")

# The page's presets; their names live with the page's texts. The defaults are the first three:
# the regular contribution under today's terms; under the contract's dates it is a preset.
PRESETS = [
    {"key": "etf", "kind": "etf", "entry": 0.0, "av": "none", "yearly": 0.0007,
     "withdrawal": 0.035, "factor": 0.0},
    {"key": "zuz", "kind": "ruerup", "entry": 0.07, "av": "none", "yearly": 0.007,
     "withdrawal": 0.0, "factor": 36.75},
    {"key": "reg_now", "kind": "ruerup", "entry": 0.045, "av": "now", "yearly": 0.007,
     "withdrawal": 0.0, "factor": 36.75},
    {"key": "reg_contract", "kind": "ruerup", "entry": 0.045, "av": "contract", "yearly": 0.007,
     "withdrawal": 0.0, "factor": 36.75},
    {"key": "free", "kind": "ruerup", "entry": 0.0, "av": "none", "yearly": 0.0,
     "withdrawal": 0.0, "factor": 36.75},
]
DEFAULTS = {
    "plan": {"own": 400.0, "years_pay": 37, "years_total": 37,
             "market": 0.07, "inflation": 0.02, "refund": 0.47},
    "state": {"points": 1.925, "years_before": 2, "years_from": 38, "other": 485.0},
    "instruments": [dict(p) for p in PRESETS[:3]],
}


def tariff(x: float) -> float:
    """§32a EStG 2026, one person, on a whole-euro income; the tax before flooring."""
    if x <= 12_348:
        return 0.0
    if x <= 17_799:
        y = (x - 12_348) / 10_000
        return (914.51 * y + 1_400) * y
    if x <= 69_878:
        z = (x - 17_799) / 10_000
        return (173.10 * z + 2_397) * z + 1_034.87
    if x <= 277_825:
        return 0.42 * x - 11_135.63
    return 0.45 * x - 19_470.38


def zone(x: float) -> int:
    """Which formula of the tariff applies: 0 nothing, 1 and 2 progression, 3 42 %, 4 45 %."""
    if x <= 12_348:
        return 0
    if x <= 17_799:
        return 1
    if x <= 69_878:
        return 2
    if x <= 277_825:
        return 3
    return 4


def soli(est: float) -> float:
    """Solidaritätszuschlag on an income tax, one person: the Freigrenze and the phase-in, cents dropped."""
    if est <= SOLI_FREE:
        return 0.0
    return math.floor(min(SOLI_RATE * est, SOLI_PHASE * (est - SOLI_FREE)) * 100) / 100


def year_tax(monthly: float) -> dict:
    """Income tax and Soli on a year of pensions of `monthly` € a month, all of it taxable."""
    income = 12 * monthly
    zve = float(math.floor(max(0.0, income - DEDUCTIONS)))
    est = float(math.floor(tariff(zve)))
    s = soli(est)
    return {"income": income, "zve": zve, "zone": zone(zve), "est": est, "soli": s, "total": est + s}


def av_rate(month: int, mode: str) -> float:
    """The A+V share of the contribution of plan month `month` (0 = January 2027)."""
    if mode == "now":
        return AV_NOW
    if mode == "contract":
        for last, rate in AV_TIERS:
            if month <= last:
                return rate
    return 0.0


def simulate(plan: dict, inst: dict, base: float, base_tax: dict) -> dict:
    """One instrument: the plan year by year, then the pension and its tax."""
    etf = inst["kind"] == "etf"
    own = plan["own"]
    c_month = own if etf else own / (1 - plan["refund"])
    g = (1 + plan["market"]) * (1 - inst["yearly"])
    h = math.sqrt(g)
    capital = 0.0
    basis = 0.0
    contrib_total = 0.0
    cost_total = 0.0
    entry_total = 0.0
    av_total = 0.0
    vap_total = 0.0
    years = []
    for k in range(1, plan["years_total"] + 1):
        start = capital
        contrib = 0.0
        cost_entry = 0.0
        cost_av = 0.0
        if k <= plan["years_pay"]:
            contrib = 12 * c_month
            av = 0.0
            if inst["av"] in ("contract", "now"):
                for m in range((k - 1) * 12, k * 12):
                    av += av_rate(m, inst["av"])
            cost_entry = contrib * inst["entry"]
            cost_av = c_month * av
        cost = cost_entry + cost_av
        vap_tax = 0.0
        if etf:
            deemed = min(VAP_SHARE * BASISZINS * start, max(0.0, start * (g - 1)))
            vap_tax = deemed * TAXED_SHARE * FLAT_TAX
            basis += contrib + deemed
        capital = start * g + (contrib - cost) * h - vap_tax
        contrib_total += contrib
        cost_total += cost
        entry_total += cost_entry
        av_total += cost_av
        vap_total += vap_tax
        years.append({"year": FIRST_YEAR + k - 1, "contrib": contrib, "cost": cost,
                      "vap_tax": vap_tax, "capital": capital})
    deflator = 1.0
    for _ in range(plan["years_total"]):
        deflator *= 1 + plan["inflation"]
    real = capital / deflator
    out = {"kind": inst["kind"], "c_month": c_month, "refund_month": c_month - own,
           "own_total": own * 12 * plan["years_pay"], "contrib_total": contrib_total,
           "cost_total": cost_total, "entry_total": entry_total, "av_total": av_total,
           "vap_total": vap_total, "g": g, "h": h, "capital_nominal": capital,
           "deflator": deflator, "capital": real, "years": years}
    if etf:
        gain_share = max(0.0, 1 - basis / capital) if capital > 0 else 0.0
        gross = real * inst["withdrawal"] / 12
        tax = gross * gain_share * TAXED_SHARE * FLAT_TAX
        out.update(basis=basis, gain_share=gain_share)
    else:
        gross = real / 10_000 * inst["factor"]
        with_tax = year_tax(base + gross)
        tax = (with_tax["total"] - base_tax["total"]) / 12
        out["tax_with"] = with_tax
    out.update(gross=gross, tax=tax, net=gross - tax)
    return out


def compute(inp: dict) -> dict:
    """The whole page: the state pension, the tax base in old age, every instrument."""
    state = inp["state"]
    points = state["points"] * (state["years_before"] + state["years_from"])
    grv = points * RENTENWERT
    base = grv + state["other"]
    base_tax = year_tax(base)
    results = [simulate(inp["plan"], inst, base, base_tax) for inst in inp["instruments"]]
    return {"points": points, "grv": grv, "base": base, "base_tax": base_tax, "results": results}


if __name__ == "__main__":
    import copy

    def show(label: str, inp: dict) -> None:
        r = compute(inp)
        print(f"--- {label}: state pension {r['grv']:,.2f} + other {inp['state']['other']:,.0f} "
              f"= base {r['base']:,.2f}, base tax {r['base_tax']['total']:,.2f}/year")
        for inst, x in zip(inp["instruments"], r["results"]):
            print(f"  {inst['key']:18s} capital {x['capital']:>10,.0f}  gross {x['gross']:>7,.2f}  "
                  f"tax {x['tax']:>7,.2f} ({x['tax'] / x['gross'] * 100:4.1f} %)  net {x['net']:>8,.2f}")

    show("to 67", DEFAULTS)
    at50 = copy.deepcopy(DEFAULTS)
    at50["plan"]["years_pay"], at50["state"]["years_from"] = 20, 21
    show("leave at 50", at50)
