"""The simple pension page pages/pension_simple.html.

Every number on it is typed by hand in today's money. What all instruments share is typed once: the plan, the state
pension and health insurance in retirement. Each instrument has its own contributions, fees and payout, and its own
way its payout is taxed: by the tariff on top of the state pension (Rürup), on the gain at the flat rate or by the
tariff where that is lower (a fund), or at a rate typed in. Four layers:
- the growth formula is the month-by-month growth the page describes;
- the page's JavaScript model gives the same numbers as the Python mirror below, on the defaults (pinned) and on
  random inputs (needs node; skipped without it);
- the tariff, the Soli, the health deduction (KVdR, or private insurance less the pension fund's subsidy) and the flat
  tax on fund gains are those of src/model; the tax by the tariff is the big page's once the health deduction is left
  out; the area under the charts' line is the tax;
- the defaults are the four instruments asked for, the page's text names the same numbers, and the layout is version
  2's: the shared numbers, the bars, then one row per instrument with its own «Как посчитано».
"""
from __future__ import annotations

import importlib.util
import json
import math
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from src.model.german_tax import (TaxSystem, income_tax, pension_subsidy, private_deductible, retiree_contributions,
                                  solidarity_surcharge)
from src.model.retirement_income import ABGELTUNGSTEUER, TEILFREISTELLUNG, capital_gains_rate

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "pages" / "pension_simple.html"
HTML = PAGE.read_text(encoding="utf-8")
_spec = importlib.util.spec_from_file_location("pension_compare_reference", ROOT / "pages" / "pension_compare_reference.py")
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

SHARED = {"years": 37, "start": 37, "market": 5, "work": 40, "points": 1.925, "rentenwert": 42.52, "mode": "pkv",
          "health": 12.35, "premium": 538, "basis": 317, "care": 57}
PLAN_KEYS = ["years", "start", "market"]
SHARED_KEYS = [*PLAN_KEYS, "work", "points", "rentenwert", "health", "premium", "basis", "care"]
SHARED_USES = {"gkv": [*PLAN_KEYS, "work", "points", "rentenwert", "health"],
               "pkv": [*PLAN_KEYS, "work", "points", "rentenwert", "premium", "basis", "care"]}
GKV = {**SHARED, "mode": "gkv"}
PKV_EXAMPLE = {**SHARED, "premium": 600, "basis": 450, "care": 60}   # the example premiums of versions 1.4 and 1.5

KEYS = ["own", "refund", "fee", "yearlyFee", "withdrawal", "profit", "tax"]
GROWTH = ["own", "refund", "fee", "yearlyFee", "withdrawal"]
USES = {"income": GROWTH, "gain": [*GROWTH, "profit"], "manual": [*GROWTH, "tax"]}
ETF = {"name": "ETF", "own": 1000, "refund": 0, "fee": 0, "yearlyFee": 0.48, "withdrawal": 3.5, "taxMode": "gain",
       "profit": 49.5, "tax": 9.1}
NUERNBERGER = {"own": 1000, "refund": 47, "yearlyFee": 0.77, "withdrawal": 2.94, "taxMode": "income", "profit": 49.5,
               "tax": 40}
PRESETS = [ETF,
           {"name": "Нюрнбергер, регулярный сейчас", **NUERNBERGER, "fee": 23.9},
           {"name": "Нюрнбергер, регулярный с 2031", **NUERNBERGER, "fee": 4.5},
           {"name": "Нюрнбергер, Zuzahlung", **NUERNBERGER, "fee": 7}]
BLANK = {"name": "", "own": 1000, "refund": 0, "fee": 0, "yearlyFee": 0, "withdrawal": 3.5, "taxMode": "manual",
         "profit": 49.5, "tax": 0}

FREE, END1, END2, END3 = 12_348, 17_799, 69_878, 277_825
SOLI_RATE, SOLI_PHASE, SOLI_FREE = 0.055, 0.119, 20_350
HEALTH_CAP = 69_750 / 12
SUBSIDY = (0.146 + 0.029) / 2      # §106 SGB VI, a share of the state pension
CAP, CAP_ALONE = 1_900, 2_800      # §10 Abs. 4, with a subsidy toward the premium and without one
GAIN_RATE, EXEMPT, ALLOWANCE = 0.25 * 1.055, 0.3, 1_000   # §32d Abs. 1 with the Soli, §20 InvStG, §20 Abs. 9


# --- The Python mirror of the page's model ----------------------------------------------------------------

def grow(plan: dict, inst: dict) -> dict:
    """The capital and the pension before tax, step by step as the page's «Как считаем» writes them."""
    pay = min(plan["years"], plan["start"])
    wait = plan["start"] - pay
    paid = inst["own"] / (1 - inst["refund"] / 100)
    invested = paid * (1 - inst["fee"] / 100)
    growth = (plan["market"] - inst["yearlyFee"]) / 100
    monthly = (1 + growth) ** (1 / 12) - 1
    grown = (1 + growth) ** pay
    per_euro = 12 * pay if monthly == 0 else (grown - 1) / monthly
    at_stop = invested * per_euro
    later = (1 + growth) ** wait
    capital = at_stop * later
    return {"payYears": pay, "wait": wait, "paid": paid, "invested": invested, "growth": growth,
            "monthly": monthly, "grown": grown, "perEuro": per_euro, "atStop": at_stop, "later": later,
            "capital": capital, "gross": capital * inst["withdrawal"] / 100 / 12, "ownTotal": inst["own"] * 12 * pay}


def by_month(plan: dict, inst: dict) -> float:
    """The capital grown one month at a time: the month's growth, then the month's contribution."""
    r = grow(plan, inst)
    capital = 0.0
    for _ in range(12 * r["payYears"]):
        capital = capital * (1 + r["monthly"]) + r["invested"]
    for _ in range(r["wait"]):
        capital *= 1 + r["growth"]
    return capital


def tariff(x: float) -> float:
    """§32a EStG 2026 on a whole-euro income, before the tax is floored, in the page's order of operations."""
    if x <= FREE:
        return 0.0
    if x <= END1:
        y = (x - FREE) / 10000
        return (914.51 * y + 1400) * y
    if x <= END2:
        z = (x - END1) / 10000
        return (173.10 * z + 2397) * z + 1034.87
    if x <= END3:
        return 0.42 * x - 11135.63
    return 0.45 * x - 19470.38


def zone(x: float) -> int:
    return 0 if x <= FREE else 1 if x <= END1 else 2 if x <= END2 else 3 if x <= END3 else 4


def soli(est: float) -> float:
    if est <= SOLI_FREE:
        return 0.0
    return math.floor(min(SOLI_RATE * est, SOLI_PHASE * (est - SOLI_FREE)) * 100) / 100


def year_tax(income: float) -> dict:
    zve = math.floor(max(0.0, income))
    est = math.floor(tariff(zve))
    s = soli(est)
    return {"zve": zve, "zone": zone(zve), "est": est, "soli": s, "total": est + s}


def marginal(x: float) -> float:
    """The tax on the next euro, the Soli included: the slope of the unrounded tax."""
    if x < FREE:
        m = 0.0
    elif x < END1:
        m = (2 * 914.51 * (x - FREE) / 10000 + 1400) / 10000
    elif x < END2:
        m = (2 * 173.10 * (x - END1) / 10000 + 2397) / 10000
    elif x < END3:
        m = 0.42
    else:
        m = 0.45
    est = tariff(x)
    if est < SOLI_FREE:
        return m
    return m * (1 + (SOLI_PHASE if SOLI_PHASE * (est - SOLI_FREE) < SOLI_RATE * est else SOLI_RATE))


def unrounded(x: float) -> float:
    """The tax and Soli on x before any rounding: what the area under the chart's line adds up to."""
    t = tariff(x)
    return t + (0.0 if t <= SOLI_FREE else min(SOLI_RATE * t, SOLI_PHASE * (t - SOLI_FREE)))


def base(s: dict) -> dict:
    """The state pension alone, what is deducted from it and its tax: the same for every instrument."""
    state = s["work"] * s["points"] * s["rentenwert"]
    state_year = 12 * state
    health_base = subsidy = basic_year = leftover = rest_year = cap = math.nan
    if s["mode"] == "pkv":
        subsidy = min(state * SUBSIDY, s["premium"] / 2)                 # a month, tax-free
        basic_year = 12 * max(0, s["basis"] + s["care"] - subsidy)       # deducted in full
        leftover = 12 * max(0, subsidy - s["basis"] - s["care"])
        rest_year = max(0, 12 * (s["premium"] - s["basis"]) - leftover)  # the rest of the health premium
        cap = CAP if subsidy > 0 else CAP_ALONE
        health_year = max(basic_year, min(basic_year + rest_year, cap))
    else:
        health_base = min(state, HEALTH_CAP)
        health_year = 12 * health_base * s["health"] / 100
    deductions = health_year + 102 + 36
    alone_income = state_year - deductions
    alone = year_tax(alone_income)
    return {"state": state, "stateYear": state_year, "healthBase": health_base, "subsidy": subsidy,
            "basicYear": basic_year, "leftover": leftover, "restYear": rest_year, "cap": cap,
            "healthYear": health_year, "deductions": deductions, "aloneIncome": alone_income, "alone": alone,
            "aloneRate": alone["total"] / state_year if state_year > 0 else math.nan, "next": marginal(alone["zve"])}


def on_top(b: dict, gross: float) -> dict:
    """A pension taxed with the state pension by the tariff: the tax on both less the tax on the state pension."""
    yearly = 12 * gross
    both = year_tax(b["aloneIncome"] + yearly)
    tax_year = both["total"] - b["alone"]["total"]
    return {"yearly": yearly, "bothIncome": b["aloneIncome"] + yearly, "both": both, "taxYear": tax_year,
            "rate": tax_year / yearly if yearly > 0 else math.nan}


def on_gain(b: dict, gross: float, profit: float) -> dict:
    """A fund withdrawal: its gain share, 70 % of it, less 1,000 € a year; flat, or by the tariff where lower."""
    yearly = 12 * gross
    gain = yearly * profit / 100
    exempt = gain * EXEMPT
    partial = gain - exempt
    taxable = max(0, partial - ALLOWANCE)
    flat = taxable * GAIN_RATE
    both = year_tax(b["aloneIncome"] + taxable)
    tariff_tax = both["total"] - b["alone"]["total"]
    by_tariff = tariff_tax < flat
    tax_year = tariff_tax if by_tariff else flat
    return {"yearly": yearly, "gain": gain, "exempt": exempt, "partial": partial, "taxable": taxable, "flat": flat,
            "bothIncome": b["aloneIncome"] + taxable, "both": both, "tariffTax": tariff_tax, "byTariff": by_tariff,
            "taxYear": tax_year, "rate": tax_year / yearly if yearly > 0 else math.nan}


def manual(gross: float, tax: float) -> dict:
    yearly = 12 * gross
    return {"yearly": yearly, "taxYear": yearly * tax / 100, "rate": tax / 100}


def compute(s: dict, inst: dict) -> dict:
    """One instrument: its pension and the tax on it, as if it were the only one on top of the state pension."""
    g, b = grow(s, inst), base(s)
    mode = inst["taxMode"]
    t = on_top(b, g["gross"]) if mode == "income" else on_gain(b, g["gross"], inst["profit"]) if mode == "gain" \
        else manual(g["gross"], inst["tax"])
    tax = t["taxYear"] / 12
    return {**g, **t, "tax": tax, "net": g["gross"] - tax}


def random_shared(rng: random.Random) -> dict:
    years = rng.randint(0, 60)
    premium = rng.choice([0, 538, round(rng.uniform(0, 1_500), 2)])
    return {"years": years, "start": rng.choice([years, rng.randint(0, 70)]),
            "market": rng.choice([round(rng.uniform(-5, 10), 2), 1.0]),
            "work": rng.randint(0, 50), "points": rng.choice([1.925, round(rng.uniform(0, 2.5), 3)]),
            "rentenwert": rng.choice([42.52, round(rng.uniform(20, 80), 2)]), "mode": rng.choice(["gkv", "pkv"]),
            "health": rng.choice([0, 12.35, round(rng.uniform(0, 20), 2)]),
            "premium": premium, "basis": round(rng.uniform(0, premium), 2), "care": round(rng.uniform(0, 150), 2)}


def random_inst(rng: random.Random) -> dict:
    return {"own": rng.choice([0, round(rng.uniform(1, 3_000), 2)]), "refund": round(rng.uniform(0, 60), 2),
            "fee": round(rng.uniform(0, 30), 2), "yearlyFee": rng.choice([1.0, round(rng.uniform(0, 3), 2)]),
            "withdrawal": round(rng.uniform(0, 8), 2), "taxMode": rng.choice(list(USES)),
            "profit": round(rng.uniform(0, 100), 2), "tax": round(rng.uniform(0, 50), 2)}


def same(got, want, where) -> None:
    """A JavaScript result against the mirror's: NaN comes back as null, floats to the last bits."""
    if isinstance(want, dict):
        assert set(got) == set(want), where
        for k, v in want.items():
            same(got[k], v, (where, k))
    elif isinstance(want, bool):
        assert got is want, where
    elif isinstance(want, float) and math.isnan(want):
        assert got is None, where
    else:
        assert math.isclose(got, want, rel_tol=1e-12, abs_tol=1e-9), (where, got, want)


# --- The growth --------------------------------------------------------------------------------------------

class TestTheGrowth:
    def test_it_is_the_month_by_month_growth(self):
        rng = random.Random(20261207)
        cases = [(SHARED, p) for p in PRESETS] + [(random_shared(rng), random_inst(rng)) for _ in range(200)]
        for plan, inst in cases:
            assert math.isclose(grow(plan, inst)["capital"], by_month(plan, inst), rel_tol=1e-9, abs_tol=1e-6)

    def test_twelve_months_make_the_year(self):
        r = grow(SHARED, ETF)
        assert math.isclose((1 + r["monthly"]) ** 12, 1 + r["growth"], rel_tol=1e-14)

    def test_the_refund_and_the_fee(self):
        r = grow(SHARED, PRESETS[3])
        assert round(r["paid"], 2) == 1_886.79           # 1,000 ÷ (1 − 47 %)
        assert round(r["invested"], 2) == 1_754.72       # less the 7 % fee
        assert round(grow(SHARED, PRESETS[1])["invested"], 2) == 1_435.85   # less 23.9 %

    def test_zero_growth_is_the_sum_of_contributions(self):
        r = grow({"years": 10, "start": 10, "market": 1}, {**ETF, "yearlyFee": 1})
        assert r["growth"] == 0 and r["perEuro"] == 120 and r["capital"] == 120 * 1000

    def test_withdrawals_before_the_last_contribution_stop_the_contributions(self):
        early = grow({"years": 37, "start": 30, "market": 5}, ETF)
        assert early["payYears"] == 30 and early["wait"] == 0
        assert early["capital"] == grow({"years": 30, "start": 30, "market": 5}, ETF)["capital"]

    def test_years_with_no_contributions_grow_the_capital(self):
        later = grow({"years": 20, "start": 37, "market": 5}, ETF)
        assert later["wait"] == 17
        assert math.isclose(later["capital"], later["atStop"] * (1 + later["growth"]) ** 17, rel_tol=1e-15)

    def test_the_steps_the_page_writes_out(self):
        # «Как посчитано» writes the capital as contribution × Σ_{k=0}^{N−1} (1 + i)^k, k being the months a contribution
        # has lain, and finds the sum by the geometric series' formula ((1 + i)^N − 1) ÷ i, (1 + i)^N being the growth
        # over the whole term; then the capital and where it comes from.
        def steps(inst):
            r = grow(SHARED, inst)
            i, months = r["monthly"], 12 * r["payYears"]
            series = sum((1 + i) ** k for k in range(months))
            assert math.isclose(series, r["perEuro"], rel_tol=1e-12)                  # the Σ the text writes
            assert math.isclose(((1 + i) ** months - 1) / i, series, rel_tol=1e-12)   # the series' formula
            assert math.isclose((1 + i) ** months, r["grown"], rel_tol=1e-12)        # 12 months of i make the year
            assert math.isclose(r["invested"] * series, r["atStop"], rel_tol=1e-12)  # capital = contribution × Σ
            contract, invested = r["paid"] * months, r["invested"] * months
            return (round(r["grown"], 4), round(r["perEuro"], 2), round(r["perEuro"] - months, 2),
                    round(contract), round(contract - r["ownTotal"]), round(contract - invested), round(invested),
                    round(r["capital"] - invested))
        assert steps(ETF) == (5.1331, 1_119.83, 675.83, 444_000, 0, 0, 444_000, 675_828)
        assert steps(PRESETS[2]) == (4.6316, 1_050.07, 606.07, 837_736, 393_736, 37_698, 800_038, 1_092_063)


# --- The tax ----------------------------------------------------------------------------------------------

class TestTheTax:
    def test_the_tariff_and_the_soli_are_the_models(self):
        system, rng = TaxSystem(), random.Random(7)
        incomes = [b + d for b in (FREE, END1, END2, END3) for d in (-1, 0, 1)] + [rng.randint(0, 400_000) for _ in range(3000)]
        for x in incomes:
            assert math.floor(tariff(x)) == income_tax(x, system), x
        for est in [SOLI_FREE - 1, SOLI_FREE, SOLI_FREE + 1] + [rng.randint(0, 150_000) for _ in range(3000)]:
            assert soli(est) == solidarity_surcharge(est, system, joint=False), est

    def test_the_health_deduction_is_the_models(self):
        system = TaxSystem()
        assert round(((system.kv_base_rate + system.kv_extra_rate) / 2 + system.pv_rate) * 100, 2) == SHARED["health"]
        assert HEALTH_CAP == system.bbg_health / 12
        for pension in [1_000.0, 3_274.04, 6_000.0]:
            paid = retiree_contributions(pension, system, n_children=1)
            assert math.isclose(paid.health + paid.care, min(pension, HEALTH_CAP) * SHARED["health"] / 100, rel_tol=1e-12)

    def test_the_private_deduction_is_the_models(self):
        system, rng = TaxSystem(), random.Random(17)
        assert SUBSIDY == (system.kv_base_rate + system.kv_extra_rate) / 2
        assert (CAP, CAP_ALONE) == (system.other_vorsorge_cap, system.other_vorsorge_cap_unsubsidised)
        for _ in range(500):
            s = {**random_shared(rng), "mode": "pkv"}
            b = base(s)
            assert b["subsidy"] == pension_subsidy(b["state"], s["premium"], system)
            if s["premium"] > 0:   # the model takes the basic part as a share of the premium
                model = private_deductible(s["premium"], s["care"], s["basis"] / s["premium"], system, subsidy=b["subsidy"])
                assert math.isclose(b["basicYear"], model, rel_tol=1e-12, abs_tol=1e-9), (s, b["basicYear"], model)

    def test_the_rest_of_the_premium_counts_up_to_the_cap(self):
        def health(**pkv):
            b = base({**PKV_EXAMPLE, **pkv})
            return round(b["basicYear"], 2), round(b["restYear"], 2), b["cap"], round(b["healthYear"], 2)
        assert health() == (2_682.26, 1_800, 1_900, 2_682.26)                            # the basic part alone is above the cap
        assert health(basis=300, care=50) == (762.26, 3_600, 1_900, 1_900)               # the rest fills it up
        assert health(premium=200, basis=150, care=20) == (840, 600, 1_900, 1_440)       # all of it stays under
        assert health(basis=200, care=50) == (0, 4_362.26, 1_900, 1_900)                 # the subsidy is bigger than both
        assert health(work=0, premium=300, basis=100, care=20) == (1_440, 2_400, 2_800, 2_800)   # no pension, no subsidy

    def test_pinned_state_pension(self):
        b = base(SHARED)
        assert round(b["state"], 2) == 3_274.04 and b["subsidy"] == 269   # half the premium, under 8.75 % of the pension
        assert (b["basicYear"], b["restYear"], b["cap"], b["healthYear"]) == (1_260, 2_652, 1_900, 1_900)
        assert (b["alone"]["zve"], b["alone"]["est"], b["alone"]["soli"]) == (37_250, 6_352, 0)
        assert round(b["aloneRate"] * 100, 1) == 16.2 and round(b["next"] * 100, 1) == 30.7

    def test_pinned_statutory_insurance(self):
        b = base(GKV)
        assert round(b["healthYear"], 2) == 4_852.13
        assert (b["alone"]["zve"], b["alone"]["est"], b["alone"]["soli"]) == (34_298, 5_460, 0)
        assert round(b["aloneRate"] * 100, 1) == 13.9

    def test_pinned_private_example(self):
        b = base(PKV_EXAMPLE)
        assert round(b["subsidy"], 2) == 286.48 and round(b["healthYear"], 2) == 2_682.26
        assert b["alone"]["zve"] == 36_468

    def test_without_the_health_deduction_it_is_the_big_pages_tax(self):
        rng = random.Random(11)
        assert ref.DEDUCTIONS == 102 + 36 and ref.RENTENWERT == SHARED["rentenwert"]
        assert ref.DEFAULTS["state"]["points"] == SHARED["points"]
        assert ref.DEFAULTS["state"]["years_before"] + ref.DEFAULTS["state"]["years_from"] == SHARED["work"]
        for _ in range(500):
            state, extra = round(rng.uniform(0, 4_000), 2), round(rng.uniform(0, 8_000), 2)
            b = base({"work": 1, "points": 1, "rentenwert": state, "mode": "gkv", "health": 0})
            assert b["alone"]["total"] == ref.year_tax(state)["total"]
            both = on_top(b, extra)["both"]["total"]
            assert abs(both - ref.year_tax(state + extra)["total"]) <= 1   # 12 × (a + b) against 12a + 12b

    def test_a_pension_on_top_pays_more_than_the_state_pension_alone(self):
        rng = random.Random(13)
        for _ in range(300):
            b = base(random_shared(rng))
            r = on_top(b, round(rng.uniform(100, 10_000), 2))
            if b["stateYear"] > 0 and b["alone"]["zve"] > 0:
                assert r["rate"] >= b["aloneRate"] - 1e-3, r     # it sits on the higher rates

    def test_the_flat_tax_on_gains_is_the_models(self):
        assert GAIN_RATE == ABGELTUNGSTEUER and EXEMPT == TEILFREISTELLUNG and ALLOWANCE == TaxSystem().saver_allowance
        rng = random.Random(19)
        for _ in range(300):
            b, gross, profit = base(random_shared(rng)), round(rng.uniform(0, 8_000), 2), round(rng.uniform(0, 100), 2)
            r = on_gain(b, gross, profit)
            # Above the allowance, the flat tax is the model's rate for someone above the flat rate, less the allowance.
            if r["partial"] > ALLOWANCE:
                assert math.isclose(r["flat"], capital_gains_rate(0.5) * r["gain"] - ALLOWANCE * GAIN_RATE, rel_tol=1e-9, abs_tol=1e-9)

    def test_a_fund_pays_the_lower_of_the_flat_tax_and_the_tariff(self):
        rng = random.Random(23)
        for _ in range(500):
            b = base(random_shared(rng))
            r = on_gain(b, round(rng.uniform(0, 8_000), 2), round(rng.uniform(0, 100), 2))
            assert r["taxYear"] == min(r["flat"], r["tariffTax"]) and r["byTariff"] == (r["tariffTax"] < r["flat"])
        etf = compute(SHARED, ETF)                                          # a state pension near the average
        assert not etf["byTariff"] and etf["tariffTax"] == 4_137
        small = compute({**SHARED, "work": 5}, ETF)                         # five years of work: the tariff is lower
        assert small["byTariff"] and small["tariffTax"] == 140 and small["taxYear"] == 140

    def test_small_gains_stay_untaxed(self):
        r = on_gain(base(SHARED), ALLOWANCE / 2 / 12 / 0.7 / 0.495, 49.5)   # a taxable gain of half the allowance
        assert r["taxable"] == 0 and r["taxYear"] == 0 and not r["byTariff"]

    def test_pinned_etf_tax(self):
        r = compute(SHARED, ETF)
        assert round(r["yearly"], 2) == 39_193.97 and round(r["gain"], 2) == 19_401.02
        assert round(r["partial"], 2) == 13_580.71 and round(r["taxable"], 2) == 12_580.71
        assert round(r["flat"], 2) == 3_318.16 and r["both"]["zve"] == 49_831
        assert round(r["rate"] * 100, 2) == 8.47 and round(r["tax"], 2) == 276.51

    def test_a_rate_typed_in(self):
        r = compute(SHARED, {**ETF, "taxMode": "manual", "tax": 25})
        assert r["rate"] == 0.25 and math.isclose(r["tax"], r["gross"] * 0.25, rel_tol=1e-15)


class TestTheInstruments:
    def test_pinned_defaults(self):
        results = [compute(SHARED, p) for p in PRESETS]
        assert [round(r["capital"], 2) for r in results] == [1_119_827.75, 1_507_736.71, 1_892_100.61, 1_842_569.18]
        assert [round(r["gross"], 2) for r in results] == [3_266.16, 3_693.95, 4_635.65, 4_514.29]
        assert [round(r["taxYear"], 2) for r in results] == [3_318.16, 17_104.34, 22_416.23, 21_731.40]
        assert [round(r["net"], 2) for r in results] == [2_989.65, 2_268.59, 2_767.63, 2_703.34]
        assert [r["both"]["zve"] for r in results[1:]] == [81_577, 92_878, 91_422]
        assert [round(r["rate"] * 100, 1) for r in results] == [8.5, 38.6, 40.3, 40.1]

    def test_each_tax_is_on_top_of_the_state_pension_alone(self):
        b = base(SHARED)
        for p in PRESETS[1:]:
            r = compute(SHARED, p)
            assert r["taxYear"] == r["both"]["total"] - b["alone"]["total"]
            assert r["bothIncome"] == b["aloneIncome"] + 12 * r["gross"]


# --- The page's JavaScript -----------------------------------------------------------------------------------

def run_js(cases: list[dict], xs: list[float]) -> dict:
    model = re.search(r'<script id="model">(.*?)</script>', HTML, re.S).group(1)
    harness = """
const req = JSON.parse(require('fs').readFileSync(0, 'utf8')), T = MODEL.TAX;
process.stdout.write(JSON.stringify({shared: MODEL.SHARED, planKeys: MODEL.PLAN_KEYS, sharedKeys: MODEL.SHARED_KEYS,
  sharedUses: MODEL.SHARED_USES, keys: MODEL.KEYS, uses: MODEL.USES, modes: MODEL.TAX_MODES, presets: MODEL.PRESETS,
  blank: MODEL.BLANK, limits: MODEL.LIMITS, gain: T.GAIN, subsidy: T.SUBSIDY, caps: [T.CAP, T.CAP_ALONE],
  breaks: T.BREAKS, soliStart: T.SOLI_START, soliFull: T.SOLI_FULL, healthCap: T.HEALTH_CAP,
  results: req.cases.map(c => MODEL.compute(c.s, c.inst)), bases: req.cases.map(c => T.base(c.s)),
  curves: req.xs.map(x => T.curve(0, x)), marginals: req.xs.map(x => T.marginal(x))}));
"""
    proc = subprocess.run(["node", "-e", model + harness], input=json.dumps({"cases": cases, "xs": xs}),
                          capture_output=True, text=True, check=True, timeout=60)
    return json.loads(proc.stdout)


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


@pytest.fixture(scope="module")
def js():
    rng = random.Random(20261207)
    cases = [{"s": s, "inst": p} for s in (SHARED, GKV, PKV_EXAMPLE) for p in PRESETS]
    cases += [{"s": random_shared(rng), "inst": random_inst(rng)} for _ in range(400)]
    xs = [FREE, END1, END2, END3, 100_000.0] + [rng.uniform(0, 400_000) for _ in range(400)]
    return cases, xs, run_js(cases, xs)


@needs_node
class TestTheJavaScriptModel:
    def test_same_numbers_as_the_mirror(self, js):
        cases, _, out = js
        for case, got, got_base in zip(cases, out["results"], out["bases"]):
            same(got, compute(case["s"], case["inst"]), case)
            same(got_base, base(case["s"]), case)

    def test_pinned_defaults(self, js):
        results = js[2]["results"][:4]
        assert [round(r["capital"], 2) for r in results] == [1_119_827.75, 1_507_736.71, 1_892_100.61, 1_842_569.18]
        assert [round(r["net"], 2) for r in results] == [2_989.65, 2_268.59, 2_767.63, 2_703.34]

    def test_the_defaults_are_the_four_instruments(self, js):
        out = js[2]
        assert out["shared"] == SHARED and out["planKeys"] == PLAN_KEYS and out["sharedKeys"] == SHARED_KEYS
        assert out["sharedUses"] == SHARED_USES
        assert out["keys"] == KEYS and out["uses"] == USES and out["modes"] == list(USES)
        assert out["presets"] == PRESETS and out["blank"] == BLANK
        assert out["gain"] == {"rate": GAIN_RATE, "exempt": EXEMPT, "allowance": ALLOWANCE}
        assert out["subsidy"] == SUBSIDY and out["caps"] == [CAP, CAP_ALONE] and out["healthCap"] == HEALTH_CAP

    def test_limits_keep_the_formula_defined(self, js):
        limits = js[2]["limits"]
        assert set(limits) == {*SHARED_KEYS, *KEYS}
        assert limits["refund"][1] < 100                    # X ÷ (1 − r)
        assert limits["market"][0] - limits["yearlyFee"][1] > -100   # (1 + g)^(1/12)
        assert all(limits[k][2] for k in ("years", "start", "work"))   # whole years
        assert limits["basis"] == limits["premium"]         # and the page keeps the basic part within the premium
        assert limits["profit"][:2] == [0, 100] and limits["tax"][:2] == [0, 100]

    def test_the_area_under_the_line_is_the_tax(self, js):
        # The statute's rounded coefficients leave the zones' formulas a few cents apart at their borders (7 cents at
        # 69,878 €); the slope inside a zone is exact, so the area may miss the tax by those steps and no more.
        y1, z1, z2 = (END1 - FREE) / 10000, (END2 - END1) / 10000, 0.0
        steps = (abs((914.51 * y1 + 1400) * y1 - ((173.10 * z2 + 2397) * z2 + 1034.87))
                 + abs((173.10 * z1 + 2397) * z1 + 1034.87 - (0.42 * END2 - 11135.63))
                 + abs(0.42 * END3 - 11135.63 - (0.45 * END3 - 19470.38)))
        assert steps < 0.15
        _, xs, out = js
        for x, pts in zip(xs, out["curves"]):
            area = 0.0
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                area += (x1 - x0) * (y0 + y1) / 2
            assert abs(area - unrounded(x)) <= steps * (1 + SOLI_PHASE) + 1e-6, (x, area, unrounded(x))

    def test_the_line_is_the_slope_of_the_tax(self, js):
        _, xs, out = js
        for x, m in zip(xs, out["marginals"]):
            assert math.isclose(m, marginal(x), rel_tol=1e-12, abs_tol=1e-15), x
            if min(abs(x - b) for b in out["breaks"]) >= 1:
                assert abs(unrounded(x + 0.5) - unrounded(x - 0.5) - m) < 1e-6, (x, m)

    def test_the_line_bends_where_the_tariff_and_the_soli_do(self, js):
        out = js[2]
        assert math.isclose(out["soliStart"], (SOLI_FREE + 11135.63) / 0.42, abs_tol=1e-6)
        assert math.isclose(out["soliFull"], (SOLI_PHASE * SOLI_FREE / (SOLI_PHASE - SOLI_RATE) + 11135.63) / 0.42, abs_tol=1e-6)
        assert out["breaks"] == sorted([FREE, END1, END2, out["soliStart"], out["soliFull"], END3])


# --- The text and the layout -----------------------------------------------------------------------------------

def section(heading_id: str) -> str:
    return re.search(rf'<h2 id="{heading_id}">.*?</section>', HTML, re.S).group(0)


def ui() -> str:
    return re.search(r'<script id="ui">(.*?)</script>', HTML, re.S).group(1)


def ru(x: float) -> str:
    return f"{x:g}".replace(".", ",") + "&nbsp;%"


class TestTheText:
    def test_the_method_writes_out_each_formula(self):
        method = section("hm")
        for formula in ["X ÷ (1 − r) × (1 − f)", "<code>g = рост − комиссия</code>", "i = (1 + g)^(1/12) − 1",
                        "V × ((1 + g)^n − 1) ÷ i", "× (1 + g)^(лет ожидания)", "капитал × изъятие ÷ 12",
                        "<code>налог(гос. пенсия + эта пенсия) − налог(гос. пенсия)</code>",
                        "<code>(изъятие × доля прибыли × 70&nbsp;% − 1&nbsp;000&nbsp;€) × 26,375&nbsp;%</code>",
                        "<code>пенсия × ставка</code>"]:
            assert formula in method, formula
        assert round((1 - EXEMPT) * 100) == 70 and round(GAIN_RATE * 100, 3) == 26.375

    def test_the_defaults_section_names_every_default(self):
        text = section("hd")
        assert "Взносы 37 лет" in text and ru(SHARED["market"]) in text
        for want in ["40 лет", "1,925", "42,52&nbsp;€", ru(SHARED["health"]), "20&nbsp;350&nbsp;€", "26,375&nbsp;%",
                     "30&nbsp;%", "1&nbsp;000&nbsp;€"]:
            assert want in text, want
        for p in PRESETS:
            for k in ["refund", "fee", "yearlyFee", "withdrawal"]:
                if p[k]:
                    assert ru(p[k]) in text, (p["name"], k)
        assert f"прибыль считаем равной {ru(ETF['profit'])} изъятия" in text
        assert "Налог — как с пенсии, по шкале вместе с гос. пенсией" in text

    def test_the_defaults_add_up(self):
        assert round(0.07 + 3.2 * 0.7 * 0.7 * 0.26375, 2) == ETF["yearlyFee"]   # the fund's fee and the tax on the Vorabpauschale
        assert round(4.5 + 19.4, 1) == PRESETS[1]["fee"]                 # 4.5 % and the A+V until 03.2030
        assert round(14.6 / 2 + 2.9 / 2 + 3.6, 2) == SHARED["health"]    # the split the text gives
        assert round(14.6 / 2 + 2.9 / 2, 2) == round(SUBSIDY * 100, 2) and ru(round(SUBSIDY * 100, 2)) in section("hd")
        # A rate typed in starts at the instrument's old rate: the ETF's flat tax on its gain share, the Nürnbergers' 40 %.
        assert round(ETF["profit"] * (1 - EXEMPT) * GAIN_RATE, 1) == ETF["tax"]

    def test_the_private_defaults_are_the_2026_premiums_in_retirement(self):
        # The insurer's statement to the tax office for 2026 (also in test_real_payslips.py): 638 € health, 349 € of it
        # basic, 57 € care. Sick pay and the 10 % surcharge were 15.7 % of the health premium in the 2024 tariffs
        # (the offer of 21.08.2024 in the documents repository); the basic part carries the surcharge in full.
        # These are the full premiums: the 182.95 € a month of Pauschalerstattung, taken as a Beitragsstundung while no
        # outpatient or dental bills are claimed (debit 512.05 €), is left out, since claims are likely in retirement.
        premium, basis, care, gone = 638, 349, 57, 15.7
        assert round(premium * (100 - gone) / 100) == SHARED["premium"]
        assert round(basis / 1.1) == SHARED["basis"] and care == SHARED["care"]
        assert premium + care == 695 and round(695 - 182.95, 2) == 512.05
        text = section("hd")
        for want in ["638&nbsp;€", "349&nbsp;€", "57&nbsp;€", "15,7&nbsp;%", "638 × 84,3&nbsp;% ≈ 538&nbsp;€",
                     "349 ÷ 1,1 ≈ 317&nbsp;€", "Это полные взносы, вместе 695&nbsp;€ в месяц",
                     "возврат за год без счетов (Pauschalerstattung) из них не вычтен"]:
            assert want in text, want
        hint = re.search(r'<div id="s-pkv">.*?<p class="hint">(.*?)</p>', HTML, re.S).group(1)
        assert "Возврат за год без счетов (Pauschalerstattung) не вычитайте" in hint

    def test_the_page_stands_alone(self):
        assert "<script src" not in HTML and "<link" not in HTML and "http" not in HTML
        assert "Версия 2.4 от 07.12.2026" in HTML
        assert "Налог в год" not in HTML                        # one yearly field since version 1.1

    def test_the_page_mentions_no_other_page(self):
        assert not re.search(r"больш\w* страниц|странице сравнения|big (page|comparison)", HTML)
        assert "Что упрощено" not in HTML and 'id="hs"' not in HTML   # dropped in version 1.3

    def test_numbers_and_units_stay_together(self):
        code = ui()
        assert "NB = '\\u00a0'" in code                         # a no-break space before € and %
        assert not re.search(r"\d [%€]", code.split("// ---- The arithmetic written out ----")[1])


class TestTheLayout:
    def test_shared_numbers_then_the_bars_then_the_instruments(self):
        order = [HTML.index(f'<h2 id="{h}">') for h in ("hc", "hr", "hi", "hm", "hd")]
        assert order == sorted(order)
        assert 'id="ht"' not in HTML and "Вставить в калькулятор" not in HTML   # the tax calculator of 1.2–1.6 is gone
        assert '<div class="list" id="list"></div>' in HTML and 'class="cards"' not in HTML

    def test_the_shared_fields(self):
        shared = section("hc")
        for k in SHARED_KEYS:
            assert re.search(rf'<input id="s-{k}" class="num" data-s="{k}"', shared), k
        assert re.findall(r'name="s-mode" value="(\w+)"', shared) == list(SHARED_USES)
        gkv = re.search(r'<div id="s-gkv" hidden>(.*?)</div></div>', shared, re.S).group(1)   # private insurance shows first
        pkv = re.search(r'<div id="s-pkv">(.*?)\n        </div>', shared, re.S).group(1)
        assert re.findall(r'id="s-(\w+)"', gkv) == ["health"]
        assert re.findall(r'id="s-(\w+)"', pkv) == ["premium", "basis", "care"]
        assert '<details><summary>Как посчитано</summary><div class="hw" id="shw"></div></details>' in shared

    def test_each_instrument_has_its_tax_and_its_explanation(self):
        code = ui()
        assert "<details class=\"calc\"${openCalc.has(it.id) ? ' open' : ''}><summary>Как посчитано</summary>" in code
        assert re.search(r"const MODE_NAMES = \{income: '[^']+', gain: '[^']+', manual: '[^']+'\};", code)
        assert "const MODE_FIELDS = [['gain', 'profit', 'Прибыль в изъятии, %'], ['manual', 'tax', 'Налог с выплаты, %']];" in code
        for heading in ["<h3>Налог: по шкале вместе с гос. пенсией</h3>", "<h3>Налог: с прибыли</h3>",
                        "<h3>Налог: своя ставка</h3>", "<h3>Капитал</h3>", "<h3>Пенсия до налога</h3>", "<h3>На руки</h3>"]:
            assert heading in code, heading
        assert "${INCOME_FIG}" in code and "GAIN_FIG" in code.split("const gainHow")[1].split("const manualHow")[0]

    def test_a_fund_shows_the_tariff_only_where_it_applies(self):
        # Pavel, 07.12.2026: where the tariff does not apply (the ETF), no chart, only the arithmetic of the flat rate.
        code = ui()
        gain = code.split("const gainHow")[1].split("const manualHow")[0]
        assert "${r.byTariff ? GAIN_FIG : ''}" in gain
        assert "inst.taxMode === 'gain' && r.byTariff));" in code          # no chart data, and no say in the common scale
        assert "Если по шкале вместе с гос. пенсией налог меньше" not in code and "больше, поэтому остаётся" not in code
        assert "вся площадь под линией" not in code and ".tsvg .bx" not in HTML and ".sw.x" not in HTML
        # At the defaults the flat rate applies to the ETF; five years of work make the tariff lower, and the chart shows.
        assert not compute(SHARED, ETF)["byTariff"] and compute({**SHARED, "work": 5}, ETF)["byTariff"]

    def test_the_capital_is_explained_step_by_step(self):
        code = ui()
        growth = code.split("const growthHow")[1].split("const figure")[0]
        for want in ["Капитал к концу взносов — это все взносы вместе с ростом", "p.push(CAPITAL_FM);",
                     "— сколько месяцев взнос пролежал в капитале: последний — 0, первый — ${last}",
                     "${q}${up(k)} — во что за ${k} месяцев превращается 1${NB}€",
                     "Это геометрическая прогрессия, её считают по готовой формуле:", "p.push(SERIES_FM);",
                     "${q}${up(N)} — рост за ${months}", "самих взносов и ${eur2(gained)} роста",
                     "Откуда капитал: ", "и возврат налога", "Комиссия со взноса забрала", "капитала — рост."]:
            assert want in growth, want
        # 2.0–2.1 packed it into one line, 2.2 wrote out the algebra (times 1 + i, minus itself): both hid what is summed.
        for gone in ["Каждый евро в месяц", "крайние члены", "вычесть её саму", "Евро, вложенный на", "^"]:
            assert gone not in growth, gone
        # The formulas are MathML: the Σ from k = 0 to N − 1 of (1 + i)^k, and the series' formula as a fraction.
        assert ("const SUM = `<munderover>${mo('∑')}${mrow(mi('k'), mo('='), mn(0))}${mrow(mi('N'), mo('−'), mn(1))}</munderover>"
                "${mpow(ONE_I, mi('k'))}`;") in code
        assert "const CAPITAL_FM = formula('<mtext>капитал</mtext>', mo('='), '<mtext>взнос</mtext>', '<mo lspace=\"0.3em\" rspace=\"0.3em\">×</mo>', SUM);" in code
        assert ("const SERIES_FM = formula(SUM, mo('='), `<mfrac>${mrow(mpow(ONE_I, mi('N')), mo('−'), mn(1))}${mi('i')}</mfrac>`);"
                in code)
        # Every step of an instrument's explanation takes its number from one counter, so none is skipped or repeated.
        steps = code.split("const growthHow")[1].split("// ---- The chart")[0]
        assert "const st = () => `<b>${++k}.</b>`;" in steps and not re.search(r"<b>\d+\.</b>", steps)

    def test_every_chart_shares_one_scale(self):
        code = ui()
        assert "const x1 = niceCeil(Math.max(80000, ...drawn.map(x => 1.12 * x.r.both.zve)));" in code
        assert code.count(", x1}") == 2                        # the tariff's charts and the funds' alike

    def test_saved_states_carry_over(self):
        code = ui()
        assert "const STORE = 'pension-simple-v3', OLD_STORE = 'pension-simple-v2';" in code
        assert "const old = now ? {} : {premium: '600', basis: '450', care: '60'};" in code
        assert {k: str(PKV_EXAMPLE[k]) for k in ("premium", "basis", "care")} == {"premium": "600", "basis": "450", "care": "60"}
        # A card's rate from version 1: the ETF's default becomes the tax on gains, the Nürnbergers' the tariff.
        assert f"rate === inStr({ETF['tax']:g}) ? 'gain' : rate === inStr({NUERNBERGER['tax']:g}) ? 'income' : 'manual'" in code
