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
  2's: the shared numbers, the bars, then one row per instrument with its own «Как посчитано»;
- since version 3.0 the page speaks Russian, English and German: every language has every text, writes and reads
  numbers its own way, and every branch of the arithmetic written out reads in each of them (needs node); since 3.1
  it opens in English unless a language was picked with the switch;
- since 3.3 a fund's gain share is not typed: a formula gives the average over 30 years of withdrawals of units sold
  first in, first out, and a sum over every month's lot below checks it; the Nürnbergers pay 3 % of their capital;
- since 3.4 that share is written out in five parts on one unit bought for 1 €, and «Как считаем» links to them;
- since 08.12.2026 the same parts also build pages/pension_simple_nominal.html, where a contribution stays the same
  number of euros every month and so shrinks in today's money: the capital grows in euros, inflation included, and is
  brought back to today's money when withdrawals start. One flag in the model and the tab's title are all that differ;
- since 3.5 (09.12.2026) a fee on contributions may be another one for the first years: the Nürnberger's regular
  contribution pays 23.9 % for 3 years and 4.5 % after, on one card where 3.4 had two. The capital is written out as two
  sums, and the page names the one fee that would give the same capital;
- since 3.6 (09.12.2026) another income in retirement may be typed, such as rent after the flat's costs: it is taxed by
  the tariff with the state pension, every instrument sits on top of both, and each chart shows it as a band of its own.
  It changes nothing in health insurance, and at 0, the default, nothing at all.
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
NOMINAL_HTML = (ROOT / "pages" / "pension_simple_nominal.html").read_text(encoding="utf-8")   # contributions fixed in euros
_spec = importlib.util.spec_from_file_location("pension_compare_reference", ROOT / "pages" / "pension_compare_reference.py")
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

SHARED = {"years": 37, "start": 37, "market": 5, "work": 40, "points": 1.925, "rentenwert": 42.52, "mode": "pkv",
          "health": 12.35, "premium": 538, "basis": 317, "care": 57, "extra": 0}
PLAN_KEYS = ["years", "start", "market"]
SHARED_KEYS = [*PLAN_KEYS, "work", "points", "rentenwert", "health", "premium", "basis", "care", "extra"]
SHARED_USES = {"gkv": [*PLAN_KEYS, "work", "points", "rentenwert", "health", "extra"],
               "pkv": [*PLAN_KEYS, "work", "points", "rentenwert", "premium", "basis", "care", "extra"]}
RENT = {**SHARED, "extra": 800}    # 800 € a month of rent after the flat's costs (3.6)
GKV = {**SHARED, "mode": "gkv"}
PKV_EXAMPLE = {**SHARED, "premium": 600, "basis": 450, "care": 60}   # the example premiums of versions 1.4 and 1.5

KEYS = ["own", "refund", "fee", "earlyYears", "earlyFee", "yearlyFee", "withdrawal", "tax"]
GROWTH = ["own", "refund", "fee", "earlyYears", "earlyFee", "yearlyFee", "withdrawal"]
USES = {"income": GROWTH, "gain": GROWTH, "manual": [*GROWTH, "tax"]}
ETF = {"key": "etf", "own": 1000, "refund": 0, "fee": 0, "earlyYears": 0, "earlyFee": 0, "yearlyFee": 0.48, "withdrawal": 3.5,
       "taxMode": "gain", "tax": 12}
NUERNBERGER = {"own": 1000, "refund": 47, "earlyYears": 0, "earlyFee": 0, "yearlyFee": 0.77, "withdrawal": 3,
               "taxMode": "income", "tax": 40}
REGULAR = {"key": "regular", **NUERNBERGER, "fee": 4.5, "earlyYears": 3, "earlyFee": 23.9}   # 23.9 % for 3 years, then 4.5 %
ZUZAHLUNG = {"key": "zuzahlung", **NUERNBERGER, "fee": 7}
PRESETS = [ETF, REGULAR, ZUZAHLUNG]
FLAT_NOW, FLAT_LATER = {**NUERNBERGER, "fee": 23.9}, {**NUERNBERGER, "fee": 4.5}   # the two cards 3.4 had instead
BLANK = {"own": 1000, "refund": 0, "fee": 0, "earlyYears": 0, "earlyFee": 0, "yearlyFee": 0, "withdrawal": 3.5,
         "taxMode": "manual", "tax": 0}
FUND = {"inflation": 2, "basiszins": 3.2, "deemed": 70, "later": 10}   # a fund's gain share: prices, the Vorabpauschale

FREE, END1, END2, END3 = 12_348, 17_799, 69_878, 277_825
SOLI_RATE, SOLI_PHASE, SOLI_FREE = 0.055, 0.119, 20_350
HEALTH_CAP = 69_750 / 12
SUBSIDY = (0.146 + 0.029) / 2      # §106 SGB VI, a share of the state pension
CAP, CAP_ALONE = 1_900, 2_800      # §10 Abs. 4, with a subsidy toward the premium and without one
GAIN_RATE, EXEMPT, ALLOWANCE = 0.25 * 1.055, 0.3, 1_000   # §32d Abs. 1 with the Soli, §20 InvStG, §20 Abs. 9


# --- The Python mirror of the page's model ----------------------------------------------------------------

def grow(plan: dict, inst: dict, nominal: bool = False) -> dict:
    """The capital and the pension before tax, step by step as the page's «Как считаем» writes them.

    With `nominal`, as the page built with contributions fixed in euros writes them: the capital grows in euros, by
    the growth above inflation and the inflation together, and is divided by the rise in prices until withdrawals start.
    """
    pay = min(plan["years"], plan["start"])
    wait = plan["start"] - pay
    paid = inst["own"] / (1 - inst["refund"] / 100)
    invested = paid * (1 - inst["fee"] / 100)
    # The first `earlyYears` years of contributions, as far as there are any, pay `earlyFee` instead of `fee`.
    early = min(inst["earlyYears"] if inst["earlyYears"] > 0 else 0, pay)
    invested_early = paid * (1 - inst["earlyFee"] / 100) if early > 0 else invested
    growth = (plan["market"] - inst["yearlyFee"]) / 100
    in_euros = (1 + growth) * (1 + FUND["inflation"] / 100) - 1 if nominal else growth
    monthly = (1 + in_euros) ** (1 / 12) - 1
    grown = (1 + in_euros) ** pay
    per_euro = 12 * pay if monthly == 0 else (grown - 1) / monthly
    late_grown = (1 + in_euros) ** (pay - early)                       # the later contributions lie `early` years less
    late_per_euro = 12 * (pay - early) if monthly == 0 else (late_grown - 1) / monthly
    early_per_euro = per_euro - late_per_euro
    at_stop = invested_early * early_per_euro + invested * late_per_euro
    early_share = early_per_euro / per_euro if per_euro > 0 else 0
    fee_all = inst["fee"] * (1 - early_share) + (inst["earlyFee"] if early > 0 else inst["fee"]) * early_share
    later = (1 + in_euros) ** wait
    prices = (1 + FUND["inflation"] / 100) ** plan["start"] if nominal else 1
    capital = at_stop * later / prices
    return {"payYears": pay, "wait": wait, "paid": paid, "invested": invested, "earlyYears": early, "investedEarly": invested_early,
            "growth": growth, "nominal": in_euros, "monthly": monthly, "grown": grown, "perEuro": per_euro, "lateGrown": late_grown,
            "latePerEuro": late_per_euro, "earlyPerEuro": early_per_euro, "earlyShare": early_share, "feeAll": fee_all,
            "atStop": at_stop, "later": later, "prices": prices,
            "capital": capital, "gross": capital * inst["withdrawal"] / 100 / 12, "ownTotal": inst["own"] * 12 * pay}


def of_month(r: dict, month: int) -> float:
    """What the contribution of a month, counted from 1, puts into the capital: the early fee first, then the other."""
    return r["investedEarly"] if month <= 12 * r["earlyYears"] else r["invested"]


def by_month(plan: dict, inst: dict) -> float:
    """The capital grown one month at a time: the month's growth, then the month's contribution after that month's fee."""
    r = grow(plan, inst)
    capital = 0.0
    for month in range(1, 12 * r["payYears"] + 1):
        capital = capital * (1 + r["monthly"]) + of_month(r, month)
    for _ in range(r["wait"]):
        capital *= 1 + r["growth"]
    return capital


def in_todays_money(plan: dict, inst: dict) -> float:
    """The capital with contributions fixed in euros, grown one month at a time in today's money: the month's growth
    above inflation, then the month's contribution, which a month more of inflation has made worth less."""
    r = grow(plan, inst, nominal=True)
    real, prices = (1 + r["growth"]) ** (1 / 12) - 1, (1 + FUND["inflation"] / 100) ** (1 / 12)
    capital = 0.0
    for month in range(1, 12 * r["payYears"] + 1):
        capital = capital * (1 + real) + of_month(r, month) / prices ** month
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
    """The state pension and any other income, what is deducted and their tax: the same for every instrument."""
    state = s["work"] * s["points"] * s["rentenwert"]
    state_year = 12 * state
    extra_year = 12 * s["extra"]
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
    # The state pension with nothing else, then the other income on top: what that adds is the other income's tax.
    state_income = state_year - deductions
    state_alone = year_tax(state_income)
    alone_income = state_income + extra_year
    alone = year_tax(alone_income)
    before = state_year + extra_year
    return {"state": state, "stateYear": state_year, "extraYear": extra_year, "healthBase": health_base, "subsidy": subsidy,
            "basicYear": basic_year, "leftover": leftover, "restYear": rest_year, "cap": cap,
            "healthYear": health_year, "deductions": deductions, "stateIncome": state_income, "stateAlone": state_alone,
            "extraTax": alone["total"] - state_alone["total"], "aloneIncome": alone_income, "alone": alone,
            "aloneRate": alone["total"] / before if before > 0 else math.nan, "next": marginal(alone["zve"])}


def on_top(b: dict, gross: float) -> dict:
    """A pension taxed by the tariff with the state pension and any other income: the tax on all less the tax without it."""
    yearly = 12 * gross
    both = year_tax(b["aloneIncome"] + yearly)
    tax_year = both["total"] - b["alone"]["total"]
    return {"yearly": yearly, "bothIncome": b["aloneIncome"] + yearly, "both": both, "taxYear": tax_year,
            "rate": tax_year / yearly if yearly > 0 else math.nan}


def gain_share(plan: dict) -> dict:
    """A fund's gain share, one for all withdrawals: a unit held `start` + 10 years, its advance sums taxed already."""
    r = (plan["market"] + FUND["inflation"]) / 100
    v = FUND["deemed"] / 100 * FUND["basiszins"] / 100
    held = plan["start"] + FUND["later"]
    grown = (1 + r) ** held
    limit = 1 - v / r if r > v else 0
    return {"r": r, "v": v, "held": held, "grown": grown, "limit": limit,
            "share": limit * (1 - 1 / grown) if limit > 0 else 0}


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
    return {"yearly": yearly, "profit": profit, "gain": gain, "exempt": exempt, "partial": partial, "taxable": taxable, "flat": flat,
            "bothIncome": b["aloneIncome"] + taxable, "both": both, "tariffTax": tariff_tax, "byTariff": by_tariff,
            "taxYear": tax_year, "rate": tax_year / yearly if yearly > 0 else math.nan}


def manual(gross: float, tax: float) -> dict:
    yearly = 12 * gross
    return {"yearly": yearly, "taxYear": yearly * tax / 100, "rate": tax / 100}


def compute(s: dict, inst: dict, nominal: bool = False) -> dict:
    """One instrument: its pension and the tax on it, as if it were the only one on top of the state pension and any
    other income."""
    g, b = grow(s, inst, nominal), base(s)
    mode = inst["taxMode"]
    t = on_top(b, g["gross"]) if mode == "income" else on_gain(b, g["gross"], 100 * gain_share(s)["share"]) \
        if mode == "gain" else manual(g["gross"], inst["tax"])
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
            "premium": premium, "basis": round(rng.uniform(0, premium), 2), "care": round(rng.uniform(0, 150), 2),
            "extra": rng.choice([0, 0, round(rng.uniform(0, 3_000), 2)])}


def random_inst(rng: random.Random) -> dict:
    return {"own": rng.choice([0, round(rng.uniform(1, 3_000), 2)]), "refund": round(rng.uniform(0, 60), 2),
            "fee": round(rng.uniform(0, 30), 2), "earlyYears": rng.choice([0, 0, rng.randint(1, 60)]),
            "earlyFee": round(rng.uniform(0, 40), 2), "yearlyFee": rng.choice([1.0, round(rng.uniform(0, 3), 2)]),
            "withdrawal": round(rng.uniform(0, 8), 2), "taxMode": rng.choice(list(USES)), "tax": round(rng.uniform(0, 50), 2)}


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
        r = grow(SHARED, ZUZAHLUNG)
        assert round(r["paid"], 2) == 1_886.79           # 1,000 ÷ (1 − 47 %)
        assert round(r["invested"], 2) == 1_754.72       # less the 7 % fee
        r = grow(SHARED, REGULAR)
        assert round(r["investedEarly"], 2) == 1_435.85 and round(r["invested"], 2) == 1_801.89   # less 23.9 %, then 4.5 %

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
            assert r["earlyYears"] == 0 and r["feeAll"] == inst["fee"]                # one fee on every contribution
            contract, invested = r["paid"] * months, r["invested"] * months
            return (round(r["grown"], 4), round(r["perEuro"], 2), round(r["perEuro"] - months, 2),
                    round(contract), round(contract - r["ownTotal"]), round(contract - invested), round(invested),
                    round(r["capital"] - invested))
        assert steps(ETF) == (5.1331, 1_119.83, 675.83, 444_000, 0, 0, 444_000, 675_828)
        assert steps(FLAT_LATER) == (4.6316, 1_050.07, 606.07, 837_736, 393_736, 37_698, 800_038, 1_092_063)


class TestTheFeeInTwoSteps:
    """Since 3.5 a fee on contributions may be another one for the first years. Pavel, 09.12.2026: the Nürnberger's fee
    is 24 % now and 4.5 % later; one number in the fee's field could stand for both, but it is no plain average and it
    depends on when the contributions stop."""

    def test_no_early_years_change_nothing(self):
        # To the last bit: an instrument without early years is the one of 3.4.
        for inst in (ETF, ZUZAHLUNG, FLAT_NOW, FLAT_LATER, BLANK):
            r = grow(SHARED, inst)
            assert r["earlyYears"] == 0 and r["earlyPerEuro"] == 0 and r["earlyShare"] == 0 and r["feeAll"] == inst["fee"]
            assert r["latePerEuro"] == r["perEuro"] and r["atStop"] == r["invested"] * r["perEuro"]
        # An early fee typed with no years for it is not read; the same fee twice is one fee.
        assert grow(SHARED, {**ETF, "earlyFee": 50})["capital"] == grow(SHARED, ETF)["capital"]
        twice = grow(SHARED, {**FLAT_LATER, "earlyYears": 5, "earlyFee": 4.5})
        assert math.isclose(twice["capital"], grow(SHARED, FLAT_LATER)["capital"], rel_tol=1e-14) and twice["feeAll"] == 4.5

    def test_early_years_past_the_last_contribution_cover_them_all(self):
        r = grow({**SHARED, "years": 2, "start": 2}, REGULAR)
        assert r["earlyYears"] == 2 and r["latePerEuro"] == 0 and r["earlyShare"] == 1 and r["feeAll"] == 23.9
        assert math.isclose(r["capital"], grow({**SHARED, "years": 2, "start": 2}, FLAT_NOW)["capital"], rel_tol=1e-14)

    def test_the_two_sums_the_page_writes_out(self):
        # capital = contribution₁ × Σ over the first M contributions, which have lain N − M … N − 1 months, plus
        # contribution₂ × Σ over the other N − M, which have lain 0 … N − M − 1 months.
        r = grow(SHARED, REGULAR)
        i, months, first = r["monthly"], 444, 36
        early = sum((1 + i) ** k for k in range(months - first, months))
        late = sum((1 + i) ** k for k in range(months - first))
        assert math.isclose(early, r["earlyPerEuro"], rel_tol=1e-11) and math.isclose(late, r["latePerEuro"], rel_tol=1e-12)
        assert math.isclose(r["investedEarly"] * early + r["invested"] * late, r["atStop"], rel_tol=1e-12)
        assert round(r["lateGrown"], 4) == 4.0903                           # 34 years of growth
        assert (round(r["perEuro"], 2), round(r["latePerEuro"], 2), round(r["earlyPerEuro"], 2)) == (1_050.07, 893.54, 156.52)
        assert round(r["capital"], 2) == 1_834_807.79
        # Where the capital comes from: what the fees took in euros is each fee on its own contributions.
        reached = r["investedEarly"] * first + r["invested"] * (months - first)
        assert (round(r["paid"] * months), round(r["paid"] * months - reached), round(reached), round(r["capital"] - reached)) == \
               (837_736, 50_875, 786_860, 1_047_947)

    def test_one_fee_gives_the_same_capital(self):
        r = grow(SHARED, REGULAR)
        assert round(100 * r["earlyShare"], 1) == 14.9 and round(r["feeAll"], 2) == 7.39
        assert round(23.9 * 0.149 + 4.5 * 0.851, 2) == 7.39                 # as the page writes it, with rounded shares
        assert round(4.5 + 19.4 * 36 / 444, 2) == 6.07                      # the plain average over the contributions is less
        rng = random.Random(20261209)
        cases = [(SHARED, REGULAR)] + [(random_shared(rng), {**random_inst(rng), "earlyYears": rng.randint(1, 40)}) for _ in range(300)]
        for nominal in (False, True):
            for plan, inst in cases:
                two = grow(plan, inst, nominal)
                one = grow(plan, {**inst, "earlyYears": 0, "fee": two["feeAll"]}, nominal)
                assert math.isclose(one["capital"], two["capital"], rel_tol=1e-9, abs_tol=1e-6), (plan, inst)
                assert min(inst["fee"], inst["earlyFee"]) - 1e-9 <= two["feeAll"] <= max(inst["fee"], inst["earlyFee"]) + 1e-9

    def test_it_depends_on_when_the_contributions_stop(self):
        fees = {years: round(grow({**SHARED, "years": years}, REGULAR)["feeAll"], 1) for years in (2, 3, 5, 10, 20, 30, 37)}
        assert fees == {2: 23.9, 3: 23.9, 5: 16.6, 10: 11.2, 20: 8.5, 30: 7.7, 37: 7.4}
        # Years of waiting after the last contribution change nothing, and neither do the contribution or the refund.
        ten = grow({**SHARED, "years": 10}, REGULAR)["feeAll"]
        assert ten == grow({"years": 10, "start": 10, "market": 5}, REGULAR)["feeAll"]
        assert ten == grow({**SHARED, "years": 10}, {**REGULAR, "own": 250, "refund": 30})["feeAll"]
        # A market that grows faster weighs the first contributions more.
        assert [round(grow({**SHARED, "market": m}, REGULAR)["feeAll"], 2) for m in (3, 5, 7)] == [6.73, 7.39, 8.1]
        # Fixed in euros, the first contributions are worth the most: the one fee is higher.
        assert round(grow(SHARED, REGULAR, nominal=True)["feeAll"], 2) == 8.13

    def test_three_years_stand_for_the_contracts_schedule(self):
        # The acquisition costs (A+V) are 2.5 % of the agreed contributions, charged over 60 months: 500 € × 468 months
        # from 11.2024, and the raise of 250 € × 463 months from 04.2025. The insurer's certificate for 2025 names
        # 1,680.32 €: 12 months of the first, 9 of the second and 2.5 % of the 3,050 € top-up of that year.
        base, more = 0.025 * 500 * 468 / 60, 0.025 * 250 * 463 / 60
        assert base == 97.5 and round(more, 2) == 48.23
        assert abs(12 * base + 9 * more + 0.025 * 3_050 - 1_680.32) < 0.011
        assert round(100 * (base + more) / 750, 1) == 19.4 and round(4.5 + 19.4, 1) == REGULAR["earlyFee"]
        left = 34 * base + 39 * more                                         # from 01.2027: to 10.2029 and to 03.2030
        assert round(left) == 5_196 and round(36 * (base + more)) == 5_246
        # Month by month on the exact schedule, the capital is 0.02 % above the one with 23.9 % for 3 years.
        r = grow(SHARED, REGULAR)
        exact = 0.0
        for month in range(1, 445):
            fee = 4.5 + 100 * ((base if month <= 34 else 0) + (more if month <= 39 else 0)) / 750
            exact = exact * (1 + r["monthly"]) + r["paid"] * (1 - fee / 100)
        assert 0.9997 < r["capital"] / exact < 0.9998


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

    def test_other_income_joins_the_state_pension_in_the_tariff(self):
        # Pavel, 09.12.2026: «доп доход, который идет в шкалу налога. Например это доход с недвижимости. По умолчанию
        # - 0». Typed after its own costs (rent less the flat's costs, interest and depreciation, as in Anlage V), it
        # joins the state pension in the tariff, and its tax is what it adds there. Health insurance stays as it was:
        # the KVdR charges nothing on rent (§237 SGB V), and a private premium does not depend on income.
        rng = random.Random(29)
        for _ in range(300):
            s, extra = {**random_shared(rng), "extra": 0}, round(rng.uniform(1, 3_000), 2)
            none, b = base(s), base({**s, "extra": extra})
            assert none["alone"] == none["stateAlone"] and none["extraTax"] == 0 and none["aloneIncome"] == none["stateIncome"]
            assert b["stateAlone"] == none["alone"] and b["deductions"] == none["deductions"]
            assert b["extraYear"] == 12 * extra and b["aloneIncome"] == b["stateIncome"] + 12 * extra
            assert b["extraTax"] == b["alone"]["total"] - b["stateAlone"]["total"] >= 0

    def test_pinned_other_income(self):
        # 800 € a month of rent after costs: taxable income 37,250 → 46,850 €, 3,107 € a year of tax on the rent.
        b = base(RENT)
        assert (b["stateAlone"]["zve"], b["alone"]["zve"], b["alone"]["total"], b["extraTax"]) == (37_250, 46_850, 9_459, 3_107)
        assert round(b["extraTax"] / b["extraYear"] * 100, 1) == 32.4
        assert round(b["aloneRate"] * 100, 2) == 19.35 and round(b["next"] * 100, 1) == 34.0
        results = [compute(RENT, p) for p in PRESETS]
        assert [round(r["net"], 2) for r in results] == [2_895.15, 2_624.87, 2_635.14]
        assert [round(r["rate"] * 100, 1) for r in results] == [11.4, 42.8, 42.8]
        for p, r in zip(PRESETS, results):     # every instrument sits on top of the state pension and the rent
            assert r["bothIncome"] == b["aloneIncome"] + (12 * r["gross"] if p["taxMode"] == "income" else r["taxable"])
        # The fund still pays the flat rate, so the rent costs it nothing; the Nürnbergers' pensions sit 9,600 € higher
        # up the tariff and lose 117 € a month each.
        assert not results[0]["byTariff"] and results[0]["net"] == compute(SHARED, ETF)["net"]
        assert [round(compute(SHARED, p)["net"] - r["net"]) for p, r in zip(PRESETS, results)] == [0, 117, 117]
        # Five years of work and 300 € of rent stay under the basic allowance: the tariff still wins for the fund.
        small = compute({**SHARED, "work": 5, "extra": 300}, ETF)
        assert base({**SHARED, "work": 5, "extra": 300})["extraTax"] == 0 and small["byTariff"] and small["tariffTax"] == 1_868

    def test_without_the_health_deduction_it_is_the_big_pages_tax(self):
        rng = random.Random(11)
        assert ref.DEDUCTIONS == 102 + 36 and ref.RENTENWERT == SHARED["rentenwert"]
        assert ref.DEFAULTS["state"]["points"] == SHARED["points"]
        assert ref.DEFAULTS["state"]["years_before"] + ref.DEFAULTS["state"]["years_from"] == SHARED["work"]
        for _ in range(500):
            state, extra = round(rng.uniform(0, 4_000), 2), round(rng.uniform(0, 8_000), 2)
            b = base({"work": 1, "points": 1, "rentenwert": state, "mode": "gkv", "health": 0, "extra": 0})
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
        assert not etf["byTariff"] and etf["tariffTax"] == 5_676
        small = compute({**SHARED, "work": 5}, ETF)                         # five years of work: the tariff is lower
        assert small["byTariff"] and small["tariffTax"] == 986 and small["taxYear"] == 986

    def test_small_gains_stay_untaxed(self):
        r = on_gain(base(SHARED), ALLOWANCE / 2 / 12 / 0.7 / 0.495, 49.5)   # a taxable gain of half the allowance
        assert r["taxable"] == 0 and r["taxYear"] == 0 and not r["byTariff"]

    def test_pinned_etf_tax(self):
        r = compute(SHARED, ETF)
        assert round(r["profit"], 4) == 65.1721 and round(r["yearly"], 2) == 39_193.97 and round(r["gain"], 2) == 25_543.52
        assert round(r["partial"], 2) == 17_880.46 and round(r["taxable"], 2) == 16_880.46
        assert round(r["flat"], 2) == 4_452.22 and r["both"]["zve"] == 54_130
        assert round(r["rate"] * 100, 2) == 11.36 and round(r["tax"], 2) == 371.02

    def test_a_rate_typed_in(self):
        r = compute(SHARED, {**ETF, "taxMode": "manual", "tax": 25})
        assert r["rate"] == 0.25 and math.isclose(r["tax"], r["gross"] * 0.25, rel_tol=1e-15)


def fifo_shares(market: float, years: int, start: int, rate: float = 0.035, pay_years: int = 30,
                held: list[float] | None = None, nominal: bool = False) -> list[float]:
    """The taxable share of each year's withdrawals, every month's contribution a lot, sold first in, first out.

    In nominal euros: 1 € of today's money a month (so growing with prices, 2 %), bought at each month's end into a
    fund growing at `market` above inflation less its 0.07 % TER. Each year's Vorabpauschale (§18 InvStG: 70 % of the
    Basiszins times the price on the first day, at most the year's rise, a twelfth less for each month before a lot was
    bought) adds to a lot's basis, since the gain at the sale is reduced by it (§19 Abs. 1 InvStG); its tax is paid
    from outside while saving and by selling units each January in retirement. Withdrawals: `rate` of the capital the
    payouts start with, raised with prices every year, sold in twelve parts. The same arithmetic as the analysis that
    found the page's rule (gain share 63.8 % in the first year of payouts, 67.1 % in the 30th, 65.5 % on average).
    Given a list as `held`, it gets each payout year's average years held of the units sold for the withdrawals.
    With `nominal`, the contributions are 1 € a month in actual euros instead, as on the page built with contributions
    fixed in euros.
    """
    infl, basiszins, ter, tax = 0.02, 0.032, 0.0007, GAIN_RATE * (1 - EXEMPT)
    growth = (1 + market) * (1 + infl) * (1 - ter) - 1
    g, q = (1 + growth) ** (1 / 12) - 1, (1 + infl) ** (1 / 12)
    lots: list[list[float]] = []            # [units, basis, year, month], oldest first
    first, price, due = 0, 1.0, 0.0
    ages: list[tuple[float, float]] = []    # this payout year's (euros, years held) of every lot sold

    def advance(year: int, p0: float) -> float:
        per_unit, total = min(0.7 * basiszins * p0, max(price - p0, 0.0)), 0.0
        for lot in lots[first:]:
            deemed = lot[0] * per_unit * (12 if lot[2] < year else 13 - lot[3]) / 12
            lot[1] += deemed
            total += deemed
        return total * tax                  # the tax due on it

    def sell(amount: float, net: bool = False, now: float | None = None) -> float:
        """Sell `amount` euros, or (net) enough that `amount` is left after the sale's own tax; return the gain.
        At `now` (years since the first contribution) it also notes how long each lot sold was held."""
        nonlocal first
        gain = 0.0
        while amount > 1e-12 and first < len(lots):
            lot = lots[first]
            worth = lot[0] * price
            keep = 1 - max(0.0, 1 - lot[1] / worth) * tax if net else 1.0
            take = min(amount / keep, worth)
            part = take / worth
            if now is not None:
                ages.append((take, now - (lot[2] - 1 + lot[3] / 12)))
            gain += take - lot[1] * part
            if part > 1 - 1e-12:
                first += 1
            else:
                lot[0] *= 1 - part
                lot[1] *= 1 - part
            amount -= take * keep
        return gain

    for year in range(1, start + 1):
        p0 = price
        for month in range(1, 13):
            price *= 1 + g
            if year <= years:
                euros = 1.0 if nominal else q ** (12 * (year - 1) + month)
                lots.append([euros / price, euros, year, month])
        due = advance(year, p0)
    target, shares = rate * sum(lot[0] for lot in lots[first:]) * price, []
    for year in range(start + 1, start + pay_years + 1):
        p0, gain, ages = price, 0.0, []
        for month in range(12):
            price *= 1 + g
            if month == 0:
                sell(due, net=True)
            gain += sell(target / 12, now=year - 1 + (month + 1) / 12)
        due = advance(year, p0)
        shares.append(gain / target)
        if held is not None:
            held.append(sum(w * a for w, a in ages) / sum(w for w, _ in ages))
        target *= 1 + infl
    return shares


class TestTheGainShare:
    def test_the_formula(self):
        g = gain_share(SHARED)
        assert g["r"] == 0.07 and math.isclose(g["v"], 0.0224) and g["held"] == 47
        assert math.isclose(g["limit"], 0.68) and round(g["share"] * 100, 2) == 65.17
        # As written out: (1 − 2.24 % ÷ 7 %) × (1 − 1 ÷ 1.07^47) = 0.68 × 0.9584.
        assert round(1 - 1 / 1.07 ** 47, 4) == 0.9584 and round(0.68 * (1 - 1 / 1.07 ** 47) * 100, 2) == 65.17
        # The share grows with the years a unit is held and with the growth, and never reaches 1 − v/r.
        shares = [gain_share({**SHARED, "start": n})["share"] for n in range(0, 81)]
        assert shares == sorted(shares) and shares[-1] < g["limit"]
        assert gain_share({**SHARED, "market": 6})["share"] > g["share"]
        # Advance sums as large as the growth leave no gain to tax (the Vorabpauschale is at most the year's rise), and
        # no growth leaves none either; never a negative zero for the page to write.
        for market in (0, -0.24, -2, -5, -50):
            share = gain_share({**SHARED, "market": market})["share"]
            assert share == 0 and math.copysign(1, share) == 1, market
        assert gain_share({**SHARED, "market": 0.25})["share"] > 0

    def test_it_is_the_average_of_thirty_years_sold_first_in_first_out(self):
        shares = fifo_shares(0.05, 37, 37)
        mean = sum(shares) / len(shares)
        assert round(shares[0] * 100, 1) == 63.8 and round(shares[-1] * 100, 1) == 67.1 and round(mean * 100, 1) == 65.5
        assert shares == sorted(shares)                     # later sales take units held longer
        assert abs(gain_share(SHARED)["share"] - mean) < 0.004

    def test_the_units_sold_are_held_longer_but_the_ten_years_are_fitted(self):
        # At the defaults the queue reaches the lots of about the 16th year of contributions by the 30th year of payouts:
        # the units sold were held 37 years at first and 51 at the end, about 7 years more on average, not 10. The
        # other years make up for the formula pricing each unit's gain a little low (the year of a sale is never taxed in
        # advance), so the page calls the 10 fitted to this calculation, not derived (3.4).
        held: list[float] = []
        shares = fifo_shares(0.05, 37, 37, held=held)
        assert round(held[0]) == 37 and round(held[-1]) == 51 and held == sorted(held)
        assert 6 < sum(held) / len(held) - 37 < 8
        g = gain_share(SHARED)
        unit = lambda years: g["limit"] * (1 - (1 + g["r"]) ** -years)
        assert shares[0] > unit(held[0]) + 0.009 and shares[-1] > unit(held[-1]) + 0.009

    def test_ten_years_more_is_within_two_and_a_half_points(self):
        # What the page says: with the market 3–6 % above inflation, 5–37 years of contributions, payouts in 20–37 years
        # and withdrawals of 3–4 % a year, the formula is at most 2.5 points from the lot-by-lot average; at 3.5 %, 2.
        # The corners hold the extremes (at 3 %: 4 %, 20, 5 years; at 4 %: 3 %, 31, 31 years).
        worst = {}
        for rate in (0.03, 0.035, 0.04):
            for market in (3, 4, 4.5, 5, 6):
                for start in (20, 25, 30, 31, 37):
                    for years in (5, 10, 20, 30, 31, 37):
                        if years <= start:
                            shares = fifo_shares(market / 100, years, start, rate)
                            gap = gain_share({"market": market, "start": start})["share"] - sum(shares) / len(shares)
                            worst[rate] = max(worst.get(rate, 0), abs(gap))
        assert max(worst.values()) <= 0.025 and worst[0.035] <= 0.0201, worst
        assert max(worst.values()) > 0.024                  # and the page does not claim less than it can


class TestTheInstruments:
    def test_pinned_defaults(self):
        results = [compute(SHARED, p) for p in PRESETS]
        assert [round(r["capital"], 2) for r in results] == [1_119_827.75, 1_834_807.79, 1_842_569.18]
        assert [round(r["gross"], 2) for r in results] == [3_266.16, 4_587.02, 4_606.42]
        assert [round(r["taxYear"], 2) for r in results] == [4_452.22, 22_140.96, 22_250.62]
        assert [round(r["net"], 2) for r in results] == [2_895.15, 2_741.94, 2_752.20]
        assert [r["both"]["zve"] for r in results[1:]] == [92_294, 92_527]
        assert [round(r["rate"] * 100, 1) for r in results] == [11.4, 40.2, 40.3]
        # The two cards 3.4 had instead of the regular one, a single fee each, are what they were.
        flat = [compute(SHARED, p) for p in (FLAT_NOW, FLAT_LATER)]
        assert [round(r["capital"], 2) for r in flat] == [1_507_736.71, 1_892_100.61]
        assert [round(r["net"], 2) for r in flat] == [2_308.55, 2_817.84]

    def test_each_tax_is_on_top_of_the_state_pension_alone(self):
        b = base(SHARED)
        for p in PRESETS[1:]:
            r = compute(SHARED, p)
            assert r["taxYear"] == r["both"]["total"] - b["alone"]["total"]
            assert r["bothIncome"] == b["aloneIncome"] + 12 * r["gross"]


# --- The page's JavaScript -----------------------------------------------------------------------------------

def run_js(cases: list[dict], xs: list[float], html: str = HTML) -> dict:
    model = re.search(r'<script id="model">(.*?)</script>', html, re.S).group(1)
    harness = """
const req = JSON.parse(require('fs').readFileSync(0, 'utf8')), T = MODEL.TAX;
process.stdout.write(JSON.stringify({shared: MODEL.SHARED, planKeys: MODEL.PLAN_KEYS, sharedKeys: MODEL.SHARED_KEYS,
  sharedUses: MODEL.SHARED_USES, keys: MODEL.KEYS, uses: MODEL.USES, modes: MODEL.TAX_MODES, presets: MODEL.PRESETS,
  blank: MODEL.BLANK, limits: MODEL.LIMITS, fund: MODEL.FUND, gain: T.GAIN, subsidy: T.SUBSIDY, caps: [T.CAP, T.CAP_ALONE],
  breaks: T.BREAKS, soliStart: T.SOLI_START, soliFull: T.SOLI_FULL, healthCap: T.HEALTH_CAP,
  results: req.cases.map(c => MODEL.compute(c.s, c.inst)), bases: req.cases.map(c => T.base(c.s)),
  shares: req.cases.map(c => MODEL.gainShare(c.s)),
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
        for case, got, got_base, got_share in zip(cases, out["results"], out["bases"], out["shares"]):
            same(got, compute(case["s"], case["inst"]), case)
            same(got_base, base(case["s"]), case)
            same(got_share, gain_share(case["s"]), case)

    def test_pinned_defaults(self, js):
        results = js[2]["results"][:3]
        assert [round(r["capital"], 2) for r in results] == [1_119_827.75, 1_834_807.79, 1_842_569.18]
        assert [round(r["net"], 2) for r in results] == [2_895.15, 2_741.94, 2_752.20]
        assert round(results[1]["feeAll"], 2) == 7.39

    def test_the_defaults_are_the_three_instruments(self, js):
        out = js[2]
        assert out["shared"] == SHARED and out["planKeys"] == PLAN_KEYS and out["sharedKeys"] == SHARED_KEYS
        assert out["sharedUses"] == SHARED_USES
        assert out["keys"] == KEYS and out["uses"] == USES and out["modes"] == list(USES)
        assert out["presets"] == PRESETS and out["blank"] == BLANK and out["fund"] == FUND
        assert out["gain"] == {"rate": GAIN_RATE, "exempt": EXEMPT, "allowance": ALLOWANCE}
        assert out["subsidy"] == SUBSIDY and out["caps"] == [CAP, CAP_ALONE] and out["healthCap"] == HEALTH_CAP

    def test_limits_keep_the_formula_defined(self, js):
        limits = js[2]["limits"]
        assert set(limits) == {*SHARED_KEYS, *KEYS}
        assert limits["refund"][1] < 100                    # X ÷ (1 − r)
        assert limits["market"][0] - limits["yearlyFee"][1] > -100   # (1 + g)^(1/12)
        assert all(limits[k][2] for k in ("years", "start", "work", "earlyYears"))   # whole years
        assert limits["earlyYears"] == limits["years"] and limits["earlyFee"] == limits["fee"]
        assert limits["basis"] == limits["premium"]         # and the page keeps the basic part within the premium
        assert limits["tax"][:2] == [0, 100]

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

LANGS = ["ru", "en", "de"]


def script(name: str, html: str = HTML) -> str:
    return re.search(rf'<script id="{name}">(.*?)</script>', html, re.S).group(1)


def without_key(p: dict) -> dict:
    return {k: v for k, v in p.items() if k != "key"}


def scenario(name: str, insts: list[dict], **shared) -> dict:
    return {"name": name, "s": {**SHARED, **shared}, "insts": [without_key(i) for i in insts]}


# Every branch of the arithmetic written out, for the texts to be read in every language.
NOW = REGULAR
SCENARIOS = [
    scenario("defaults", PRESETS),
    scenario("statutory insurance", [ETF, NOW, {**BLANK, "tax": 25}], mode="gkv"),
    scenario("statutory insurance, capped", [NOW], mode="gkv", rentenwert=80),
    scenario("the tariff wins for the ETF", [ETF, NOW], work=5),
    scenario("a subsidy beyond the basic share and care", [NOW], basis=50, care=10),
    scenario("the basic share and care above the cap", [NOW], work=10),
    scenario("the whole premium counts", [NOW], premium=200, basis=150, care=20),
    scenario("no state pension", [ETF, NOW, BLANK], work=0),
    scenario("no state pension, statutory insurance", [ETF], mode="gkv", work=0),
    scenario("the first zone", [{**NOW, "own": 50}], work=17),
    scenario("the top zone", [{**NOW, "own": 10_000}, {**ETF, "own": 10_000}], work=70, points=3, rentenwert=200),
    scenario("one year, one point", [NOW], work=1, points=1),
    scenario("losses", [{**ETF, "yearlyFee": 1}, {**NOW, "yearlyFee": 1}], market=-5),
    scenario("no growth", [{**ETF, "yearlyFee": 1}, {**BLANK, "yearlyFee": 1, "tax": 10}], market=1),
    scenario("the advance sums take all the growth", [ETF], market=0),
    scenario("no contributions", [ETF, NOW], years=0, start=0),
    scenario("one year of contributions", [ETF], years=1, start=1),
    scenario("withdrawals start later", [ETF, NOW], years=30, start=37),
    scenario("withdrawals start earlier", [ETF], years=37, start=30),
    scenario("no withdrawal", [{**ETF, "withdrawal": 0}, {**NOW, "withdrawal": 0}, {**BLANK, "withdrawal": 0, "tax": 20}]),
    scenario("a small gain", [{**ETF, "own": 50}]),
    scenario("no fees", [BLANK, {**BLANK, "refund": 30}]),
    # The fee on contributions in two steps (3.5): with no growth, with every contribution in the early years, with
    # the same fee twice, with nothing taken at first or nothing after, and with one fee as 3.4 had it.
    scenario("two fees and no growth", [{**NOW, "yearlyFee": 1}], market=1),
    scenario("every contribution in the early years", [NOW, {**NOW, "earlyFee": 0}], years=2, start=2),
    scenario("the same fee twice", [{**NOW, "earlyFee": 4.5}]),
    scenario("no fee at first, no fee after", [{**NOW, "earlyFee": 0}, {**NOW, "fee": 0}, {**ETF, "earlyYears": 1, "earlyFee": 5}]),
    scenario("one fee", [FLAT_NOW, FLAT_LATER]),
    # Other income (3.6): rent at the defaults, with statutory insurance, small enough to stay untaxed while the tariff
    # wins for the fund, with no state pension, and under the deductions.
    scenario("other income", PRESETS, extra=800),
    scenario("other income, statutory insurance", [NOW], mode="gkv", extra=800),
    scenario("other income, the tariff wins for the ETF", [ETF, NOW], work=5, extra=300),
    scenario("other income, no state pension", [ETF, NOW], work=0, extra=800),
    scenario("other income under the deductions", [NOW], work=1, points=1, extra=50),
]
NUMBERS = [0, 1234.5, -5, 0.004, -0.4, 51944, 1.925, 42.52, 1_000_000.125, 26.375, 12.5]
TYPED = ["1,925", "1.925", "51 944", "51.944", "51,944", "51.944,5", "51,944.5", "−5", "-5", "", "abc", "1.2.3", ",5",
         "3.5", "3,5", "0.500", "1,000", "10.000"]
# A point or comma that groups thousands where the language groups with it; otherwise the decimal separator.
READ = {"ru": [1.925, 1.925, 51944, 51.944, 51.944, 51944.5, 51944.5, -5, -5, None, None, None, 0.5, 3.5, 3.5, 0.5, 1, 10],
        "en": [1925, 1.925, 51944, 51.944, 51944, 51944.5, 51944.5, -5, -5, None, None, None, 0.5, 3.5, 3.5, 0.5, 1000, 10],
        "de": [1.925, 1925, 51944, 51944, 51.944, 51944.5, 51944.5, -5, -5, None, None, None, 0.5, 3.5, 3.5, 0.5, 1, 10000]}

TEXT_HARNESS = r"""
const req = JSON.parse(require('fs').readFileSync(0, 'utf8')), M = MODEL, T = M.TAX;
const shape = v => (typeof v === 'function' ? 'function' : Array.isArray(v) ? v.map(shape)
  : v && typeof v === 'object' ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, shape(x)])) : typeof v);
const strings = v => (typeof v === 'string' ? v : Array.isArray(v) ? v.map(strings)
  : v && typeof v === 'object' ? Object.fromEntries(Object.entries(v).filter(([, x]) => typeof x !== 'function').map(([k, x]) => [k, strings(x)])) : null);
const num = x => (Number.isFinite(x) ? x : null);
const out = {};
for (const code of Object.keys(TEXT)) {
  const E = EXPLAIN(code), t = TEXT[code], K = t.num, rendered = [];
  for (const sc of req.scenarios) {
    const s = sc.s, b = T.base(s), rs = sc.insts.map(inst => M.compute(s, inst)), max = Math.max(0, ...rs.map(r => r.net));
    const one = {name: sc.name, plan: E.planNote(s, true), state: E.stateLine(b), result: E.sharedResult(s, b, true), how: E.sharedHow(s, b), insts: []};
    sc.insts.forEach((inst, i) => {
      const r = rs[i], it = {id: i + 1, name: '', v: Object.fromEntries(Object.entries(inst).map(([k, x]) => [k, typeof x === 'number' ? K.inStr(x) : x]))};
      const x = {card: E.instHtml(it, true, true), sum: E.sumHtml(inst, r, b), how: E.instHow(s, b, inst, r), bar: E.barHtml(it, inst, r, max), chart: ''};
      const income = inst.taxMode === 'income' && r.yearly > 0, gain = inst.taxMode === 'gain' && r.byTariff;
      if (income || gain) {
        const parts = {s: b.stateAlone.zve, a: b.alone.zve, stateTotal: b.stateAlone.total, extraTax: b.extraTax};
        const d = income ? {kind: 'income', ...parts, b: r.both.zve, rate: r.rate, taxYear: r.taxYear}
          : {kind: 'gain', ...parts, b: r.both.zve, rate: r.tariffTax / r.taxable, flat: T.GAIN.rate, tariffTax: r.tariffTax, flatTax: r.flat};
        x.chart = [E.chart.legend(d, d.b > d.a, gain), E.chart.aria(d, d.b > d.a, gain), E.chart.average(d.rate),
                   ...[[0, 'state'], [d.s / 2, 'state'], [(d.s + d.a) / 2, 'extra'], [(d.a + d.b) / 2, gain ? 'gain' : 'pension'],
                       [d.b + 5000, '']].map(([v, p]) => E.chart.tip(v, p))].join('\n');
      }
      one.insts.push(x);
    });
    rendered.push(one);
  }
  const bad = [E.planNote(M.SHARED, false), E.sharedResult(M.SHARED, null, false), E.sharedResult(M.SHARED, null, true),
               E.sharedResult({...M.SHARED, mode: 'gkv'}, null, true), E.stateLine(null), E.instNote(true), E.instNote(false),
               E.barHtml({id: 1, name: '', v: {}}, {}, null, 1), E.chart.aria({a: 30000, b: 30000}, false, false)];
  out[code] = {shape: shape(t), strings: strings(t), rendered, bad, scale: E.scaleHtml(),
    words: {newName: t.newName(3), removed: t.removed('X'), copySuffix: t.copySuffix, ticks: [E.chart.y(10), E.chart.x(25000)]},
    money: req.numbers.map(x => [K.eur0(x), K.eur2(x), K.pc(x), K.pc1(x / 10000), K.n2(x), K.fmt(x, 0)]),
    typed: req.typed.map(s => num(K.parse(s))), fields: req.numbers.map(x => K.inStr(x)),
    back: req.numbers.map(x => num(K.parse(K.inStr(x))))};
}
process.stdout.write(JSON.stringify(out));
"""


def render_texts(html: str) -> dict:
    code = script("model", html) + script("text", html) + script("explain", html) + TEXT_HARNESS
    proc = subprocess.run(["node", "-e", code], input=json.dumps({"scenarios": SCENARIOS, "numbers": NUMBERS, "typed": TYPED}),
                          capture_output=True, text=True, check=True, timeout=60)
    return json.loads(proc.stdout)


@pytest.fixture(scope="module")
def page():
    return render_texts(HTML)


@pytest.fixture(scope="module")
def nominal_page():
    return render_texts(NOMINAL_HTML)


@pytest.fixture(scope="module", params=["main", "contributions fixed in euros"])
def any_page(request):
    """The checks every build must pass: the main page, then the one with contributions fixed in euros."""
    return request.getfixturevalue("page" if request.param == "main" else "nominal_page")


def texts(lang: dict):
    """Every text one language can show: the fixed ones, the scale, every branch written out, what is wrong."""
    def flat(v):
        if isinstance(v, str):
            yield v
        elif isinstance(v, list):
            for x in v:
                yield from flat(x)
        elif isinstance(v, dict):
            for x in v.values():
                yield from flat(x)
    yield from flat(lang["strings"])
    yield lang["scale"]
    yield from lang["bad"]
    yield from flat(lang["words"])
    for one in lang["rendered"]:
        yield from (one["plan"], one["state"], one["result"], one["how"])
        for inst in one["insts"]:
            yield from inst.values()


def pct(code: str, x: float) -> str:
    """A percentage as the fixed texts write it."""
    return f"{x:g}%" if code == "en" else f"{x:g}".replace(".", ",") + "&nbsp;%"


METHOD = {
    "ru": ["X ÷ (1 − r) × (1 − f)", "<code>g = рост − комиссия</code>", "i = (1 + g)^(1/12) − 1", "V × ((1 + g)^n − 1) ÷ i",
           "× (1 + g)^(годы ожидания)", "капитал × изъятие ÷ 12",
           "<code>налог(гос.\u00a0пенсия + другой доход + эта пенсия) − налог(гос.\u00a0пенсия + другой доход)</code>",
           "<code>(изъятие × доля прибыли × 70&nbsp;% − 1&nbsp;000&nbsp;€) × 26,375&nbsp;%</code>",
           "<code>доля = (1 − v ÷ r) × (1 − 1 ÷ (1 + r)^T)</code>", "T — годы до выплат + 10", "<code>налог = пенсия × ставка</code>"],
    "en": ["X ÷ (1 − r) × (1 − f)", "<code>g = growth − fee</code>", "i = (1 + g)^(1/12) − 1", "V × ((1 + g)^n − 1) ÷ i",
           "× (1 + g)^(years of waiting)", "capital × withdrawal ÷ 12",
           "<code>tax(state pension + other income + this pension) − tax(state pension + other income)</code>",
           "<code>(withdrawal × gain share × 70% − €1,000) × 26.375%</code>",
           "<code>share = (1 − v ÷ r) × (1 − 1 ÷ (1 + r)^T)</code>", "T the years until payouts plus 10", "<code>tax = pension × rate</code>"],
    "de": ["X ÷ (1 − r) × (1 − f)", "<code>g = Rendite − Kosten</code>", "i = (1 + g)^(1/12) − 1", "V × ((1 + g)^n − 1) ÷ i",
           "× (1 + g)^(Wartejahre)", "Kapital × Entnahme ÷ 12",
           "<code>Steuer(gesetzliche Rente + weitere Einkünfte + diese Rente) − Steuer(gesetzliche Rente + weitere Einkünfte)</code>",
           "<code>(Entnahme × Gewinnanteil × 70&nbsp;% − 1.000&nbsp;€) × 26,375&nbsp;%</code>",
           "<code>Gewinnanteil = (1 − v ÷ r) × (1 − 1 ÷ (1 + r)^T)</code>", "T den Jahren bis zur Auszahlung plus 10",
           "<code>Steuer = Rente × Steuersatz</code>"],
}
DEFAULTS = {   # what the section on the defaults must name, each language's way
    "ru": ["Взносы 37&nbsp;лет", "40&nbsp;лет по 1,925 балла", "42,52&nbsp;€", "20&nbsp;350&nbsp;€", "26,375&nbsp;%", "30&nbsp;%",
           "1&nbsp;000&nbsp;€", "638&nbsp;€", "349&nbsp;€", "57&nbsp;€", "15,7&nbsp;%", "638 × 84,3&nbsp;% ≈ 538&nbsp;€",
           "349 ÷ 1,1 ≈ 317&nbsp;€", "Это полные взносы, вместе 695&nbsp;€ в месяц",
           "возврат за год без счетов (Pauschalerstattung) из них не вычтен",
           "при этих числах 65,17&nbsp;%", "Налог — как с пенсии, по шкале вместе с гос.\u00a0пенсией",
           "Другого дохода на пенсии нет."],
    "en": ["37 years", "40 years at 1.925 points", "€42.52", "€20,350", "26.375%", "30%", "€1,000", "€638", "€349", "€57",
           "15.7%", "638 × 84.3% ≈ €538", "349 ÷ 1.1 ≈ €317", "€695", "Pauschalerstattung", "65.17% with these numbers",
           "No other income in retirement."],
    "de": ["37 Jahre", "40 Jahre mit je 1,925 Entgeltpunkten", "42,52&nbsp;€", "20.350&nbsp;€", "26,375&nbsp;%", "30&nbsp;%",
           "1.000&nbsp;€", "638&nbsp;€", "349&nbsp;€", "57&nbsp;€", "15,7&nbsp;%", "638 × 84,3&nbsp;% ≈ 538&nbsp;€",
           "349 ÷ 1,1 ≈ 317&nbsp;€", "695&nbsp;€", "Pauschalerstattung", "mit diesen Zahlen 65,17&nbsp;%",
           "Keine weiteren Einkünfte im Ruhestand."],
}
BAD = re.compile(r"undefined|NaN|\[object|\bnull\b|Infinity|\$\{|=>")


@needs_node
class TestTheText:
    def test_the_method_writes_out_each_formula(self, page):
        for code in LANGS:
            method = page[code]["strings"]["method"]
            for formula in METHOD[code]:
                assert formula in method, (code, formula)
        assert round((1 - EXEMPT) * 100) == 70 and round(GAIN_RATE * 100, 3) == 26.375

    def test_the_defaults_section_names_every_default(self, page):
        for code in LANGS:
            text = page[code]["strings"]["defaults"]
            for want in [*DEFAULTS[code], pct(code, SHARED["market"]), pct(code, SHARED["health"]),
                         pct(code, round(SUBSIDY * 100, 2))]:
                assert want in text, (code, want)
            for p in PRESETS:
                for k in ["refund", "fee", "earlyFee", "yearlyFee", "withdrawal"]:
                    if p[k]:
                        assert pct(code, p[k]) in text, (code, p["key"], k)

    def test_the_defaults_add_up(self):
        assert round(0.07 + 3.2 * 0.7 * 0.7 * 0.26375, 2) == ETF["yearlyFee"]   # the fund's fee and the tax on the Vorabpauschale
        assert round(4.5 + 19.4, 1) == REGULAR["earlyFee"] and REGULAR["fee"] == 4.5   # 4.5 % and the A+V while they last
        assert round(14.6 / 2 + 2.9 / 2 + 3.6, 2) == SHARED["health"]    # the split the text gives
        assert round(14.6 / 2 + 2.9 / 2, 2) == round(SUBSIDY * 100, 2)
        # A rate typed in starts at the instrument's own: the ETF's flat tax on its gain share, the Nürnbergers' 40 %.
        assert round(100 * gain_share(SHARED)["share"] * (1 - EXEMPT) * GAIN_RATE, 1) == ETF["tax"]

    def test_the_gain_share_is_worked_out_in_five_parts(self, page):
        # Pavel, 07.12.2026: «Вообще не понятно откуда это берется … Либо надо разжевать сильнее, либо дать ссылку на
        # объяснение». Both: five parts on one unit bought for 1 €, and a link to them from «Как считаем».
        assert round(1.07 ** 47, 2) == 24.05 and round(100 * (1 - 1 / 1.07 ** 47), 2) == 95.84
        assert math.isclose(0.0224 / 0.07, 0.32) and round(100 * 0.68 * (1 - 1.07 ** -37), 1) == 62.4
        assert round(68 * 0.9584, 2) == 65.17
        numbers = {
            "ru": ["<i>T</i> = 37 + 10 = 47 лет", "<i>r</i> = 5 % + 2 % = 7 %", "1,07<sup>47</sup> = 24,05 €", "1 − 1 ÷ 24,05 = 95,84 %",
                   "<i>v</i> = 70 % × 3,2 % = 2,24 %", "2,24 % ÷ 7 % = 32 %", "1 − 32 % = 68 %", "68 % × 95,84 % = <b>65,17 %</b>",
                   "62,4 %", "не выведено, а подобрано", "не больше чем на 2,5 пункта"],
            "en": ["<i>T</i> = 37 + 10 = 47 years", "<i>r</i> = 5% + 2% = 7%", "1.07<sup>47</sup> = €24.05", "1 − 1 ÷ 24.05 = 95.84%",
                   "<i>v</i> = 70% × 3.2% = 2.24%", "2.24% ÷ 7% = 32%", "1 − 32% = 68%", "68% × 95.84% = <b>65.17%</b>",
                   "62.4%", "not derived but fitted", "never more than 2.5 percentage points off"],
            "de": ["<i>T</i> = 37 + 10 = 47 Jahre", "<i>r</i> = 5 % + 2 % = 7 %", "1,07<sup>47</sup> = 24,05 €", "1 − 1 ÷ 24,05 = 95,84 %",
                   "<i>v</i> = 70 % × 3,2 % = 2,24 %", "2,24 % ÷ 7 % = 32 %", "1 − 32 % = 68 %", "68 % × 95,84 % = <b>65,17 %</b>",
                   "62,4 %", "nicht hergeleitet, sondern an eine genaue Rechnung angepasst", "höchstens 2,5 Prozentpunkte"],
        }
        titles = {"ru": ["Какие паи продаются.", "Сколько в цене пая — рост.", "Часть роста уже обложена.", "Вместе.", "Почему +10."],
                  "en": ["Which units are sold.", "How much of a unit’s price is growth.", "Part of the growth has already been taxed.",
                         "Together.", "Why +10."],
                  "de": ["Welche Fondsanteile verkauft werden.", "Wie viel vom Preis Wachstum ist.",
                         "Ein Teil des Wachstums ist schon versteuert.", "Zusammen.", "Warum +10."]}
        for code in LANGS:
            how = page[code]["rendered"][0]["insts"][0]["how"]          # the defaults' ETF
            part = how.split('<h3 class="sh">')[1].split("<h3>")[0].replace("\u00a0", " ")
            step = re.search(r"<p><b>(\d+)\.</b> ", part).group(1)
            items = re.findall(r"<li>(.*?)</li>", part.split('<ol class="steps">')[1].split("</ol>")[0], re.S)
            assert [re.match(r"<b>(\d+\.\d)\.</b> <b>(.*?)</b>", x).groups() for x in items] == \
                   [(f"{step}.{n}", title) for n, title in enumerate(titles[code], 1)], code
            assert ["<math" in x for x in items] == [False, False, False, True, False], code   # the formula comes in part 4
            for x in numbers[code]:
                assert x in part, (code, x)
        # What 3.3 said and was not so: all units cost the same at a sale, and the queue reaches far past the first years.
        for gone in ["выросли сильнее всех", "стоят дороже всех", "have grown the most", "worth the most", "am stärksten gewachsen",
                     "am meisten wert", "подробно — в «Как посчитано» у ETF", "the details are in the ETF’s", "im Rechenweg des ETF"]:
            assert gone not in HTML, gone

    def test_how_we_calculate_links_to_the_parts(self, page):
        links = {"ru": "Откуда эта формула — по шагам", "en": "Where this formula comes from, step by step",
                 "de": "Woher die Formel kommt, Schritt für Schritt"}
        brackets = {"ru": "Вторая скобка — какая часть цены пая приходится на рост, первая — какая часть роста ещё не обложена авансом.",
                    "en": "The second bracket is the part of a unit’s price that is growth, the first the part of the growth not yet taxed in advance.",
                    "de": "Die zweite Klammer ist der Teil des Preises, der Wachstum ist, die erste der Teil des Wachstums, der noch nicht vorab versteuert ist."}
        for code in LANGS:
            method = page[code]["strings"]["method"]
            assert method.count("data-share") == 2 and brackets[code] in method, code
            assert f'<span data-share-ref> <button type="button" class="lnk" data-share>{links[code]}</button>.</span>' in method, code
        assert '<ol id="ml" data-t="method"></ol>' in HTML
        ui = script("ui")
        assert "$('#ml').addEventListener('click', e => {" in ui
        assert "const it = S.list.find(x => x.v.taxMode === 'gain'), art = it && listEl.querySelector(`.inst[data-id=\"${it.id}\"]`);" in ui
        assert "if (art) reveal(art, art.querySelector('.hw .sh'));" in ui and "if (art) reveal(art);" in ui
        assert "if (at) { at.tabIndex = -1; at.focus({preventScroll: true}); }" in ui     # the keyboard follows the view
        # With no fund taxed on its gain there is nothing to open, so the link goes.
        assert "for (const el of document.querySelectorAll('[data-share-ref]')) el.hidden = !gain;" in ui

    def test_the_nuernberger_payout_is_its_history(self, page):
        # The dynamic form starts with the base pension at today's rates less 5 % (0.95 × 24.256667 € a month on
        # 10,000 €) and rises each year by the declared rate less 0.25 %. Declared for pensions in payment 2015–2026,
        # and the insurer's Nettoverzinsung 2015–2025, from its yearly reports (gathered in data/ruerp, which git ignores).
        start = 0.95 * 24.256667 * 12 / 10_000
        declared = [3.6, 3.1, 2.85, 2.6, 2.6, 2.35, 2.35, 2.35, 2.35, 3.0, 3.2, 3.2]
        earned = [4.2, 3.2, 3.7, 3.5, 3.4, 3.2, 3.3, 1.9, 2.2, 2.1, 2.2]
        assert round(start * 100, 2) == 2.77
        assert round(sum(declared) / len(declared), 1) == 2.8 and round(sum(earned) / len(earned), 1) == 3.0
        assert round(2.8 - 0.25, 2) == 2.55 and round(2.55 - 2, 2) == 0.55   # above prices, as the page reckons
        # Halfway through some 21 years from 67, in today's money, at the declared average and at what was earned.
        assert round(2.77 * 1.0055 ** 10, 2) == 2.93 and round(2.77 * 1.0075 ** 10, 2) == 2.98
        assert round(2.77 * 1.0055 ** 10) == round(2.77 * 1.0075 ** 10) == NUERNBERGER["withdrawal"]
        for code, words in {"ru": ["2,77&nbsp;%", "в среднем 2,8&nbsp;%", "2015 — 3,6&nbsp;%", "2025–2026 — 3,2&nbsp;%",
                                   "в среднем 3&nbsp;% в год (Nettoverzinsung)", "1,0055<sup>10</sup> ≈ 2,93&nbsp;%",
                                   "1,0075<sup>10</sup> ≈ 2,98&nbsp;%", "Округляем до 3&nbsp;%"],
                            "en": ["2.77%", "2.8% on average", "3.6% in 2015", "3.2% in 2025–2026", "(Nettoverzinsung)",
                                   "1.0055<sup>10</sup> ≈ 2.93%", "1.0075<sup>10</sup> ≈ 2.98%", "Rounded, that is 3%"],
                            "de": ["2,77&nbsp;%", "im Durchschnitt 2,8&nbsp;%", "2015 3,6&nbsp;%", "2025–2026 3,2&nbsp;%",
                                   "(Nettoverzinsung)", "1,0055<sup>10</sup> ≈ 2,93&nbsp;%", "1,0075<sup>10</sup> ≈ 2,98&nbsp;%",
                                   "Gerundet: 3&nbsp;%"]}.items():
            text = page[code]["strings"]["defaults"]
            for want in words:
                assert want in text, (code, want)
        assert "2,94" not in HTML and "2.94%" not in HTML and "49,5" not in HTML and "49.5%" not in HTML

    def test_the_private_defaults_are_the_2026_premiums_in_retirement(self, page):
        # The insurer's statement to the tax office for 2026 (also in test_real_payslips.py): 638 € health, 349 € of it
        # basic, 57 € care. Sick pay and the 10 % surcharge were 15.7 % of the health premium in the 2024 tariffs
        # (the offer of 21.08.2024 in the documents repository); the basic part carries the surcharge in full.
        # These are the full premiums: the 182.95 € a month of Pauschalerstattung, taken as a Beitragsstundung while no
        # outpatient or dental bills are claimed (debit 512.05 €), is left out, since claims are likely in retirement.
        premium, basis, care, gone = 638, 349, 57, 15.7
        assert round(premium * (100 - gone) / 100) == SHARED["premium"]
        assert round(basis / 1.1) == SHARED["basis"] and care == SHARED["care"]
        assert premium + care == 695 and round(695 - 182.95, 2) == 512.05
        assert "Возврат за год без счетов (Pauschalerstattung) не вычитайте" in page["ru"]["strings"]["pkvHint"]
        for code in LANGS:
            hint = page[code]["strings"]["pkvHint"]
            for word in ["Krankentagegeld", "Pauschalerstattung", "Basisabsicherung", pct(code, 10)]:
                assert word in hint, (code, word)

    def test_other_income_is_written_out(self, page):
        # 800 € of rent at the defaults (3.6): its line in the shared arithmetic, its tax as the difference it makes,
        # its row in a tariff's table, and its band named in the chart's legend, words and pointer. At 0, none of it.
        def plain(x: str) -> str:
            return re.sub(r"<[^>]+>", "", x).replace("\u00a0", " ")
        want = {
            "ru": {"result": ["из них 259 € приходится на другой доход"],
                   "how": ["Другой доход: 800,00 € в месяц, 9 600,00 € в год.", "39 288,48 + 9 600,00 − 1 900,00 − 102 − 36 = 46 850,48 €",
                           "Без другого дохода было бы 6 352,00 €, так что на другой доход приходится 9 459,00 − 6 352,00 = "
                           "3 107,00 € в год: 3 107,00 ÷ 9 600,00 = 32,4 % от него."],
                   "tax": ["Налог: по шкале вместе с гос. пенсией и другим доходом", "Без этой пенсии"],
                   "chart": ["налог с другого дохода: 3 107 €", "другой доход — от 37 250 € до 46 850 €", "здесь — другой доход"]},
            "en": {"result": ["€259 of it on the other income"],
                   "how": ["Other income: €800.00 a month, €9,600.00 a year.", "39,288.48 + 9,600.00 − 1,900.00 − 102 − 36 = €46,850.48",
                           "Without the other income it would be €6,352.00, so 9,459.00 − 6,352.00 = €3,107.00 a year falls on "
                           "the other income: 3,107.00 ÷ 9,600.00 = 32.4% of it."],
                   "tax": ["Tax: at income tax rates, with the state pension and the other income", "Without this pension"],
                   "chart": ["tax on the other income: €3,107", "the other income takes it from €37,250 to €46,850",
                             "(from the other income)"]},
            "de": {"result": ["davon 259 € auf die weiteren Einkünfte"],
                   "how": ["Weitere Einkünfte: 800,00 € im Monat, 9.600,00 € im Jahr.", "39.288,48 + 9.600,00 − 1.900,00 − 102 − 36 = 46.850,48 €",
                           "Ohne die weiteren Einkünfte wären es 6.352,00 €; auf sie entfallen also 9.459,00 − 6.352,00 = "
                           "3.107,00 € im Jahr, 3.107,00 ÷ 9.600,00 = 32,4 % davon."],
                   "tax": ["Steuer: nach Tarif zusammen mit der gesetzlichen Rente und den weiteren Einkünften", "Ohne diese Rente"],
                   "chart": ["Steuer auf die weiteren Einkünfte: 3.107 €", "die weiteren Einkünfte reichen von 37.250 € bis 46.850 €",
                             "hier: weitere Einkünfte"]},
        }
        named = {"ru": r"друг\w+ доход", "en": r"other income", "de": r"weiter\w* Einkünft"}
        rent = next(k for k, sc in enumerate(SCENARIOS) if sc["name"] == "other income")
        for code in LANGS:
            one, now = page[code]["rendered"][rent], page[code]["rendered"][0]
            got = {"result": plain(one["result"]), "how": plain(one["how"]), "tax": plain(one["insts"][1]["how"]),
                   "chart": plain(one["insts"][1]["chart"])}
            for part, words in want[code].items():
                for w in words:
                    assert w in got[part], (code, part, w)
            for text in [now["result"], now["how"], *(x[k] for x in now["insts"] for k in ("sum", "how"))]:
                assert not re.search(named[code], plain(text)), (code, plain(text)[:200])
            assert want[code]["chart"][0] not in plain(now["insts"][1]["chart"]), code     # no amber in the legend at 0

    def test_the_page_stands_alone(self):
        assert "<script src" not in HTML and "<link" not in HTML and "http" not in HTML
        for version in ["Версия 3.6 от 09.12.2026", "Version 3.6, 9 December 2026", "Version 3.6 vom 09.12.2026"]:
            assert version in HTML, version
        assert "Налог в год" not in HTML                        # one yearly field since version 1.1

    def test_the_page_mentions_no_other_page(self):
        assert not re.search(r"больш\w* страниц|странице сравнения|big (page|comparison)|other page|andere\w* Seite|Vergleichsseite", HTML)
        assert "Что упрощено" not in HTML and 'id="hs"' not in HTML   # dropped in version 1.3

    def test_numbers_and_units_stay_together(self, any_page):
        for name in ("text", "explain"):
            assert "NB = '\\u00a0'" in script(name), name     # a no-break space before € and % in Russian and German
        assert not re.search(r"\d [%€]", script("text") + script("explain"))   # the page's words are all in these two
        words = {code: re.sub(r"<[^>]+>", " ", " ".join(texts(any_page[code]))) for code in LANGS}   # not the bars' widths
        for code in ("ru", "de"):
            assert not re.search(r"\d[%€]", words[code]), code
        assert not re.search(r"\d(&nbsp;|\u00a0)[%€]", words["en"])   # English: 12.5%, €1,000


@needs_node
class TestTheLanguages:
    def test_every_language_has_every_text(self, any_page, page):
        assert list(any_page) == LANGS
        for code in LANGS:
            assert json.dumps(any_page[code]["shape"]) == json.dumps(page["ru"]["shape"]), code   # the same keys, in order

    def test_the_page_asks_only_for_words_every_language_has(self, page):
        keys = re.findall(r'data-t="(\w+)"', HTML)
        assert len(keys) == len(set(keys))                    # every text is asked for once, the one reset button's too
        for code in LANGS:
            for k in keys:
                assert isinstance(page[code]["strings"][k], str) and page[code]["strings"][k], (code, k)
        body = HTML.split("<body>")[1].split("<script")[0]
        assert not re.search(r"[А-Яа-яЁё]", body.replace(">Русский<", "><"))   # every word comes from the language's texts

    def test_the_switch(self):
        assert re.findall(r'<button type="button" data-lang="(\w+)" lang="\1">', HTML) == LANGS
        code = script("ui")
        assert "$('.langs').addEventListener('click'" in code
        assert "btn.setAttribute('aria-pressed', String(btn.dataset.lang === lang))" in code
        assert "document.documentElement.lang = lang;" in code and "document.title = t.title;" in code

    def test_the_page_opens_in_english_unless_a_language_was_picked(self):
        code = script("ui")
        assert "const DEFAULT_LANG = 'en';" in code and "navigator" not in code   # the browser's language picks nothing
        assert '<html lang="en">' in HTML and "<title>Pension: a simple comparison</title>" in HTML
        # A save keeps the language its numbers were typed in (one without a language is the Russian-only page's, and
        # so is the v2 save) and whether that language was picked with the switch.
        assert ("setLang(valid(saved) ? (LANGS.includes(saved.lang) ? saved.lang : 'ru') : read(OLD_STORE) ? 'ru' : DEFAULT_LANG);"
                in code)
        assert "let picked = Boolean(valid(saved) && saved.picked === true && LANGS.includes(saved.lang));" in code
        assert "JSON.stringify({lang, picked, rev: DEFAULTS_REV, shared: S.shared," in code
        # A save with no language picked is read the way it was typed, then rewritten in English before anything is drawn.
        start = code.index("if (!picked && lang !== DEFAULT_LANG) toLang(DEFAULT_LANG);")
        assert code.index("let S = load() || defaults();") < start < code.index("applyStatic();\nrenderShared();\nrenderList();\n}")
        # Only the switch picks a language, the one already shown included.
        switch = code.split("const switchLang = code => {")[1].split("\n};")[0]
        assert "picked = true;" in switch and "if (code === lang) { save(); return; }" in switch and "toLang(code);" in switch

    def test_the_presets_are_named_in_every_language(self, page):
        # The Russian names are those saved before 3.0, so an old list switches language with the rest.
        assert page["ru"]["strings"]["presets"] == {"etf": "ETF", "regular": "Нюрнбергер, регулярный",
                                                    "zuzahlung": "Нюрнбергер, Zuzahlung"}
        # The two cards 3.4 had keep their names, for a save that still holds them.
        assert page["ru"]["strings"]["was"] == {"regularNow": "Нюрнбергер, регулярный сейчас",
                                                "regular2031": "Нюрнбергер, регулярный с 2031"}
        for code in LANGS:
            names = page[code]["strings"]["presets"]
            assert list(names) == [p["key"] for p in PRESETS] and len(set(names.values())) == len(PRESETS), code
            was = page[code]["strings"]["was"]
            assert list(was) == ["regularNow", "regular2031"] and not set(was.values()) & set(names.values()), code
        assert [page[c]["words"]["newName"] for c in LANGS] == ["Инструмент 3", "Investment 3", "Produkt 3"]

    def test_numbers_are_written_each_languages_way(self, page):
        nb = "\u00a0"
        assert page["ru"]["money"][1] == [f"1{nb}235{nb}€", f"1{nb}234,50{nb}€", f"1{nb}234,5{nb}%", f"12,3{nb}%", f"1{nb}234,50", f"1{nb}235"]
        assert page["en"]["money"][1] == ["€1,235", "€1,234.50", "1,234.5%", "12.3%", "1,234.50", "1,235"]
        assert page["de"]["money"][1] == [f"1.235{nb}€", f"1.234,50{nb}€", f"1.234,5{nb}%", f"12,3{nb}%", "1.234,50", "1.235"]
        assert page["en"]["money"][2][:3] == ["−€5", "−€5.00", "−5%"] and page["de"]["money"][2][0] == f"−5{nb}€"
        for code in LANGS:
            assert page[code]["money"][4][0] in (f"0{nb}€", "€0"), code         # no minus on what rounds to nothing
            assert page[code]["money"][3][1] in (f"0,00{nb}€", "€0.00"), code
        assert [page[c]["words"]["ticks"] for c in LANGS] == [[f"10{nb}%", f"25{nb}000"], ["10%", "25,000"], [f"10{nb}%", "25.000"]]

    def test_what_is_typed_reads_each_languages_way(self, page):
        for code in LANGS:
            assert page[code]["typed"] == READ[code], code
            assert page[code]["back"] == NUMBERS, code        # what a field shows reads back as the same number
            assert all(not re.search(r"\d[ ,.]\d{3}[ ,.]", f) for f in page[code]["fields"])   # no grouping in a field
        assert page["en"]["fields"][7] == "42.52" and page["ru"]["fields"][7] == page["de"]["fields"][7] == "42,52"
        code = script("ui")
        assert "const num = x => { const v = fromK.parse(x); return Number.isFinite(v) ? K.inStr(v) : x; };" in code

    def test_the_scenarios_cover_every_branch(self):
        results = [(sc, base(sc["s"]), [compute(sc["s"], i) for i in sc["insts"]]) for sc in SCENARIOS]
        fits = {("over" if b["basicYear"] >= b["cap"] else "fills" if b["basicYear"] + b["restYear"] > b["cap"] else "all")
                for sc, b, _ in results if sc["s"]["mode"] == "pkv"}
        assert fits == {"over", "fills", "all"}
        assert any(b["leftover"] > 0 for _, b, _ in results) and any(b["subsidy"] == 0 for _, b, _ in results)
        assert any(b["healthBase"] < b["state"] for _, b, _ in results)                        # the contributions' cap
        assert any(b["aloneIncome"] < 0 for _, b, _ in results)
        zones = {b["alone"]["zone"] for _, b, _ in results} | {r["both"]["zone"] for *_, rs in results for r in rs if "both" in r}
        assert zones == {0, 1, 2, 3, 4}
        assert any(r.get("both", {}).get("soli", 0) > 0 for *_, rs in results for r in rs)
        rs = [r for *_, x in results for r in x]
        assert {r["growth"] > 0 for r in rs} == {True, False} and any(r["growth"] == 0 for r in rs)
        assert any(r["payYears"] == 0 for r in rs) and any(r["wait"] > 0 for r in rs)
        # The fee on contributions: one, two in a row (with growth, without, at a loss, with years of waiting), early
        # years that cover every contribution, the same fee twice, nothing taken at first or after.
        fees = [(i, r, 0 < r["earlyYears"] < r["payYears"] and i["earlyFee"] != i["fee"])
                for sc, _, x in results for i, r in zip(sc["insts"], x)]
        two = [(i, r) for i, r, both in fees if both]
        assert {(r["monthly"] > 0) - (r["monthly"] < 0) for _, r in two} == {1, 0, -1} and any(r["wait"] > 0 for _, r in two)
        assert any(i["earlyFee"] == 0 for i, _ in two) and any(i["fee"] == 0 for i, _ in two)
        assert any(i["refund"] == 0 for i, _ in two) and any(i["refund"] > 0 for i, _ in two)
        assert any(0 < r["earlyYears"] == r["payYears"] and i["earlyFee"] != i["fee"] for i, r, _ in fees)
        assert any(0 < r["earlyYears"] == r["payYears"] and i["earlyFee"] == 0 for i, r, _ in fees)
        assert any(0 < r["earlyYears"] < r["payYears"] and i["earlyFee"] == i["fee"] for i, r, _ in fees)
        assert any(r["earlyYears"] == 0 and i["fee"] > 0 for i, r, _ in fees)
        assert any(sc["s"]["start"] < sc["s"]["years"] for sc, *_ in results)
        assert {(i["taxMode"], r["yearly"] > 0) for sc, _, x in results for i, r in zip(sc["insts"], x)} == \
               {(m, y) for m in USES for y in (True, False)}
        assert any(r.get("byTariff") for r in rs) and any(r.get("byTariff") is False for r in rs)
        assert any(r["yearly"] > 0 and r.get("taxable") == 0 for r in rs)
        shares = {"loss" if g["r"] <= 0 else "none" if g["limit"] == 0 else "share"
                  for sc, _, x in results for i, r in zip(sc["insts"], x) if i["taxMode"] == "gain" and r["yearly"] > 0
                  for g in [gain_share(sc["s"])]}
        assert shares == {"loss", "none", "share"}
        # Other income (3.6): taxed on top of a taxed state pension, untaxed under the basic allowance, with no state
        # pension, under the deductions, with either insurance, and where the tariff still wins for a fund.
        rent = [(sc, b, x) for sc, b, x in results if b["extraYear"] > 0]
        assert any(b["stateAlone"]["zve"] > 0 and b["extraTax"] > 0 for _, b, _ in rent)
        assert any(b["stateAlone"]["zve"] > 0 and b["extraTax"] == 0 for _, b, _ in rent)
        assert any(b["stateYear"] == 0 for _, b, _ in rent) and any(b["aloneIncome"] < 0 for _, b, _ in rent)
        assert {sc["s"]["mode"] for sc, *_ in rent} == set(SHARED_USES)
        assert any(r.get("byTariff") for *_, x in rent for r in x) and any(r.get("byTariff") is False for *_, x in rent for r in x)

    def test_every_branch_reads_in_every_language(self, any_page):
        for code in LANGS:
            for text in texts(any_page[code]):
                plain = re.sub(r"(weniger als|unter|ist|als) null", "", text) if code == "de" else text   # German null is zero
                assert not BAD.search(plain), (code, text[:200])
                if code != "ru":
                    assert not re.search(r"[А-Яа-яЁё]", text), (code, text[:200])
            for one in any_page[code]["rendered"]:
                for inst in one["insts"]:                   # the steps are numbered 1, 2, 3… with none skipped
                    steps = [int(n) for n in re.findall(r"<b>(\d+)\.</b>", inst["how"])]
                    assert steps == list(range(1, len(steps) + 1)), (code, one["name"])

    def test_each_language_has_its_quotes(self, any_page):
        joined = {code: " ".join(texts(any_page[code])) for code in LANGS}
        assert "“" not in joined["ru"] and "„" not in joined["ru"]
        assert "«" not in joined["en"] and "„" not in joined["en"] and "'" not in joined["en"].replace("&#39;", "")
        assert "«" not in joined["de"] and joined["de"].count("„") == joined["de"].count("“")


class TestTheLayout:
    def test_shared_numbers_then_the_bars_then_the_instruments(self):
        order = [HTML.index(f'<h2 id="{h}"') for h in ("hc", "hr", "hi", "hm", "hd")]
        assert order == sorted(order)
        assert 'id="ht"' not in HTML and "Вставить в калькулятор" not in HTML   # the tax calculator of 1.2–1.6 is gone
        assert '<div class="list" id="list"></div>' in HTML and 'class="cards"' not in HTML

    def test_the_shared_fields(self):
        shared = re.search(r'<h2 id="hc".*?</section>', HTML, re.S).group(0)
        for k in SHARED_KEYS:
            assert re.search(rf'<input id="s-{k}" class="num" data-s="{k}"', shared), k
        assert re.findall(r'name="s-mode" value="(\w+)"', shared) == list(SHARED_USES)
        gkv = re.search(r'<div id="s-gkv" hidden>(.*?)</div></div>', shared, re.S).group(1)   # private insurance shows first
        pkv = re.search(r'<div id="s-pkv">(.*?)\n        </div>', shared, re.S).group(1)
        assert re.findall(r'id="s-(\w+)"', gkv) == ["health"]
        assert re.findall(r'id="s-(\w+)"', pkv) == ["premium", "basis", "care"]
        assert '<details><summary data-t="howCalc"></summary><div class="hw" id="shw"></div></details>' in shared
        # Other income has a box of its own after health insurance, whichever insurance is picked (3.6).
        box = re.search(r'<div class="box">\s*<h3 data-t="hExtra"></h3>(.*?)</div>\s*</div>', shared, re.S).group(1)
        assert re.findall(r'id="s-(\w+)"', box) == ["extra"] and '<p class="hint" data-t="extraHint"></p>' in box
        assert shared.index('data-t="hHealth"') < shared.index('data-t="hExtra"')
        # The state pension and health insurance take two rows of the grid, so on a wide screen the box sits under the
        # plan rather than alone on a row of its own.
        assert len(re.findall(r'<div class="box two"( role="radiogroup" aria-labelledby="hmed")?>', shared)) == 2
        assert ".shared .two{grid-row:span 2}" in HTML

    def test_each_instrument_has_its_tax_and_its_explanation(self):
        code = script("explain")
        assert "<details class=\"calc\"${open ? ' open' : ''}><summary>${t.howCalc}</summary>" in code
        assert "MODE_FIELDS = [['manual', 'tax']];" in code     # a fund's gain share is worked out, not typed (3.3)
        for heading in ["hGain", "hManual", "hCapital", "hGross", "hNet"]:
            assert f"<h3>${{t.{heading}}}</h3>" in code, heading
        assert "title = `<h3>${extra ? t.hIncomeExtra : t.hIncome}</h3>`" in code   # with other income it names it (3.6)
        assert 'head = `<h3 class="sh">${t.hShare}</h3>`' in code     # the method's link scrolls to it (3.4)
        assert "${INCOME_FIG(extra)}" in code and "GAIN_FIG" in code.split("const gainHow")[1].split("const manualHow")[0]

    def test_a_fund_shows_the_tariff_only_where_it_applies(self, page=None):
        # Pavel, 07.12.2026: where the tariff does not apply (the ETF), no chart, only the arithmetic of the flat rate.
        gain = script("explain").split("const gainHow")[1].split("const manualHow")[0]
        assert "${r.byTariff ? GAIN_FIG(extra) : ''}" in gain
        assert "inst.taxMode === 'gain' && r.byTariff));" in script("ui")   # no chart data, and no say in the common scale
        assert "Если по шкале вместе с гос. пенсией налог меньше" not in HTML and "больше, поэтому остаётся" not in HTML
        assert "вся площадь под линией" not in HTML and ".tsvg .bx" not in HTML and ".sw.x" not in HTML
        # At the defaults the flat rate applies to the ETF; five years of work make the tariff lower, and the chart shows.
        assert not compute(SHARED, ETF)["byTariff"] and compute({**SHARED, "work": 5}, ETF)["byTariff"]

    @needs_node
    def test_the_capital_is_explained_step_by_step(self, page):
        code = script("explain")
        growth = code.split("const growthHow")[1].split("// ---- One instrument: the tax")[0]
        assert "CAPITAL_FM);" in growth and "p.push(SERIES_FM);" in growth
        etf, now = (page["ru"]["rendered"][0]["insts"][i]["how"] for i in (0, 1))
        for want in ["Капитал к концу взносов — это все взносы вместе с ростом",
                     "— сколько месяцев взнос пролежал в капитале: последний — 0, первый — 443",
                     "<sup><i>k</i></sup> — во что за <i>k</i> месяцев превращается 1\u00a0€",
                     "Слагаемые образуют геометрическую прогрессию, а для её суммы есть готовая формула:", "<sup><i>N</i></sup> — рост за 444\u00a0месяца",
                     "самих взносов и ", "Откуда капитал: своих денег"]:
            assert want in etf, want
        for want in ["и возврат налога", "Комиссия со взноса забрала", "капитала — рост."]:
            assert want in now, want
        # The regular Nürnberger pays two fees in a row (3.5): two amounts, two sums, and the one fee that weighs the same.
        nb = "\u00a0"
        for want in [f"Комиссия со взноса меняется. С первых 36 взносов, за 3{nb}года, берут 23,9{nb}%: в капитал идёт "
                     f"1{nb}886,79 × (1 − 23,9{nb}%) = 1{nb}435,85{nb}€ в месяц. С остальных 408 — 4,5{nb}%: "
                     f"1{nb}886,79 × (1 − 4,5{nb}%) = 1{nb}801,89{nb}€ в месяц.",
                     "взнос<sub>1</sub> — сколько в месяц попадает в капитал из первых взносов",
                     f"<i>M</i>{nb}={nb}36 — сколько из них первых, с другой комиссией",
                     f"Так же считается сумма для остальных 408 взносов, которые лежат от 0 до 407{nb}месяцев",
                     f"сумма — (4,0903 − 1) ÷ 0,3458{nb}% = 893,54{nb}€",
                     f"На первые 36{nb}взносов приходится остальное: 1{nb}050,07 − 893,54 = 156,52{nb}€.",
                     f"Капитал: 1{nb}435,85 × 156,52 + 1{nb}801,89 × 893,54 = 1{nb}834{nb}808{nb}€.",
                     f"Одна комиссия вместо двух. Первые 36{nb}взносов дают 156,52 ÷ 1{nb}050,07 = 14,9{nb}% суммы; "
                     f"по числу их 36 из 444, то есть 8,1{nb}%, но лежат они дольше остальных.",
                     f"одна комиссия со всех взносов: 23,9{nb}% × 14,9{nb}% + 4,5{nb}% × 85,1{nb}% = <b>7,39{nb}%</b>.",
                     f"Комиссия со взноса забрала 50{nb}875{nb}€, в капитал попало 786{nb}860{nb}€. Остальные 1{nb}047{nb}947{nb}€ капитала — рост."]:
            assert want in now, want
        assert "<msub><mtext>взнос</mtext><mn>1</mn></msub>" in now and "<msub>" not in etf.split("<h3>")[1]   # two sums only there
        assert f"это как одна комиссия 7,39{nb}% со всех взносов" in page["ru"]["rendered"][0]["insts"][1]["sum"]
        for code_, word in zip(LANGS, ["Одна комиссия вместо двух.", "One fee instead of two.", "Ein Kostensatz statt zwei."]):
            assert word in page[code_]["rendered"][0]["insts"][1]["how"], code_
        # A card asks for the early fee only where there are years for it to apply to.
        cards = [page["ru"]["rendered"][0]["insts"][i]["card"] for i in (0, 1)]
        assert ' data-early hidden><label for="f1-earlyFee">' in cards[0] and ' data-early><label for="f2-earlyFee">' in cards[1]
        ui = script("ui")
        assert "const need = M.USES[it.v.taxMode].filter(k => k !== 'earlyFee' || early), inst = {taxMode: it.v.taxMode};" in ui
        assert "if (el.dataset.k === 'earlyYears') for (const f of art.querySelectorAll('[data-early]')) f.hidden = !E.hasEarly(el.value);" in ui
        # 2.0–2.1 packed it into one line, 2.2 wrote out the algebra (times 1 + i, minus itself): both hid what is summed.
        for gone in ["Каждый евро в месяц", "крайние члены", "вычесть её саму", "Евро, вложенный на"]:
            assert gone not in HTML, gone
        assert "^" not in growth
        # The formulas are MathML: the Σ from k = 0 to N − 1 of (1 + i)^k, and the series' formula as a fraction.
        assert ("const SUM = `<munderover>${mo('∑')}${mrow(mi('k'), mo('='), mn(0))}${mrow(mi('N'), mo('−'), mn(1))}</munderover>"
                "${mpow(ONE_I, mi('k'))}`;") in code
        assert ("const CAPITAL_FM = formula(`<mtext>${t.capitalWord}</mtext>`, mo('='), `<mtext>${t.contributionWord}</mtext>`,"
                in code)
        assert "p.push(two ? CAPITAL_FM2 : CAPITAL_FM);" in growth
        assert [(page[c]["strings"]["capitalWord"], page[c]["strings"]["contributionWord"]) for c in LANGS] == \
               [("капитал", "взнос"), ("capital", "contribution"), ("Kapital", "Beitrag")]
        assert ("const SERIES_FM = formula(SUM, mo('='), `<mfrac>${mrow(mpow(ONE_I, mi('N')), mo('−'), mn(1))}${mi('i')}</mfrac>`);"
                in code)
        assert "<math" in etf and "xmlns" not in HTML
        # Every step of an instrument's explanation takes its number from one counter, so none is skipped or repeated.
        steps = code.split("const growthHow")[1].split("// ---- One instrument: its card")[0]
        assert "const st = () => `<b>${++k}.</b>`;" in steps and not re.search(r"<b>\d+\.</b>", steps)

    def test_other_income_has_its_own_band(self):
        # Pavel, 09.12.2026: «Подсвети его отдельно в графике в рассчете». Each chart of the tariff shows the state
        # pension's band, then the other income's in amber, then the instrument's; the legend and the pointer name it.
        ui, explain = script("ui"), script("explain")
        for line in ["const sa = d.s, extra = a > sa;", 'if (sa > 0) s += `<path class="ba" d="${area(0, sa)}"/>`;',
                     'if (extra) s += `<path class="be" d="${area(sa, a)}"/>`;', "if (extra && sa > 0) s += gap(sa);",
                     "if (sa > 0) band(0, sa, C.bands.state);", "if (extra) band(sa, a, C.bands.extra);",
                     "E.chart.tip(v, v < g.s ? 'state' : v < g.a ? 'extra' : v < g.b ? (g.gain ? 'gain' : 'pension') : '')",
                     "const parts = b ? {s: b.stateAlone.zve, a: b.alone.zve, stateTotal: b.stateAlone.total, extraTax: b.extraTax} : {};",
                     "E.sumHtml(inst, r, b)"]:
            assert line in ui, line
        assert "if (d.a > d.s) leg.push(`<li><span class=\"sw e\"></span>${L.extra(eur0(d.extraTax))}</li>`);" in explain
        # Amber against the state pension's teal: 14 apart in colour-blind vision, 16 in full colour (dark 15 and 21).
        assert "--ex:light-dark(#a85d08,#e39a3b)" in HTML and ".tsvg .be{fill:var(--ex);fill-opacity:.7}" in HTML
        assert ".sw.e{background:color-mix(in srgb,var(--ex) 70%,var(--bg))}" in HTML

    def test_every_chart_shares_one_scale(self):
        code = script("ui")
        assert "const x1 = niceCeil(Math.max(80000, ...drawn.map(x => 1.12 * x.r.both.zve)));" in code
        assert code.count(", x1}") == 2                        # the tariff's charts and the funds' alike

    def test_saved_states_carry_over(self):
        code = script("ui")
        assert ("const STORE = M.NOMINAL ? 'pension-simple-nominal-v1' : 'pension-simple-v3', "
                "OLD_STORE = M.NOMINAL ? '' : 'pension-simple-v2';") in code
        assert "return key ? JSON.parse(localStorage.getItem(key)) : null;" in code   # no older save to read there
        assert "const old = now ? {} : {premium: '600', basis: '450', care: '60'};" in code
        assert {k: str(PKV_EXAMPLE[k]) for k in ("premium", "basis", "care")} == {"premium": "600", "basis": "450", "care": "60"}
        # A card's rate from version 1: the ETF's default then, 9.1 %, becomes the tax on gains, the Nürnbergers' the
        # tariff. The v2 page wrote numbers the Russian way.
        assert (f"rate === ru.inStr(9.1) ? 'gain' : rate === ru.inStr({NUERNBERGER['tax']:g}) ? 'income' : 'manual'"
                in code)
        # Saved before 3.3: a card still at the old defaults (a payout of 2.94 %, the ETF's unused own rate 9.1 %) takes
        # the new ones; a save made since says so and keeps what it holds.
        assert "const DEFAULTS_REV = 3;" in code
        assert f"if (v.withdrawal === K.inStr(2.94)) v.withdrawal = K.inStr({NUERNBERGER['withdrawal']:g});" in code
        assert f"if (v.taxMode === 'gain' && v.tax === K.inStr(9.1)) v.tax = K.inStr({ETF['tax']:g});" in code
        # Saved before 3.5 (no revision, or 2): no card has an early fee, and the regular Nürnberger was two cards. The
        # one at 23.9 % takes the fee in two steps and the new name, the one at 4.5 % goes if nothing on it was touched.
        assert "list: saved.rev === DEFAULTS_REV ? list : twoFees(saved.rev === 2 ? list : list.map(renew))};" in code
        assert "return old && {...old, list: twoFees(old.list.map(renew))};" in code
        assert "const kept = k => (typeof v[k] === 'string' ? v[k] : k === 'earlyYears' || k === 'earlyFee' ? K.inStr(0) : '');" in code
        migrate = code.split("const twoFees = list => {")[1].split("\n};")[0]
        for line in ["it.name === t.was.regularNow && is(it, 'fee', p.earlyFee) && is(it, 'earlyYears', 0)",
                     "name: t.presets.regular, v: {...it.v, fee: K.inStr(p.fee), earlyYears: K.inStr(p.earlyYears), earlyFee: K.inStr(p.earlyFee)}",
                     "it.name === t.was.regular2031 && it.v.taxMode === p.taxMode && is(it, 'earlyYears', 0)",
                     "['own', 'refund', 'fee', 'yearlyFee', 'withdrawal'].every(k => is(it, k, p[k]))",
                     "return left.length ? left : out;"]:
            assert line in migrate, line
        assert FLAT_LATER["fee"] == REGULAR["fee"] and FLAT_NOW["fee"] == REGULAR["earlyFee"]   # what those cards held

    def test_one_button_resets_everything(self):
        # Since 3.2 one button brings back every default: the shared numbers and the investments. Before, two
        # buttons of the same name each reset half of the page.
        code = script("ui")
        assert HTML.count('data-t="reset"') == 1 and 'id="sreset"' not in HTML and "sharedStatus" not in code
        handler = code.split("$('#reset').addEventListener('click', () => {")[1].split("\n});")[0]
        for line in ["undo = {list: JSON.parse(JSON.stringify(S.list)), shared: {...S.shared}};", "S.shared = sharedDefaults();",
                     "S.list = presets();", "renderShared();", "renderList();", "listStatus({kind: 'reset'});"]:
            assert line in handler, line
        assert "const defaults = () => ({shared: sharedDefaults(), list: presets()});" in code   # the same as a first visit
        # «Undo» brings back what the reset replaced, the shared numbers included; after a removal only the list.
        assert "if (undo) { S.list = undo.list; if (undo.shared) { S.shared = undo.shared; renderShared(); } undo = null; renderList(); }" in code
        assert "const remember = () => { undo = {list: JSON.parse(JSON.stringify(S.list))}; };" in code
        # A new language rewrites what «Undo» would bring back as well.
        assert "if (undo) { shared(undo.shared); list(undo.list); }" in code
        for code_, label in zip(LANGS, ["reset: 'Сбросить всё',", "reset: 'Reset everything',", "reset: 'Alles zurücksetzen',"]):
            assert label in script("text"), code_


# --- The page with contributions fixed in euros -----------------------------------------------------------------

NOMINAL_STEPS = {   # at the defaults, the ETF's «How it's calculated»: the growth in euros, the last contribution, today's money
    "ru": ["вместе с инфляцией: (1 + 4,52\u00a0%) × (1\u00a0+\u00a02\u00a0%) − 1 = 6,6104\u00a0%",
           "последний стоит 1\u00a0000,00 ÷\u00a0(1\u00a0+\u00a02\u00a0%)<sup>37</sup> = 480,61\u00a0€",
           "капитал 869\u00a0865\u00a0€", "÷\u00a0(1\u00a0+\u00a02\u00a0%)<sup>37</sup> = ÷\u00a02,0807",
           "Остальные 1\u00a0365\u00a0915\u00a0€ из 1\u00a0809\u00a0915\u00a0€ капитала — рост вместе с инфляцией."],
    "en": ["with inflation: (1 + 4.52%) × (1\u00a0+\u00a02%) − 1 = 6.6104%",
           "the last one is worth 1,000.00 ÷\u00a0(1\u00a0+\u00a02%)<sup>37</sup> = €480.61", "so the capital is €869,865",
           "÷\u00a0(1\u00a0+\u00a02%)<sup>37</sup> = ÷\u00a02.0807",
           "The remaining €1,365,915 of the €1,809,915 capital is growth, inflation included."],
    "de": ["samt Inflation: (1 + 4,52\u00a0%) × (1\u00a0+\u00a02\u00a0%) − 1 = 6,6104\u00a0%",
           "Der letzte ist 1.000,00 ÷\u00a0(1\u00a0+\u00a02\u00a0%)<sup>37</sup> = 480,61\u00a0€ wert",
           "das Kapital beträgt 869.865\u00a0€", "÷\u00a0(1\u00a0+\u00a02\u00a0%)<sup>37</sup> = ÷\u00a02,0807",
           "Die übrigen 1.365.915\u00a0€ der 1.809.915\u00a0€ Kapital sind Wachstum, samt Inflation."],
}
NOMINAL_TEXTS = {   # what says so at the top, in «How we calculate» and in the defaults, each language's way
    "ru": {"title": "Пенсия: взносы без индексации", "h1": "взносы без индексации",
           "lede": "одна и та же сумма в евро каждый месяц, все годы взносов",
           "method": ["<code>G = (1 + g) × (1 + 2&nbsp;%) − 1</code>", "<code>i = (1 + G)^(1/12) − 1</code>",
                      "<code>V × ((1 + G)^n − 1) ÷ i</code> — в евро того года", "× (1 + G)^(годы ожидания)",
                      "<code>÷ (1 + 2&nbsp;%)^(годы до изъятий)</code>"],
           "defaults": "1&nbsp;000 ÷ 1,02<sup>37</sup> ≈ 481&nbsp;€", "foot": "Версия 1.2 от 09.12.2026"},
    "en": {"title": "Pension: contributions fixed in euros", "h1": "contributions fixed in euros",
           "lede": "the same number of euros every month for all the years of paying in",
           "method": ["<code>G = (1 + g) × (1 + 2%) − 1</code>", "<code>i = (1 + G)^(1/12) − 1</code>",
                      "<code>V × ((1 + G)^n − 1) ÷ i</code>, in the euros of that year", "× (1 + G)^(years of waiting)",
                      "<code>÷ (1 + 2%)^(years until withdrawals)</code>"],
           "defaults": "1,000 ÷ 1.02<sup>37</sup> ≈ €481", "foot": "Version 1.2, 9 December 2026"},
    "de": {"title": "Rente: Beiträge ohne Dynamik", "h1": "Beiträge ohne Dynamik",
           "lede": "jeden Monat derselbe Euro-Betrag, alle Einzahljahre lang",
           "method": ["<code>G = (1 + g) × (1 + 2&nbsp;%) − 1</code>", "<code>i = (1 + G)^(1/12) − 1</code>",
                      "<code>V × ((1 + G)^n − 1) ÷ i</code>, in Euro jenes Jahres", "× (1 + G)^(Wartejahre)",
                      "<code>÷ (1 + 2&nbsp;%)^(Jahre bis zur Entnahme)</code>"],
           "defaults": "1.000 ÷ 1,02<sup>37</sup> ≈ 481&nbsp;€", "foot": "Version 1.2 vom 09.12.2026"},
}


@pytest.fixture(scope="module")
def nominal_js():
    rng = random.Random(20261208)
    cases = [{"s": s, "inst": p} for s in (SHARED, GKV, PKV_EXAMPLE) for p in PRESETS]
    cases += [{"s": random_shared(rng), "inst": random_inst(rng)} for _ in range(400)]
    return cases, run_js(cases, [], NOMINAL_HTML)


class TestTheNominalPage:
    """The same page with every contribution the same number of euros until it stops, so worth less every year."""

    def test_it_is_the_page_with_one_flag_turned(self):
        assert HTML.count("  const NOMINAL = false;") == 1 and "const NOMINAL = true;" not in HTML
        assert NOMINAL_HTML == HTML.replace("  const NOMINAL = false;", "  const NOMINAL = true;").replace(
            "<title>Pension: a simple comparison</title>", "<title>Pension: contributions fixed in euros</title>")

    def test_it_is_the_month_by_month_growth_in_todays_money(self):
        rng = random.Random(20261208)
        cases = [(SHARED, p) for p in PRESETS] + [(random_shared(rng), random_inst(rng)) for _ in range(200)]
        for plan, inst in cases:
            assert math.isclose(grow(plan, inst, nominal=True)["capital"], in_todays_money(plan, inst),
                                rel_tol=1e-9, abs_tol=1e-6), (plan, inst)

    def test_the_growth_in_euros_and_the_rise_in_prices(self):
        r = grow(SHARED, ETF, nominal=True)
        assert math.isclose(1 + r["nominal"], (1 + r["growth"]) * 1.02) and round(r["nominal"] * 100, 4) == 6.6104
        assert math.isclose((1 + r["monthly"]) ** 12, 1 + r["nominal"], rel_tol=1e-14)
        assert round(r["prices"], 4) == 2.0807 and round(1000 / r["prices"], 2) == 480.61 and round(1000 / 1.02 ** 37) == 481
        assert round(r["atStop"]) == 1_809_915 and round(r["capital"]) == 869_865
        later = grow({"years": 20, "start": 37, "market": 5}, ETF, nominal=True)      # years without contributions
        assert math.isclose(later["capital"], later["atStop"] * (1 + later["nominal"]) ** 17 / 1.02 ** 37, rel_tol=1e-14)
        # The same contributions indexed with prices make the main page's capital; fixed in euros, about 78 % of it,
        # and a little less where the first years pay the higher fee: fixed in euros, they are worth the most.
        for p in PRESETS:
            ratio = grow(SHARED, p, nominal=True)["capital"] / grow(SHARED, p)["capital"]
            assert (0.76 if p["earlyYears"] else 0.77) < ratio < (0.77 if p["earlyYears"] else 0.78), (p, ratio)

    @needs_node
    def test_same_numbers_as_the_mirror(self, nominal_js):
        cases, out = nominal_js
        assert out["fund"] == FUND and out["presets"] == PRESETS and out["shared"] == SHARED
        for case, got, got_base, got_share in zip(cases, out["results"], out["bases"], out["shares"]):
            same(got, compute(case["s"], case["inst"], nominal=True), case)
            same(got_base, base(case["s"]), case)
            same(got_share, gain_share(case["s"]), case)

    @needs_node
    def test_pinned_defaults(self, nominal_js):
        results = nominal_js[1]["results"][:3]
        assert [round(r["capital"], 2) for r in results] == [869_865.06, 1_406_465.60, 1_423_803.78]
        assert [round(r["net"], 2) for r in results] == [2_253.81, 2_174.35, 2_197.28]

    def test_the_tax_on_a_smaller_pension(self):
        # A smaller pension pays the tariff's lower rates: the Nürnbergers about 2 points less than on the main page
        # (38.75 → 36.73 % on the regular contribution under today's terms). The fund's flat tax on its gain share
        # hardly moves (11.36 → 11.17 %): only its 1,000 € allowance weighs a little more on a smaller withdrawal.
        for p in PRESETS:
            fixed, indexed = compute(SHARED, p, nominal=True), compute(SHARED, p)
            drop = 100 * (indexed["rate"] - fixed["rate"])
            assert (0.1 < drop < 0.3) if p["taxMode"] == "gain" else (1.9 < drop < 2.1), (p["key"], drop)

    def test_the_gain_share_rule_holds_for_fixed_contributions(self):
        # The page's words on the 10 years more hold here too: over the same grid the formula stays within 2.5 points
        # of the lot-by-lot average when every contribution is the same number of euros.
        shares = fifo_shares(0.05, 37, 37, nominal=True)
        assert round(100 * sum(shares) / len(shares), 1) == 65.9 and shares == sorted(shares)
        worst = 0.0
        for rate in (0.03, 0.035, 0.04):
            for market in (3, 4, 4.5, 5, 6):
                for start in (20, 25, 30, 31, 37):
                    for years in (5, 10, 20, 30, 31, 37):
                        if years <= start:
                            got = fifo_shares(market / 100, years, start, rate, nominal=True)
                            worst = max(worst, abs(gain_share({"market": market, "start": start})["share"] - sum(got) / len(got)))
        assert worst <= 0.025, worst

    @needs_node
    def test_the_texts_say_so(self, nominal_page, page):
        for code in LANGS:
            got, main = nominal_page[code]["strings"], page[code]["strings"]
            want = NOMINAL_TEXTS[code]
            for key in ("title", "h1", "lede", "defaults", "foot"):
                assert want[key] in got[key], (code, key)
                assert want[key] not in main[key], (code, key)
            for formula in want["method"]:
                assert formula in got["method"] and formula not in main["method"], (code, formula)
            for formula in METHOD[code]:                        # the rest of «How we calculate» is the main page's
                if "g)" not in formula:
                    assert formula in got["method"], (code, formula)
            assert pct(code, FUND["inflation"]) in got["lede"] + got["method"] + got["defaults"]

    @needs_node
    def test_the_capital_is_written_out_in_euros_then_in_todays_money(self, nominal_page):
        for code in LANGS:
            etf = nominal_page[code]["rendered"][0]["insts"][0]
            for want in NOMINAL_STEPS[code]:
                assert want in etf["how"], (code, want)
            assert "869" in etf["sum"] and "480" not in etf["sum"]

    def test_it_stands_alone_and_keeps_its_numbers_apart(self):
        assert "<script src" not in NOMINAL_HTML and "<link" not in NOMINAL_HTML and "http" not in NOMINAL_HTML
        assert not re.search(r"больш\w* страниц|странице сравнения|big (page|comparison)|other page|andere\w* Seite|Vergleichsseite",
                             NOMINAL_HTML)
        assert "pension-simple-nominal-v1" in script("ui", NOMINAL_HTML)
