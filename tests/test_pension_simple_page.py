"""The simple pension page pages/pension_simple.html.

Every number on it is typed by hand. What all instruments share is typed once: the plan, the state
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
- since 3.5 (09.12.2026) a fee on contributions may be another one for the first years: the Nürnberger's regular
  contribution pays 23.9 % for 3 years and 4.5 % after, on one card where 3.4 had two. The capital is written out as two
  sums, and the page names the one fee that would give the same capital;
- since 3.6 (09.12.2026) another income in retirement may be typed, such as rent after the flat's costs: it is taxed by
  the tariff with the state pension, every instrument sits on top of both, and each chart shows it as a band of its own.
  It changes nothing in health insurance, and at 0, the default, nothing at all;
- since 4.0 (09.12.2026) the page counts in the euros of the year payouts start. Inflation is typed (2 % by default) and
  the market's growth stays above it: whatever is typed in euros is today's money and grows with prices, the tax law's
  borders and amounts with them, and the key amounts are also given in today's money. Contributions either rise with
  prices or stay the same number of euros (the separate page of 08.12.2026 for the latter is gone). A fund's yearly tax
  on the Vorabpauschale is worked out from a Basiszins 1.2 % above inflation instead of folded into its fee, and its gain
  share is the lot-by-lot average of 30 years of withdrawals sold first in, first out, not a fitted formula;
- since 4.1 (09.12.2026) the page opens with Pavel's own plan (DEFAULT_SHARED, DEFAULT_PRESETS): 600 € a month for 27
  years, payouts 10 years after the last contribution, 30 years of work at 1.9 points taken at 20 € a point, the ETF
  withdrawing 4 % and the Nürnbergers paying 4.8 %, the insurer's declared factor. The arithmetic stays pinned on the
  defaults of 4.0, kept as the worked example (SHARED, PRESETS), and saves still at those defaults take the new ones;
- since 4.2 (10.12.2026) the ETF and the Nürnbergers all pay the same rate: the Nürnbergers in their dynamic form, which
  never falls (2.91 % rising by the declared total interest less 0.25 %, worth a level 3.24 % at today's 3.2 %, 3.09 % at
  the 2015–2026 average of 2.8 %, 2.94 % at the 2.35 % of 2020–2023), the ETF the same, so that both are worth the same:
  3.2 % in 4.2, the round 3 % since 4.3. Saves still at the defaults of 4.1 or 4.2 take these;
- since 4.4 (14.12.2026) the state pension is a card of its own, for its points to be weighed against the others: the same
  600 € of one's own money and the same 47 % refund as the Nürnberger buy points at the price of a year on average pay
  (51,944 € × 18.6 % in 2026, the same in today's money every year), the points pay the value of a point typed with the
  state pension, are taxed with it and change health insurance: more KVdR contributions, or a larger subsidy toward a
  private premium. Every save made before gets the card.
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
from src.model.retirement_income import ABGELTUNGSTEUER, TEILFREISTELLUNG, capital_gains_rate, indexed_equivalent

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "pages" / "pension_simple.html"
HTML = PAGE.read_text(encoding="utf-8")
_spec = importlib.util.spec_from_file_location("pension_compare_reference", ROOT / "pages" / "pension_compare_reference.py")
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

YEAR_NOW = 2026                    # today's money is the euros of this year
SHARED = {"years": 37, "start": 37, "market": 5, "inflation": 2, "contrib": "rise", "work": 40, "points": 1.925,
          "rentenwert": 42.52, "mode": "pkv", "health": 12.35, "premium": 538, "basis": 317, "care": 57, "extra": 0}
PLAN_KEYS = ["years", "start", "market", "inflation"]
CONTRIBS = ["rise", "fixed"]       # contributions rise with prices, or stay the same number of euros
SHARED_KEYS = [*PLAN_KEYS, "work", "points", "rentenwert", "health", "premium", "basis", "care", "extra"]
SHARED_USES = {"gkv": [*PLAN_KEYS, "work", "points", "rentenwert", "health", "extra"],
               "pkv": [*PLAN_KEYS, "work", "points", "rentenwert", "premium", "basis", "care", "extra"]}
TODAY = {**SHARED, "inflation": 0}   # prices that stay: every amount and the law are today's, as before 4.0
FIXED = {**SHARED, "contrib": "fixed"}   # contributions fixed in euros
RENT = {**SHARED, "extra": 800}    # 800 € a month of rent after the flat's costs (3.6)
GKV = {**SHARED, "mode": "gkv"}
PKV_EXAMPLE = {**TODAY, "premium": 600, "basis": 450, "care": 60}   # the example premiums of versions 1.4 and 1.5

KEYS = ["own", "refund", "fee", "earlyYears", "earlyFee", "yearlyFee", "withdrawal", "tax", "contribRate"]
GROWTH = ["own", "refund", "fee", "earlyYears", "earlyFee", "yearlyFee", "withdrawal"]
USES = {"income": GROWTH, "gain": GROWTH, "manual": [*GROWTH, "tax"], "state": ["own", "refund", "contribRate"]}
# The state pension's contribution rate in 2026 (and, by the government's report of 18.11.2026, in 2027) and the
# provisional average pay of 2026 (SVBezGrV 2026): a point, a year on average pay, costs 51,944 € × 18.6 % = 9,661.58 €.
RATE, PAY = 18.6, 51_944
ETF = {"key": "etf", "own": 1000, "refund": 0, "fee": 0, "earlyYears": 0, "earlyFee": 0, "yearlyFee": 0.07, "withdrawal": 3.5,
       "taxMode": "gain", "tax": 12, "contribRate": RATE}
NUERNBERGER = {"own": 1000, "refund": 47, "earlyYears": 0, "earlyFee": 0, "yearlyFee": 0.77, "withdrawal": 3,
               "taxMode": "income", "tax": 40, "contribRate": RATE}
REGULAR = {"key": "regular", **NUERNBERGER, "fee": 4.5, "earlyYears": 3, "earlyFee": 23.9}   # 23.9 % for 3 years, then 4.5 %
ZUZAHLUNG = {"key": "zuzahlung", **NUERNBERGER, "fee": 7}
PRESETS = [ETF, REGULAR, ZUZAHLUNG]
FLAT_NOW, FLAT_LATER = {**NUERNBERGER, "fee": 23.9}, {**NUERNBERGER, "fee": 4.5}   # the two cards 3.4 had instead
BLANK = {"own": 1000, "refund": 0, "fee": 0, "earlyYears": 0, "earlyFee": 0, "yearlyFee": 0, "withdrawal": 3.5,
         "taxMode": "manual", "tax": 0, "contribRate": RATE}
# The state pension as a card (4.4): its contributions out of pay before tax, so the same refund as the Nürnberger's.
STATE = {"key": "state", "own": 1000, "refund": 47, "fee": 0, "earlyYears": 0, "earlyFee": 0, "yearlyFee": 0, "withdrawal": 0,
         "taxMode": "state", "tax": 0, "contribRate": RATE}
FUND = {"basiszins": 1.2, "deemed": 70, "years": 30}   # the Basiszins above inflation, the Vorabpauschale, years averaged
# SHARED and PRESETS above are the worked example everything is pinned on: the page's defaults of 4.0. Since 4.1 the page
# opens with Pavel's plan of 09.12.2026: «поменяй дефолт Свои деньги в месяц, € на 600 / Изъятие в год, % капитала - 4 для
# etf, 4.8 - nuernberger / … работаю 30 а не 40 лет, контриьюшены завершаю за 10 лет до пенсии», then «пусть будет 1.9 бала в
# год, но стоимость балла 20 евро». In 4.2 every payout was 3.2 %, Pavel's «Да, поставь» of 10.12.2026 to «Поставить
# на странице пару для динамической формы — ETF 3,2 % и Нюрнбергер 3,2 %?»; since 4.3 it is 3 %, his «Поменяй дефолт на 3%
# вместо 3.2% для всех инструментов на страницу» of the same day. The Nürnbergers' typed rate starts at their rate by the
# tariff: 24 % (28 % in 4.1, 40 % before). Since 4.4 a fourth card, Pavel's of 14.12.2026: «Я хочу добавить в сравнение
# совершенно другой класс - гос пенсия в германии … То, чкоглько стоят балы - уже параметр нашей страницы. У этой пенсии есть
# то же преимущество что и у нюрнбергера - она вычитается из налога, это учитываем так же как у нюрнбергера».
DEFAULT_SHARED = {**SHARED, "years": 27, "work": 30, "points": 1.9, "rentenwert": 20}
DEFAULT_ETF = {**ETF, "own": 600, "withdrawal": 3}
DEFAULT_REGULAR = {**REGULAR, "own": 600, "withdrawal": 3, "tax": 24}
DEFAULT_ZUZAHLUNG = {**ZUZAHLUNG, "own": 600, "withdrawal": 3, "tax": 24}
DEFAULT_STATE = {**STATE, "own": 600}
DEFAULT_GROWTH = [DEFAULT_ETF, DEFAULT_REGULAR, DEFAULT_ZUZAHLUNG]     # the cards with a capital
DEFAULT_PRESETS = [*DEFAULT_GROWTH, DEFAULT_STATE]
DEFAULT_BLANK = {**BLANK, "own": 600, "withdrawal": 3}
# A state pension card in each branch of its arithmetic: a private subsidy that grows, reaches half the premium on the way
# or is there already, with a deduction that changes or stays; the KVdR below its ceiling, reaching it, over it or at 0 %;
# contributions fixed in euros with prices that rise, stay or fall; no contributions, or none yet; none of one's own;
# no refund; no state pension; other income; under the deductions; the top zone.
STATE_CASES = [
    (DEFAULT_SHARED, {**STATE, "own": 3000}), (SHARED, STATE), ({**SHARED, "premium": 1500, "basis": 200, "care": 20}, STATE),
    ({**DEFAULT_SHARED, "mode": "gkv"}, STATE), (GKV, STATE), ({**GKV, "rentenwert": 80}, STATE), ({**GKV, "health": 0}, STATE),
    (FIXED, STATE), ({**FIXED, "inflation": 0}, STATE), ({**FIXED, "inflation": -2}, STATE), (TODAY, STATE),
    ({**SHARED, "years": 0, "start": 0}, STATE), ({**SHARED, "years": 0}, STATE), ({**SHARED, "years": 40, "start": 30}, STATE),
    (SHARED, {**STATE, "own": 0}), (SHARED, {**STATE, "refund": 0}), ({**SHARED, "work": 0}, STATE), ({**GKV, "work": 0}, STATE),
    (RENT, STATE), ({**SHARED, "work": 1, "points": 1}, {**STATE, "own": 20}),
    ({**SHARED, "work": 70, "points": 3, "rentenwert": 200}, {**STATE, "own": 10_000}),
]

FREE, END1, END2, END3 = 12_348, 17_799, 69_878, 277_825
TARIFF = {"free": FREE, "end1": END1, "end2": END2, "end3": END3, "a1": 914.51, "b1": 1400, "a2": 173.10, "b2": 2397,
          "c2": 1034.87, "rate3": 0.42, "off3": 11135.63, "rate4": 0.45, "off4": 19470.38}
SOLI_RATE, SOLI_PHASE, SOLI_FREE = 0.055, 0.119, 20_350
HEALTH_CAP = 69_750 / 12
SUBSIDY = (0.146 + 0.029) / 2      # §106 SGB VI, a share of the state pension
CAP, CAP_ALONE = 1_900, 2_800      # §10 Abs. 4, with a subsidy toward the premium and without one
GAIN_RATE, EXEMPT, ALLOWANCE = 0.25 * 1.055, 0.3, 1_000   # §32d Abs. 1 with the Soli, §20 InvStG, §20 Abs. 9


# --- The Python mirror of the page's model ----------------------------------------------------------------

def law(k: float = 1.0) -> dict:
    """The law of 2026 when prices are k times today's: every border and amount k times, the quadratic zones' first
    coefficient divided by k, so that k times an income pays k times the tax before rounding."""
    t = TARIFF
    return {"k": k, "free": t["free"] * k, "end1": t["end1"] * k, "end2": t["end2"] * k, "end3": t["end3"] * k,
            "a1": t["a1"] / k, "b1": t["b1"], "a2": t["a2"] / k, "b2": t["b2"], "c2": t["c2"] * k, "rate3": t["rate3"],
            "off3": t["off3"] * k, "rate4": t["rate4"], "off4": t["off4"] * k, "soliFree": SOLI_FREE * k,
            "werbung": 102 * k, "special": 36 * k, "healthCap": HEALTH_CAP * k, "cap": CAP * k, "capAlone": CAP_ALONE * k,
            "saver": ALLOWANCE * k}


LAW = law()                        # the law of 2026 as it stands


def tariff(x: float, L: dict = LAW) -> float:
    """§32a EStG on a whole-euro income, before the tax is floored, in the page's order of operations."""
    if x <= L["free"]:
        return 0.0
    if x <= L["end1"]:
        y = (x - L["free"]) / 10000
        return (L["a1"] * y + L["b1"]) * y
    if x <= L["end2"]:
        z = (x - L["end1"]) / 10000
        return (L["a2"] * z + L["b2"]) * z + L["c2"]
    if x <= L["end3"]:
        return L["rate3"] * x - L["off3"]
    return L["rate4"] * x - L["off4"]


def zone(x: float, L: dict = LAW) -> int:
    return 0 if x <= L["free"] else 1 if x <= L["end1"] else 2 if x <= L["end2"] else 3 if x <= L["end3"] else 4


def soli(est: float, L: dict = LAW) -> float:
    if est <= L["soliFree"]:
        return 0.0
    return math.floor(min(SOLI_RATE * est, SOLI_PHASE * (est - L["soliFree"])) * 100) / 100


def year_tax(income: float, L: dict = LAW) -> dict:
    zve = math.floor(max(0.0, income))
    est = math.floor(tariff(zve, L))
    s = soli(est, L)
    return {"zve": zve, "zone": zone(zve, L), "est": est, "soli": s, "total": est + s}


def marginal(x: float, L: dict = LAW) -> float:
    """The tax on the next euro, the Soli included: the slope of the unrounded tax."""
    if x < L["free"]:
        m = 0.0
    elif x < L["end1"]:
        m = (2 * L["a1"] * (x - L["free"]) / 10000 + L["b1"]) / 10000
    elif x < L["end2"]:
        m = (2 * L["a2"] * (x - L["end1"]) / 10000 + L["b2"]) / 10000
    elif x < L["end3"]:
        m = L["rate3"]
    else:
        m = L["rate4"]
    est = tariff(x, L)
    if est < L["soliFree"]:
        return m
    return m * (1 + (SOLI_PHASE if SOLI_PHASE * (est - L["soliFree"]) < SOLI_RATE * est else SOLI_RATE))


def unrounded(x: float, L: dict = LAW) -> float:
    """The tax and Soli on x before any rounding: what the area under the chart's line adds up to."""
    t = tariff(x, L)
    return t + (0.0 if t <= L["soliFree"] else min(SOLI_RATE * t, SOLI_PHASE * (t - L["soliFree"])))


def prices(s: dict) -> float:
    """How much prices grow until withdrawals start."""
    return (1 + s["inflation"] / 100) ** s["start"]


def base(s: dict, more: float = 0) -> dict:
    """The state pension and any other income, what is deducted and their tax, in the euros of the year withdrawals
    start: what is typed in today's euros grows with prices. The same for every instrument; `more` points on top are a
    state pension card's (4.4)."""
    k = prices(s)
    L = law(k)
    value = s["rentenwert"] * k
    state = (s["work"] * s["points"] + more) * value
    state_year = 12 * state
    extra = s["extra"] * k
    extra_year = 12 * extra
    premium, basis, care = s["premium"] * k, s["basis"] * k, s["care"] * k
    health_base = subsidy = basic_year = leftover = rest_year = cap = math.nan
    if s["mode"] == "pkv":
        subsidy = min(state * SUBSIDY, premium / 2)                       # a month, tax-free
        basic_year = 12 * max(0, basis + care - subsidy)                  # deducted in full
        leftover = 12 * max(0, subsidy - basis - care)
        rest_year = max(0, 12 * (premium - basis) - leftover)             # the rest of the health premium
        cap = L["cap"] if subsidy > 0 else L["capAlone"]
        health_year = max(basic_year, min(basic_year + rest_year, cap))
    else:
        health_base = min(state, L["healthCap"])
        health_year = 12 * health_base * s["health"] / 100
    deductions = health_year + L["werbung"] + L["special"]
    # The state pension with nothing else, then the other income on top: what that adds is the other income's tax.
    state_income = state_year - deductions
    state_alone = year_tax(state_income, L)
    alone_income = state_income + extra_year
    alone = year_tax(alone_income, L)
    before = state_year + extra_year
    return {"k": k, "year": YEAR_NOW + s["start"], "value": value, "state": state, "stateYear": state_year, "extra": extra,
            "extraYear": extra_year, "premium": premium, "basis": basis, "care": care, "healthBase": health_base,
            "subsidy": subsidy, "basicYear": basic_year, "leftover": leftover, "restYear": rest_year, "cap": cap,
            "healthYear": health_year, "deductions": deductions, "stateIncome": state_income, "stateAlone": state_alone,
            "extraTax": alone["total"] - state_alone["total"], "aloneIncome": alone_income, "alone": alone,
            "aloneRate": alone["total"] / before if before > 0 else math.nan, "next": marginal(alone["zve"], L)}


def on_top(b: dict, gross: float) -> dict:
    """A pension taxed by the tariff with the state pension and any other income: the tax on all less the tax without it."""
    L, yearly = law(b["k"]), 12 * gross
    both = year_tax(b["aloneIncome"] + yearly, L)
    tax_year = both["total"] - b["alone"]["total"]
    return {"yearly": yearly, "bothIncome": b["aloneIncome"] + yearly, "both": both, "taxYear": tax_year,
            "rate": tax_year / yearly if yearly > 0 else math.nan}


def fund(s: dict, inst: dict) -> dict:
    """A fund taxed on its gain: a unit's growth in euros, the Basiszins, the advance sum and its yearly tax."""
    infl, growth = s["inflation"] / 100, (s["market"] - inst["yearlyFee"]) / 100
    r = (1 + growth) * (1 + infl) - 1
    basiszins = (1 + FUND["basiszins"] / 100) * (1 + infl) - 1
    deemed = max(0, FUND["deemed"] / 100 * basiszins)
    v = min(deemed, r) if r > 0 else 0
    tau = v * (1 - EXEMPT) * GAIN_RATE
    limit = 1 - v / r if r > v else 0
    return {"r": r, "basiszins": basiszins, "deemed": deemed, "v": v, "tau": tau, "limit": limit}


def gain_share(s: dict, inst: dict) -> dict:
    """The gain share of a fund's withdrawals: the average over 30 years of the part of each year's sales that is gain,
    every month's contribution a lot of its own, sold first in, first out, as the page works it out."""
    f = fund(s, inst)
    infl, fixed = s["inflation"] / 100, s["contrib"] == "fixed"
    tax = GAIN_RATE * (1 - EXEMPT)
    pay = min(s["years"], s["start"])
    early_years = min(inst["earlyYears"] if inst["earlyYears"] > 0 else 0, pay)
    late = 1 - inst["fee"] / 100
    early = 1 - inst["earlyFee"] / 100 if early_years > 0 else late
    g, q = (1 + f["r"]) ** (1 / 12) - 1, (1 + infl) ** (1 / 12)
    lots: list[list[float]] = []        # [units, basis, year, month], oldest first
    first, price, due, aged = 0, 1.0, 0.0, 0.0

    def advance(year: int, p0: float) -> float:
        per_unit, total = min(f["deemed"] * p0, max(price - p0, 0.0)), 0.0
        for lot in lots[first:]:
            deemed = lot[0] * per_unit * (12 if lot[2] < year else 13 - lot[3]) / 12
            lot[1] += deemed
            total += deemed
        return total * tax

    def sell(amount: float, net: bool, now: float | None = None) -> tuple[float, float]:
        nonlocal first, aged
        gain = sold = 0.0
        while amount > 1e-12 and first < len(lots):
            lot = lots[first]
            worth = lot[0] * price
            keep = 1 - max(0.0, 1 - lot[1] / worth) * tax if net else 1
            take = min(amount / keep, worth)
            part = take / worth
            if now is not None:
                aged += take * (now - (lot[2] - 1 + lot[3] / 12))
            gain += take - lot[1] * part
            sold += take
            if part > 1 - 1e-12:
                first += 1
            else:
                lot[0] *= 1 - part
                lot[1] *= 1 - part
            amount -= take * keep
        return gain, sold

    for year in range(1, s["start"] + 1):
        p0 = price
        for month in range(1, 13):
            price *= 1 + g
            if year <= pay:
                j = 12 * (year - 1) + month
                euros = (early if j <= 12 * early_years else late) * (1 if fixed else q ** j)
                if euros > 0:
                    lots.append([euros / price, euros, year, month])
        due = advance(year, p0)
    units = 0.0
    for lot in lots[first:]:
        units += lot[0]
    target = inst["withdrawal"] / 100 * units * price
    shares: list[float] = []
    held: list[float] = []
    for year in range(s["start"] + 1, s["start"] + FUND["years"] + 1):
        p0, gain, sold, aged = price, 0.0, 0.0, 0.0
        for month in range(12):
            price *= 1 + g
            if month == 0:
                sell(due, True)
            x = sell(target / 12, False, year - 1 + (month + 1) / 12)
            gain += x[0]
            sold += x[1]
        due = advance(year, p0)
        if sold > 0:
            shares.append(gain / sold)
            held.append(aged / sold)
        target *= 1 + infl
    total = 0.0                         # summed left to right, as the page does (Python's sum() compensates)
    for x in shares:
        total += x
    mean = total / len(shares) if shares else 0
    return {**f, "shares": shares, "held": held, "mean": mean, "share": max(0, mean)}


def on_gain(b: dict, gross: float, profit: float) -> dict:
    """A fund withdrawal: its gain share, 70 % of it, less 1,000 € a year in today's money; flat, or by the tariff where lower."""
    L, yearly = law(b["k"]), 12 * gross
    gain = yearly * profit / 100
    exempt = gain * EXEMPT
    partial = gain - exempt
    taxable = max(0, partial - L["saver"])
    flat = taxable * GAIN_RATE
    both = year_tax(b["aloneIncome"] + taxable, L)
    tariff_tax = both["total"] - b["alone"]["total"]
    by_tariff = tariff_tax < flat
    tax_year = tariff_tax if by_tariff else flat
    return {"yearly": yearly, "profit": profit, "gain": gain, "exempt": exempt, "partial": partial, "taxable": taxable, "flat": flat,
            "bothIncome": b["aloneIncome"] + taxable, "both": both, "tariffTax": tariff_tax, "byTariff": by_tariff,
            "taxYear": tax_year, "rate": tax_year / yearly if yearly > 0 else math.nan}


def manual(gross: float, tax: float) -> dict:
    yearly = 12 * gross
    return {"yearly": yearly, "taxYear": yearly * tax / 100, "rate": tax / 100}


def buy(s: dict, inst: dict) -> dict:
    """A state pension card (4.4): its contributions buy points at the price of a year on average pay, the same in today's
    money every year, as average pay rises with prices; contributions fixed in euros buy a month of prices less every
    month. The points pay the value of a point typed with the state pension, in the euros of the first withdrawal."""
    pay = min(s["years"], s["start"])
    wait = s["start"] - pay
    months = 12 * pay
    paid = inst["own"] / (1 - inst["refund"] / 100)
    price = PAY * inst["contribRate"] / 100
    fixed, infl = s["contrib"] == "fixed", s["inflation"] / 100
    infl_month = (1 + infl) ** (1 / 12) - 1
    per_euro = months if not fixed or infl_month == 0 else (1 - (1 + infl) ** -pay) / infl_month
    points = paid * per_euro / price
    k = prices(s)
    value = s["rentenwert"] * k
    return {"payYears": pay, "wait": wait, "paid": paid, "price": price, "inflMonth": infl_month, "perEuro": per_euro,
            "points": points, "prices": k, "value": value, "gross": points * value, "ownTotal": inst["own"] * 12 * pay}


def on_state(s: dict, b: dict, gross: float, more: float) -> dict:
    """The card's points join the state pension's: its tax is the tax on both less the tax without them, and health
    insurance changes with the pension, by more KVdR contributions or by a larger subsidy toward a private premium."""
    a = base(s, more)
    yearly = 12 * gross
    tax_year = a["alone"]["total"] - b["alone"]["total"]
    health_change = 12 * (b["subsidy"] - a["subsidy"]) if s["mode"] == "pkv" else a["healthYear"] - b["healthYear"]
    return {"all": a, "yearly": yearly, "bothIncome": a["aloneIncome"], "both": a["alone"], "taxYear": tax_year,
            "healthChange": health_change, "rate": tax_year / yearly if yearly > 0 else math.nan}


def grow(s: dict, inst: dict) -> dict:
    """The capital and the pension before tax, step by step as the page's «Как считаем» writes them: counted in today's
    money where contributions rise with prices, in euros where they are fixed, and brought to the euros of the first
    withdrawal."""
    pay = min(s["years"], s["start"])
    wait = s["start"] - pay
    paid = inst["own"] / (1 - inst["refund"] / 100)
    invested = paid * (1 - inst["fee"] / 100)
    # The first `earlyYears` years of contributions, as far as there are any, pay `earlyFee` instead of `fee`.
    early = min(inst["earlyYears"] if inst["earlyYears"] > 0 else 0, pay)
    invested_early = paid * (1 - inst["earlyFee"] / 100) if early > 0 else invested
    fixed, infl = s["contrib"] == "fixed", s["inflation"] / 100
    growth = (s["market"] - inst["yearlyFee"]) / 100
    euro = (1 + growth) * (1 + infl) - 1
    vorab = fund(s, inst)["tau"] if inst["taxMode"] == "gain" else 0
    nominal = euro - vorab
    real = (1 + nominal) / (1 + infl) - 1 if vorab > 0 else growth
    annual = nominal if fixed else real                                # the yearly growth the capital is counted at
    monthly = (1 + annual) ** (1 / 12) - 1
    grown = (1 + annual) ** pay
    per_euro = 12 * pay if monthly == 0 else (grown - 1) / monthly
    late_grown = (1 + annual) ** (pay - early)                           # the later contributions lie `early` years less
    late_per_euro = 12 * (pay - early) if monthly == 0 else (late_grown - 1) / monthly
    early_per_euro = per_euro - late_per_euro
    at_stop = invested_early * early_per_euro + invested * late_per_euro
    early_share = early_per_euro / per_euro if per_euro > 0 else 0
    fee_all = inst["fee"] * (1 - early_share) + (inst["earlyFee"] if early > 0 else inst["fee"]) * early_share
    later = (1 + annual) ** wait
    k = prices(s)
    counted = at_stop * later
    capital = counted if fixed else counted * k
    return {"payYears": pay, "wait": wait, "paid": paid, "invested": invested, "earlyYears": early, "investedEarly": invested_early,
            "growth": growth, "euro": euro, "vorab": vorab, "nominal": nominal, "real": real, "annual": annual, "monthly": monthly,
            "grown": grown, "perEuro": per_euro, "lateGrown": late_grown, "latePerEuro": late_per_euro,
            "earlyPerEuro": early_per_euro, "earlyShare": early_share, "feeAll": fee_all, "atStop": at_stop, "later": later,
            "prices": k, "capital": capital, "today": counted / k if fixed else counted,
            "gross": capital * inst["withdrawal"] / 100 / 12, "ownTotal": inst["own"] * 12 * pay}


def compute(s: dict, inst: dict) -> dict:
    """One instrument: its pension and the tax on it, as if it were the only one on top of the state pension and any
    other income, in the euros of the first withdrawal; the pension after tax also in today's money."""
    if inst["taxMode"] == "state":
        g, b = buy(s, inst), base(s)
        t = on_state(s, b, g["gross"], g["points"])
        tax, health = t["taxYear"] / 12, t["healthChange"] / 12
        net = g["gross"] - tax - health
        return {**g, **t, "tax": tax, "health": health, "net": net, "netToday": net / g["prices"]}
    g, b = grow(s, inst), base(s)
    mode = inst["taxMode"]
    t = on_top(b, g["gross"]) if mode == "income" else on_gain(b, g["gross"], 100 * gain_share(s, inst)["share"]) \
        if mode == "gain" else manual(g["gross"], inst["tax"])
    tax = t["taxYear"] / 12
    net = g["gross"] - tax
    return {**g, **t, "tax": tax, "net": net, "netToday": net / g["prices"]}


def of_month(r: dict, month: int) -> float:
    """What the contribution of a month, counted from 1, puts into the capital in today's money: the early fee first."""
    return r["investedEarly"] if month <= 12 * r["earlyYears"] else r["invested"]


def by_month(s: dict, inst: dict) -> float:
    """The capital grown one month at a time in euros: the month's growth, then the month's contribution after that
    month's fee, in the euros of that month: the same number of euros where fixed, more by a month of prices where not."""
    r = grow(s, inst)
    i = (1 + r["nominal"]) ** (1 / 12) - 1
    rise = 1.0 if s["contrib"] == "fixed" else (1 + s["inflation"] / 100) ** (1 / 12)
    capital = 0.0
    for month in range(1, 12 * r["payYears"] + 1):
        capital = capital * (1 + i) + of_month(r, month) * rise ** month
    for _ in range(r["wait"]):
        capital *= 1 + r["nominal"]
    return capital


def in_todays_money(s: dict, inst: dict) -> float:
    """The same in today's money: the month's growth above inflation, then the month's contribution, which a month more
    of inflation makes worth less where it is fixed in euros."""
    r = grow(s, inst)
    month_prices = (1 + s["inflation"] / 100) ** (1 / 12)
    real = (1 + r["nominal"]) ** (1 / 12) / month_prices - 1
    capital = 0.0
    for month in range(1, 12 * r["payYears"] + 1):
        euros = of_month(r, month) * (1.0 if s["contrib"] == "fixed" else month_prices ** month)
        capital = capital * (1 + real) + euros / month_prices ** month
    for _ in range(r["wait"]):
        capital *= (1 + r["nominal"]) / (1 + s["inflation"] / 100)
    return capital


def random_shared(rng: random.Random) -> dict:
    years = rng.randint(0, 60)
    premium = rng.choice([0, 538, round(rng.uniform(0, 1_500), 2)])
    return {"years": years, "start": rng.choice([years, rng.randint(0, 70)]),
            "market": rng.choice([round(rng.uniform(-5, 10), 2), 1.0]),
            "inflation": rng.choice([2, 0, round(rng.uniform(-3, 10), 2)]), "contrib": rng.choice(CONTRIBS),
            "work": rng.randint(0, 50), "points": rng.choice([1.925, round(rng.uniform(0, 2.5), 3)]),
            "rentenwert": rng.choice([42.52, round(rng.uniform(20, 80), 2)]), "mode": rng.choice(["gkv", "pkv"]),
            "health": rng.choice([0, 12.35, round(rng.uniform(0, 20), 2)]),
            "premium": premium, "basis": round(rng.uniform(0, premium), 2), "care": round(rng.uniform(0, 150), 2),
            "extra": rng.choice([0, 0, round(rng.uniform(0, 3_000), 2)])}


def random_inst(rng: random.Random) -> dict:
    return {"own": rng.choice([0, round(rng.uniform(1, 3_000), 2)]), "refund": round(rng.uniform(0, 60), 2),
            "fee": round(rng.uniform(0, 30), 2), "earlyYears": rng.choice([0, 0, rng.randint(1, 60)]),
            "earlyFee": round(rng.uniform(0, 40), 2), "yearlyFee": rng.choice([1.0, round(rng.uniform(0, 3), 2)]),
            "withdrawal": round(rng.uniform(0, 8), 2), "taxMode": rng.choice(list(USES)), "tax": round(rng.uniform(0, 50), 2),
            "contribRate": rng.choice([RATE, round(rng.uniform(1, 30), 2)])}


def same(got, want, where) -> None:
    """A JavaScript result against the mirror's: NaN comes back as null, floats to the last bits."""
    if isinstance(want, dict):
        assert set(got) == set(want), where
        for k, v in want.items():
            same(got[k], v, (where, k))
    elif isinstance(want, list):
        assert len(got) == len(want), where
        for n, (g, w) in enumerate(zip(got, want)):
            same(g, w, (where, n))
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
        cases = [(s, p) for s in (SHARED, FIXED, TODAY) for p in PRESETS] + [(random_shared(rng), random_inst(rng)) for _ in range(300)]
        for plan, inst in cases:
            assert math.isclose(grow(plan, inst)["capital"], by_month(plan, inst), rel_tol=1e-9, abs_tol=1e-6), (plan, inst)

    def test_in_todays_money_it_is_the_month_by_month_growth_above_inflation(self):
        rng = random.Random(20261208)
        cases = [(s, p) for s in (SHARED, FIXED) for p in PRESETS] + [(random_shared(rng), random_inst(rng)) for _ in range(300)]
        for plan, inst in cases:
            r = grow(plan, inst)
            assert math.isclose(r["today"], in_todays_money(plan, inst), rel_tol=1e-9, abs_tol=1e-6), (plan, inst)
            assert math.isclose(r["capital"], r["today"] * r["prices"], rel_tol=1e-12, abs_tol=1e-9), (plan, inst)

    def test_twelve_months_make_the_year(self):
        for plan in (SHARED, FIXED, TODAY):
            r = grow(plan, ETF)
            assert math.isclose((1 + r["monthly"]) ** 12, 1 + r["annual"], rel_tol=1e-14)
        # Contributions that rise with prices are counted in today's money, above inflation; fixed ones in euros.
        assert grow(SHARED, ETF)["annual"] == grow(SHARED, ETF)["real"] and grow(FIXED, ETF)["annual"] == grow(FIXED, ETF)["nominal"]

    def test_the_market_in_euros_and_the_funds_yearly_tax(self):
        # Pavel, 09.12.2026: the market stays above inflation, «7 против 7.1 меня не беспокоят». In euros it grows by
        # (1 + g) × (1 + inflation) − 1: 7.1 % at 5 % and 2 %, 7.0286 % after the fund's 0.07 %.
        assert round((1.05 * 1.02 - 1) * 100, 1) == 7.1
        r = grow(SHARED, ETF)
        assert round(r["growth"] * 100, 2) == 4.93 and math.isclose(1 + r["euro"], 1.0493 * 1.02) and round(r["euro"] * 100, 4) == 7.0286
        # A fund taxed on its gain pays each year's tax on the Vorabpauschale out of the capital, 0.4167 % of it at the
        # defaults: in euros it grows by 6.6119 %, above inflation by 4.5215 %.
        assert round(r["vorab"] * 100, 4) == 0.4167 and round(r["nominal"] * 100, 4) == 6.6119 and round(r["real"] * 100, 4) == 4.5215
        assert math.isclose(1 + r["real"], (1 + r["nominal"]) / 1.02, rel_tol=1e-15)
        for p in PRESETS[1:]:                 # the Nürnbergers pay no such tax
            q = grow(SHARED, p)
            assert q["vorab"] == 0 and q["real"] == q["growth"] and q["nominal"] == q["euro"]

    def test_the_refund_and_the_fee(self):
        r = grow(SHARED, ZUZAHLUNG)
        assert round(r["paid"], 2) == 1_886.79           # 1,000 ÷ (1 − 47 %)
        assert round(r["invested"], 2) == 1_754.72       # less the 7 % fee
        r = grow(SHARED, REGULAR)
        assert round(r["investedEarly"], 2) == 1_435.85 and round(r["invested"], 2) == 1_801.89   # less 23.9 %, then 4.5 %

    def test_zero_growth_is_the_sum_of_contributions(self):
        r = grow({**TODAY, "years": 10, "start": 10, "market": 1}, {**ETF, "yearlyFee": 1})
        assert r["growth"] == 0 and r["vorab"] == 0 and r["perEuro"] == 120 and r["capital"] == 120 * 1000

    def test_withdrawals_before_the_last_contribution_stop_the_contributions(self):
        for plan in (SHARED, FIXED):
            early = grow({**plan, "years": 37, "start": 30}, ETF)
            assert early["payYears"] == 30 and early["wait"] == 0
            assert early["capital"] == grow({**plan, "years": 30, "start": 30}, ETF)["capital"]

    def test_years_with_no_contributions_grow_the_capital(self):
        later = grow({**SHARED, "years": 20, "start": 37}, ETF)
        assert later["wait"] == 17
        assert math.isclose(later["today"], later["atStop"] * (1 + later["real"]) ** 17, rel_tol=1e-14)
        assert math.isclose(later["capital"], later["today"] * 1.02 ** 37, rel_tol=1e-14)
        fixed = grow({**FIXED, "years": 20, "start": 37}, ETF)
        assert math.isclose(fixed["capital"], fixed["atStop"] * (1 + fixed["nominal"]) ** 17, rel_tol=1e-14)
        assert math.isclose(fixed["today"], fixed["capital"] / 1.02 ** 37, rel_tol=1e-14)

    def test_the_steps_the_page_writes_out(self):
        # «Как посчитано» writes the capital as contribution × Σ_{k=0}^{N−1} (1 + i)^k, k being the months a contribution
        # has lain, and finds the sum by the geometric series' formula ((1 + i)^N − 1) ÷ i, (1 + i)^N being the growth
        # over the whole term; then the capital and where it comes from. Where contributions rise with prices all of it
        # is in today's money and the capital is brought to the euros of 2063 at the end; where they are fixed, in euros.
        def steps(plan, inst):
            r = grow(plan, inst)
            i, months = r["monthly"], 12 * r["payYears"]
            series = sum((1 + i) ** k for k in range(months))
            assert math.isclose(series, r["perEuro"], rel_tol=1e-12)                  # the Σ the text writes
            assert math.isclose(((1 + i) ** months - 1) / i, series, rel_tol=1e-12)   # the series' formula
            assert math.isclose((1 + i) ** months, r["grown"], rel_tol=1e-12)        # 12 months of i make the year
            assert math.isclose(r["invested"] * series, r["atStop"], rel_tol=1e-12)  # capital = contribution × Σ
            assert r["earlyYears"] == 0 and r["feeAll"] == inst["fee"]                # one fee on every contribution
            contract, invested = r["paid"] * months, r["invested"] * months
            counted = r["today"] if plan["contrib"] == "rise" else r["capital"]
            return (round(r["grown"], 4), round(r["perEuro"], 2), round(r["perEuro"] - months, 2),
                    round(contract), round(contract - r["ownTotal"]), round(contract - invested), round(invested),
                    round(counted - invested))
        assert steps(SHARED, ETF) == (5.1358, 1_120.20, 676.20, 444_000, 0, 0, 444_000, 676_204)
        assert steps(SHARED, FLAT_LATER) == (4.6316, 1_050.07, 606.07, 837_736, 393_736, 37_698, 800_038, 1_092_063)
        assert steps(FIXED, ETF) == (10.686, 1_810.57, 1_366.57, 444_000, 0, 0, 444_000, 1_366_572)
        assert steps(FIXED, FLAT_LATER) == (9.6369, 1_688.30, 1_244.30, 837_736, 393_736, 37_698, 800_038, 2_242_086)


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
        for plan in (SHARED, FIXED):
            r = grow(plan, REGULAR)
            i, months, first = r["monthly"], 444, 36
            early = sum((1 + i) ** k for k in range(months - first, months))
            late = sum((1 + i) ** k for k in range(months - first))
            assert math.isclose(early, r["earlyPerEuro"], rel_tol=1e-11) and math.isclose(late, r["latePerEuro"], rel_tol=1e-12)
            assert math.isclose(r["investedEarly"] * early + r["invested"] * late, r["atStop"], rel_tol=1e-12)
        # Rising with prices, in today's money: the numbers of 3.5, then 2.0807 times as many euros of 2063.
        r = grow(SHARED, REGULAR)
        assert round(r["lateGrown"], 4) == 4.0903                           # 34 years of growth
        assert (round(r["perEuro"], 2), round(r["latePerEuro"], 2), round(r["earlyPerEuro"], 2)) == (1_050.07, 893.54, 156.52)
        assert round(r["today"], 2) == 1_834_807.79 and round(r["capital"], 2) == 3_817_657.22
        # Where the capital comes from: what the fees took is each fee on its own contributions.
        reached = r["investedEarly"] * first + r["invested"] * (months - first)
        assert (round(r["paid"] * months), round(r["paid"] * months - reached), round(reached), round(r["today"] - reached)) == \
               (837_736, 50_875, 786_860, 1_047_947)
        # Fixed in euros, in euros: the first contributions weigh more.
        r = grow(FIXED, REGULAR)
        assert round(r["lateGrown"], 4) == 8.0197
        assert (round(r["perEuro"], 2), round(r["latePerEuro"], 2), round(r["earlyPerEuro"], 2)) == (1_688.30, 1_372.18, 316.12)
        assert round(r["capital"], 2) == 2_926_412.00 and round(r["today"], 2) == 1_406_465.60

    def test_one_fee_gives_the_same_capital(self):
        r = grow(SHARED, REGULAR)
        assert round(100 * r["earlyShare"], 1) == 14.9 and round(r["feeAll"], 2) == 7.39
        assert round(23.9 * 0.149 + 4.5 * 0.851, 2) == 7.39                 # as the page writes it, with rounded shares
        assert round(4.5 + 19.4 * 36 / 444, 2) == 6.07                      # the plain average over the contributions is less
        rng = random.Random(20261209)
        cases = [(SHARED, REGULAR)] + [(random_shared(rng), {**random_inst(rng), "earlyYears": rng.randint(1, 40)}) for _ in range(300)]
        for contrib in CONTRIBS:
            for plan, inst in cases:
                plan = {**plan, "contrib": contrib}
                two = grow(plan, inst)
                one = grow(plan, {**inst, "earlyYears": 0, "fee": two["feeAll"]})
                assert math.isclose(one["capital"], two["capital"], rel_tol=1e-9, abs_tol=1e-6), (plan, inst)
                assert min(inst["fee"], inst["earlyFee"]) - 1e-9 <= two["feeAll"] <= max(inst["fee"], inst["earlyFee"]) + 1e-9

    def test_it_depends_on_when_the_contributions_stop(self):
        fees = {years: round(grow({**SHARED, "years": years}, REGULAR)["feeAll"], 1) for years in (2, 3, 5, 10, 20, 30, 37)}
        assert fees == {2: 23.9, 3: 23.9, 5: 16.6, 10: 11.2, 20: 8.5, 30: 7.7, 37: 7.4}
        # Years of waiting after the last contribution change nothing, and neither do the contribution or the refund.
        ten = grow({**SHARED, "years": 10}, REGULAR)["feeAll"]
        assert ten == grow({**SHARED, "years": 10, "start": 10}, REGULAR)["feeAll"]
        assert ten == grow({**SHARED, "years": 10}, {**REGULAR, "own": 250, "refund": 30})["feeAll"]
        # A market that grows faster weighs the first contributions more.
        assert [round(grow({**SHARED, "market": m}, REGULAR)["feeAll"], 2) for m in (3, 5, 7)] == [6.73, 7.39, 8.1]
        # Fixed in euros, the first contributions are worth the most: the one fee is higher.
        assert round(grow(FIXED, REGULAR)["feeAll"], 2) == 8.13 and round(100 * grow(FIXED, REGULAR)["earlyShare"], 1) == 18.7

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
        assert 0.9997 < r["atStop"] / exact < 0.9998


# --- The tax ----------------------------------------------------------------------------------------------

class TestTheTax:
    def test_the_tariff_and_the_soli_are_the_models(self):
        system, rng = TaxSystem(), random.Random(7)
        incomes = [b + d for b in (FREE, END1, END2, END3) for d in (-1, 0, 1)] + [rng.randint(0, 400_000) for _ in range(3000)]
        for x in incomes:
            assert math.floor(tariff(x)) == income_tax(x, system), x
        for est in [SOLI_FREE - 1, SOLI_FREE, SOLI_FREE + 1] + [rng.randint(0, 150_000) for _ in range(3000)]:
            assert soli(est) == solidarity_surcharge(est, system, joint=False), est

    def test_the_law_grows_with_prices(self):
        # Pavel, 09.12.2026: «шкалу налогов (все пороги) нужно зааджастить на инфляцию». Every border and amount of the
        # law grows with prices: k times an income pays k times the tax before rounding, and the next euro the same rate.
        rng = random.Random(31)
        borders = (FREE, END1, END2, END3)
        for _ in range(3000):
            k, x = rng.choice([1.0, 1.02 ** 37, 0.6, rng.uniform(0.5, 60)]), rng.uniform(0, 400_000)
            L, t = law(k), tariff(x)
            assert math.isclose(tariff(k * x, L), k * t, rel_tol=1e-9, abs_tol=1e-6), (k, x)
            assert math.isclose(unrounded(k * x, L), k * unrounded(x), rel_tol=1e-9, abs_tol=1e-6), (k, x)
            near = min(abs(x - b) for b in borders) < 1 or abs(t - SOLI_FREE) < 1 or abs(SOLI_PHASE * (t - SOLI_FREE) - SOLI_RATE * t) < 1
            if not near:
                assert math.isclose(marginal(k * x, L), marginal(x), rel_tol=1e-9, abs_tol=1e-12), (k, x)
        # In 2063, at 2 % a year: what the page writes out.
        L = law(1.02 ** 37)
        assert [round(L[key], 2) for key in ("end1", "soliFree", "werbung", "special", "cap", "saver")] == \
               [37_034.11, 42_341.94, 212.23, 74.90, 3_953.30, 2_080.69]
        assert (round(L["a2"], 2), L["b2"], round(L["c2"], 2)) == (83.19, 2397, 2_153.24)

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
            b = base(s)                         # the premiums of the year withdrawals start
            assert b["subsidy"] == pension_subsidy(b["state"], b["premium"], system)
            if b["premium"] > 0:   # the model takes the basic part as a share of the premium
                model = private_deductible(b["premium"], b["care"], b["basis"] / b["premium"], system, subsidy=b["subsidy"])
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
        b = base(TODAY)                                     # with prices that stay, the numbers of 3.6
        assert round(b["state"], 2) == 3_274.04 and b["subsidy"] == 269   # half the premium, under 8.75 % of the pension
        assert (b["basicYear"], b["restYear"], b["cap"], b["healthYear"]) == (1_260, 2_652, 1_900, 1_900)
        assert (b["alone"]["zve"], b["alone"]["est"], b["alone"]["soli"]) == (37_250, 6_352, 0)
        assert round(b["aloneRate"] * 100, 1) == 16.2 and round(b["next"] * 100, 1) == 30.7
        # In 2063, at 2 % a year: a point is worth 88.47 €, and all that is typed in today's euros 2.0807 times as much.
        b = base(SHARED)
        assert (b["year"], round(b["k"], 4), round(b["value"], 2), round(b["state"], 2)) == (2063, 2.0807, 88.47, 6_812.25)
        assert (round(b["subsidy"], 2), round(b["basicYear"], 2), round(b["cap"], 2), round(b["healthYear"], 2)) == \
               (559.70, 2_621.66, 3_953.30, 3_953.30)
        assert (b["alone"]["zve"], b["alone"]["est"], b["alone"]["soli"]) == (77_506, 13_217, 0)
        assert round(b["aloneRate"] * 100, 1) == 16.2 and round(b["next"] * 100, 1) == 30.7   # the same shares as today

    def test_pinned_statutory_insurance(self):
        b = base({**GKV, "inflation": 0})
        assert round(b["healthYear"], 2) == 4_852.13
        assert (b["alone"]["zve"], b["alone"]["est"], b["alone"]["soli"]) == (34_298, 5_460, 0)
        assert round(b["aloneRate"] * 100, 1) == 13.9
        b = base(GKV)
        assert round(b["healthYear"], 2) == 10_095.75 and (b["alone"]["zve"], b["alone"]["est"]) == (71_364, 11_362)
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
            assert math.isclose(b["extraYear"], 12 * extra * b["k"], rel_tol=1e-15) and b["aloneIncome"] == b["stateIncome"] + b["extraYear"]
            assert b["extraTax"] == b["alone"]["total"] - b["stateAlone"]["total"] >= 0

    def test_pinned_other_income(self):
        # 800 € a month of rent after costs, with prices that stay: taxable income 37,250 → 46,850 €, 3,107 € a year of
        # tax on the rent (3.6). In 2063 euros the same shares: 77,506 → 97,481 €, 6,465 € of tax, 32.4 % of the rent.
        b = base({**RENT, "inflation": 0})
        assert (b["stateAlone"]["zve"], b["alone"]["zve"], b["alone"]["total"], b["extraTax"]) == (37_250, 46_850, 9_459, 3_107)
        b = base(RENT)
        assert (b["stateAlone"]["zve"], b["alone"]["zve"], b["alone"]["total"], b["extraTax"]) == (77_506, 97_481, 19_682, 6_465)
        assert round(b["extraTax"] / b["extraYear"] * 100, 1) == 32.4
        assert round(b["aloneRate"] * 100, 2) == 19.35 and round(b["next"] * 100, 1) == 34.0
        results = [compute(RENT, p) for p in PRESETS]
        assert [round(r["net"], 2) for r in results] == [6_023.80, 5_461.45, 5_482.80]
        assert [round(r["netToday"], 2) for r in results] == [2_895.10, 2_624.83, 2_635.09]
        assert [round(r["rate"] * 100, 1) for r in results] == [11.4, 42.8, 42.8]
        for p, r in zip(PRESETS, results):     # every instrument sits on top of the state pension and the rent
            assert r["bothIncome"] == b["aloneIncome"] + (12 * r["gross"] if p["taxMode"] == "income" else r["taxable"])
        # The fund still pays the flat rate, so the rent costs it nothing; the Nürnbergers' pensions sit higher up the
        # tariff and lose 244 € a month each in the euros of 2063, 117 € in today's money as in 3.6.
        assert not results[0]["byTariff"] and results[0]["net"] == compute(SHARED, ETF)["net"]
        assert [round(compute(SHARED, p)["net"] - r["net"]) for p, r in zip(PRESETS, results)] == [0, 244, 244]
        assert [round((compute(SHARED, p)["net"] - r["net"]) / r["prices"]) for p, r in zip(PRESETS, results)] == [0, 117, 117]
        # Five years of work and 300 € of rent stay under the basic allowance: the tariff still wins for the fund.
        small = compute({**SHARED, "work": 5, "extra": 300}, ETF)
        assert base({**SHARED, "work": 5, "extra": 300})["extraTax"] == 0 and small["byTariff"] and small["tariffTax"] == 3_915

    def test_without_the_health_deduction_it_is_the_big_pages_tax(self):
        rng = random.Random(11)
        assert ref.DEDUCTIONS == 102 + 36 and ref.RENTENWERT == SHARED["rentenwert"]
        assert ref.DEFAULTS["state"]["points"] == SHARED["points"]
        assert ref.DEFAULTS["state"]["years_before"] + ref.DEFAULTS["state"]["years_from"] == SHARED["work"]
        for _ in range(500):
            state, extra = round(rng.uniform(0, 4_000), 2), round(rng.uniform(0, 8_000), 2)
            b = base({**SHARED, "start": 0, "work": 1, "points": 1, "rentenwert": state, "mode": "gkv", "health": 0})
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
            r, saver = on_gain(b, gross, profit), law(b["k"])["saver"]       # the allowance grows with prices too
            # Above the allowance, the flat tax is the model's rate for someone above the flat rate, less the allowance.
            if r["partial"] > saver:
                assert math.isclose(r["flat"], capital_gains_rate(0.5) * r["gain"] - saver * GAIN_RATE, rel_tol=1e-9, abs_tol=1e-9)

    def test_a_fund_pays_the_lower_of_the_flat_tax_and_the_tariff(self):
        rng = random.Random(23)
        for _ in range(500):
            b = base(random_shared(rng))
            r = on_gain(b, round(rng.uniform(0, 8_000), 2), round(rng.uniform(0, 100), 2))
            assert r["taxYear"] == min(r["flat"], r["tariffTax"]) and r["byTariff"] == (r["tariffTax"] < r["flat"])
        etf = compute(SHARED, ETF)                                          # a state pension near the average
        assert not etf["byTariff"] and etf["tariffTax"] == 11_849
        small = compute({**SHARED, "work": 5}, ETF)                         # five years of work: the tariff is lower
        assert small["byTariff"] and small["tariffTax"] == 2_077 and small["taxYear"] == 2_077

    def test_small_gains_stay_untaxed(self):
        r = on_gain(base(TODAY), ALLOWANCE / 2 / 12 / 0.7 / 0.495, 49.5)    # a taxable gain of half the allowance
        assert r["taxable"] == 0 and r["taxYear"] == 0 and not r["byTariff"]
        r = on_gain(base(SHARED), 1.5 * ALLOWANCE / 12 / 0.7 / 0.495, 49.5)  # 1,500 € of today's taxable gain is 721 € of 2063's
        assert r["taxable"] == 0 and r["taxYear"] == 0

    def test_pinned_etf_tax(self):
        r = compute(SHARED, ETF)
        assert round(r["profit"], 4) == 65.3391 and round(r["yearly"], 2) == 81_577.72 and round(r["gain"], 2) == 53_302.14
        assert round(r["partial"], 2) == 37_311.50 and round(r["taxable"], 2) == 35_230.81
        assert round(r["flat"], 2) == 9_292.13 and r["both"]["zve"] == 112_737
        assert round(r["rate"] * 100, 2) == 11.39 and round(r["tax"], 2) == 774.34

    def test_a_rate_typed_in(self):
        r = compute(SHARED, {**ETF, "taxMode": "manual", "tax": 25})
        assert r["rate"] == 0.25 and math.isclose(r["tax"], r["gross"] * 0.25, rel_tol=1e-15)


def fifo_shares(r: float, deemed: float, infl: float, years: int, start: int, rate: float = 0.035, pay_years: int = 30,
                fixed: bool = False) -> list[float]:
    """The taxable share of each year's withdrawals, every month's contribution a lot, sold first in, first out: the
    analysis of 07.12.2026 that found the formula of 3.3, written apart from the page's model.

    In euros: 1 € of today's money a month (so growing with prices), or 1 € a month where `fixed`, bought at each month's
    end into a fund whose unit grows by `r` a year in euros. Each year's Vorabpauschale (§18 InvStG: `deemed` of the
    price on the first day, at most the year's rise, a twelfth less for each month before a lot was bought) adds to a
    lot's basis, since the gain at the sale is reduced by it (§19 Abs. 1 InvStG); its tax is paid from outside while
    saving and by selling units each January in retirement. Withdrawals: `rate` of the capital the payouts start with,
    raised with prices every year, sold in twelve parts.
    """
    tax = GAIN_RATE * (1 - EXEMPT)
    g, q = (1 + r) ** (1 / 12) - 1, (1 + infl) ** (1 / 12)
    lots: list[list[float]] = []            # [units, basis, year, month], oldest first
    first, price, due = 0, 1.0, 0.0

    def advance(year: int, p0: float) -> float:
        per_unit, total = min(deemed * p0, max(price - p0, 0.0)), 0.0
        for lot in lots[first:]:
            part = lot[0] * per_unit * (12 if lot[2] < year else 13 - lot[3]) / 12
            lot[1] += part
            total += part
        return total * tax                  # the tax due on it

    def sell(amount: float, net: bool = False) -> float:
        """Sell `amount` euros, or (net) enough that `amount` is left after the sale's own tax; return the gain."""
        nonlocal first
        gain = 0.0
        while amount > 1e-12 and first < len(lots):
            lot = lots[first]
            worth = lot[0] * price
            keep = 1 - max(0.0, 1 - lot[1] / worth) * tax if net else 1.0
            take = min(amount / keep, worth)
            part = take / worth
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
                euros = 1.0 if fixed else q ** (12 * (year - 1) + month)
                lots.append([euros / price, euros, year, month])
        due = advance(year, p0)
    target, shares = rate * sum(lot[0] for lot in lots[first:]) * price, []
    for year in range(start + 1, start + pay_years + 1):
        p0, gain = price, 0.0
        for month in range(12):
            price *= 1 + g
            if month == 0:
                sell(due, net=True)
            gain += sell(target / 12)
        due = advance(year, p0)
        shares.append(gain / target)
        target *= 1 + infl
    return shares


class TestTheGainShare:
    """Since 4.0 a fund's gain share is counted lot by lot, at any market and any inflation: the average over 30 years
    of withdrawals of the part of each year's sales that is gain. 3.3–3.6 had a formula fitted to this at 2 % inflation."""

    def test_it_is_the_lot_by_lot_analysis(self):
        for market in (3, 5, 7):
            for infl in (0, 2, 5):
                for years, start in ((37, 37), (20, 30)):
                    for rate in (0.03, 0.04):
                        for contrib in CONTRIBS:
                            s = {**SHARED, "market": market, "inflation": infl, "years": years, "start": start, "contrib": contrib}
                            g = gain_share(s, {**ETF, "withdrawal": 100 * rate})
                            want = fifo_shares(g["r"], g["deemed"], infl / 100, years, start, rate, fixed=contrib == "fixed")
                            assert len(g["shares"]) == len(want) == 30, s
                            for got, w in zip(g["shares"], want):
                                assert math.isclose(got, w, rel_tol=1e-10, abs_tol=1e-12), (s, rate, got, w)

    def test_pinned_example(self):
        g = gain_share(SHARED, ETF)
        assert (round(g["r"] * 100, 4), round(g["basiszins"] * 100, 3), round(g["v"] * 100, 4)) == (7.0286, 3.224, 2.2568)
        assert round(g["limit"] * 100, 2) == 67.89 and round(g["share"] * 100, 2) == 65.34
        assert (round(g["shares"][0] * 100, 1), round(g["shares"][-1] * 100, 1)) == (63.6, 66.9) and g["shares"] == sorted(g["shares"])
        # The units sold were held 37 years at first and 51 at the end: later sales take units held longer.
        assert (round(g["held"][0], 1), round(g["held"][-1], 1)) == (37.1, 51.2) and g["held"] == sorted(g["held"])
        # As written out on one unit held 37 years: (1 − 2.2568 % ÷ 7.0286 %) × (1 − 1 ÷ 1.070286^37) = 67.89 % × 91.90 %.
        assert round(1.070286 ** 37, 2) == 12.35 and round(100 * (1 - 1 / 1.070286 ** 37), 2) == 91.90
        assert round(100 * g["limit"] * (1 - (1 + g["r"]) ** -37), 2) == 62.39
        # The fund's fee and its yearly tax: 0.07 % and 3.224 % × 70 % × 70 % × 26.375 % = 0.4167 % of the capital.
        assert round(fund(SHARED, ETF)["tau"] * 100, 4) == 0.4167 and round(0.03224 * 0.7 * 0.7 * GAIN_RATE * 100, 4) == 0.4167

    def test_pinned_page_defaults(self):
        # 27 years of contributions and 10 of waiting: the units are older when sold, the share hardly moves.
        g = gain_share(DEFAULT_SHARED, DEFAULT_ETF)
        assert round(g["share"] * 100, 2) == 65.80 and (round(g["shares"][0] * 100, 1), round(g["shares"][-1] * 100, 1)) == (63.6, 67.5)
        assert (round(g["held"][0], 1), round(g["held"][-1], 1)) == (37.2, 55.8)

    def test_any_market_and_any_inflation(self):
        # Pavel, 09.12.2026: «Сделай так чтобы была верная модель при любых значениях рынка и инфляции». The more prices
        # rise, the higher the Basiszins, and the more of each year's growth is taxed in advance: less is left at the sale.
        shares = [round(100 * gain_share({**SHARED, "inflation": pi}, ETF)["share"], 2) for pi in (0, 1, 2, 3, 5, 10)]
        assert shares == [73.25, 68.88, 65.34, 62.45, 58.13, 52.27]
        # Falling prices: the Basiszins is below zero, there is no advance sum, and all the growth is taxed at the sale.
        g = gain_share({**SHARED, "inflation": -2}, ETF)
        assert g["basiszins"] < 0 and g["deemed"] == g["v"] == g["tau"] == 0 and g["limit"] == 1
        # A fund that does not grow in euros sells no dearer than it bought: no gain, and never a negative zero.
        for market, infl in ((-5, 2), (0, 0), (-3, 0), (-50, 2)):
            g = gain_share({**SHARED, "market": market, "inflation": infl}, ETF)
            assert g["r"] <= 0 and g["share"] == 0 and math.copysign(1, g["share"]) == 1, (market, infl)
        # Advance sums as large as the year's growth: the year of a sale is never taxed in advance, so a little is left.
        g = gain_share({**SHARED, "market": 0}, ETF)
        assert g["v"] == g["r"] and g["limit"] == 0 and 0 < g["share"] < 0.02
        # A capital that runs out: the average is over the years it lasts.
        g = gain_share({**SHARED, "market": 0}, {**ETF, "withdrawal": 12})
        assert len(g["shares"]) < 30


class TestTheInstruments:
    def test_pinned_example(self):
        # The defaults of 4.0: in the euros of 2063 and, under them, in today's money.
        results = [compute(SHARED, p) for p in PRESETS]
        assert [round(r["capital"], 2) for r in results] == [2_330_792.08, 3_817_657.22, 3_833_806.21]
        assert [round(r["today"], 2) for r in results] == [1_120_204.15, 1_834_807.79, 1_842_569.18]
        assert [round(r["gross"], 2) for r in results] == [6_798.14, 9_544.14, 9_584.52]
        assert [round(r["taxYear"], 2) for r in results] == [9_292.13, 46_070.02, 46_297.18]
        assert [round(r["net"], 2) for r in results] == [6_023.80, 5_704.97, 5_726.42]
        assert [round(r["netToday"], 2) for r in results] == [2_895.10, 2_741.87, 2_752.18]
        assert [r["both"]["zve"] for r in results] == [112_737, 192_036, 192_520]
        assert [round(r["rate"] * 100, 2) for r in results] == [11.39, 40.23, 40.25]

    def test_pinned_page_defaults(self):
        # Since 4.1: the state pension is 30 × 1.9 × 20 = 1,140 € of today's money, 2,372 € of 2063's, and below the basic
        # allowance once health insurance is deducted: no tax on it alone, and the next euro starts at 0 %.
        b = base(DEFAULT_SHARED)
        assert round(b["state"], 2) == 2_371.98 and round(b["state"] / b["k"], 2) == 30 * 1.9 * 20 == 1_140
        assert (b["alone"]["zve"], b["alone"]["est"], b["aloneRate"], b["next"]) == (21_329, 0, 0, 0)
        results = [compute(DEFAULT_SHARED, p) for p in DEFAULT_GROWTH]
        assert [round(r["capital"], 2) for r in results] == [1_210_413.78, 1_956_721.04, 1_975_150.57]
        assert [round(r["today"], 2) for r in results] == [581_738.10, 940_421.52, 949_278.96]
        assert [round(r["gross"], 2) for r in results] == [3_026.03, 4_891.80, 4_937.88]
        assert [round(r["tax"], 2) for r in results] == [158.67, 1_166.42, 1_180.75]
        assert [round(r["net"], 2) for r in results] == [2_867.37, 3_725.39, 3_757.13]
        assert [round(r["netToday"], 2) for r in results] == [1_378.09, 1_790.46, 1_805.72]
        assert [round(r["rate"] * 100, 2) for r in results] == [5.24, 23.84, 23.91]
        # With so small a state pension the tariff is lower than the flat tax for the fund too.
        assert results[0]["byTariff"] and round(results[1]["feeAll"], 2) == 7.87
        # Each typed rate starts at the instrument's own: the fund's flat tax on its gain share, the Nürnbergers' tariff.
        assert round(100 * gain_share(DEFAULT_SHARED, DEFAULT_ETF)["share"] * (1 - EXEMPT) * GAIN_RATE) == DEFAULT_ETF["tax"]
        assert [round(100 * r["rate"]) for r in results[1:]] == [DEFAULT_REGULAR["tax"], DEFAULT_ZUZAHLUNG["tax"]]
        # Contributions fixed in euros.
        fixed = [compute({**DEFAULT_SHARED, "contrib": "fixed"}, p) for p in DEFAULT_GROWTH]
        assert [round(r["net"], 2) for r in fixed] == [2_361.19, 3_063.16, 3_109.70]
        assert [round(r["netToday"], 2) for r in fixed] == [1_134.82, 1_472.19, 1_494.56]

    def test_with_prices_that_stay_the_nuernbergers_are_what_they_were(self):
        # At 0 % inflation every amount and the law are today's: the Nürnbergers' numbers are those of 3.6 to the cent,
        # the two cards 3.4 had included. The fund's are not: its fee is the TER alone since 4.0, its Vorabpauschale is
        # worked out at a Basiszins of 1.2 %, and its gain share is counted lot by lot.
        results = [compute(TODAY, p) for p in (REGULAR, ZUZAHLUNG, FLAT_NOW, FLAT_LATER)]
        assert [round(r["net"], 2) for r in results] == [2_741.94, 2_752.20, 2_308.55, 2_817.84]
        assert all(r["prices"] == 1 and r["net"] == r["netToday"] and r["capital"] == r["today"] for r in results)
        assert round(compute(TODAY, ETF)["net"], 2) == 3_012.22
        for p in PRESETS:                       # and the switch for contributions changes nothing
            assert math.isclose(compute({**TODAY, "contrib": "fixed"}, p)["net"], compute(TODAY, p)["net"], rel_tol=1e-12)

    def test_in_todays_money_a_pension_taxed_by_the_tariff_hardly_depends_on_inflation(self):
        # All a Nürnberger's pension and its tax depend on grows with prices, the law included: only the law's roundings
        # to whole euros are left, a few cents. The fund pays its taxes on gains in euros, inflation included: the more
        # prices rise, the less it leaves in today's money.
        etf = []
        for pi in (0, 1, 2, 3, 5, 10):
            s = {**SHARED, "inflation": pi}
            for p in (REGULAR, ZUZAHLUNG):
                assert abs(compute(s, p)["netToday"] - compute(TODAY, p)["netToday"]) < 0.1, (pi, p["key"])
            etf.append(round(compute(s, ETF)["netToday"], 2))
        assert etf == [3_012.22, 2_954.76, 2_895.10, 2_834.50, 2_713.80, 2_433.37]

    def test_contributions_fixed_in_euros(self):
        # Pavel, 08.12.2026: the same euros every month until the contributions stop, so worth less every year; a page
        # of its own then, a switch since 4.0. At the defaults 2,252 / 2,174 / 2,197 € a month in today's money.
        results = [compute(FIXED, p) for p in PRESETS]
        assert [round(r["capital"], 2) for r in results] == [1_810_572.40, 2_926_412.00, 2_962_487.30]
        assert [round(r["net"], 2) for r in results] == [4_686.29, 4_524.06, 4_571.82]
        assert [round(r["netToday"], 2) for r in results] == [2_252.28, 2_174.31, 2_197.27]
        # The capital is about 77 % of the one with contributions that rise with prices, a little less where the first
        # years pay the higher fee: fixed in euros, they are worth the most.
        for p in PRESETS:
            ratio = grow(FIXED, p)["capital"] / grow(SHARED, p)["capital"]
            assert (0.76 if p["earlyYears"] else 0.77) < ratio < (0.77 if p["earlyYears"] else 0.78), (p["key"], ratio)
        # A smaller pension pays the tariff's lower rates: the Nürnbergers about 2 points less. The fund's flat tax hardly
        # moves: only its allowance weighs a little more on a smaller withdrawal.
        for p in PRESETS:
            drop = 100 * (compute(SHARED, p)["rate"] - compute(FIXED, p)["rate"])
            assert (0.1 < drop < 0.3) if p["taxMode"] == "gain" else (1.9 < drop < 2.1), (p["key"], drop)

    def test_each_tax_is_on_top_of_the_state_pension_alone(self):
        b = base(SHARED)
        for p in PRESETS[1:]:
            r = compute(SHARED, p)
            assert r["taxYear"] == r["both"]["total"] - b["alone"]["total"]
            assert r["bothIncome"] == b["aloneIncome"] + 12 * r["gross"]


class TestTheStatePension:
    """Pavel, 14.12.2026: «Я предстваляю что она не эффективна … Но я хочу рассчитать наскольок именно пенсия неэффективна».
    The same 600 € of one's own money as on the other cards buy points instead of a capital."""

    def test_pinned_page_defaults(self):
        r = compute(DEFAULT_SHARED, DEFAULT_STATE)
        assert round(r["paid"], 2) == 1_132.08 and round(r["price"], 2) == 9_661.58 and (r["payYears"], r["wait"]) == (27, 10)
        assert round(r["points"], 4) == 37.9640 and round(r["points"] * DEFAULT_SHARED["rentenwert"], 2) == 759.28
        assert round(r["gross"], 2) == 1_579.82 and round(r["tax"], 2) == 279.17 and round(r["rate"] * 100, 2) == 17.67
        assert round(r["health"], 2) == -138.23                       # the subsidy toward the private premium grows
        assert round(r["net"], 2) == 1_438.89 and round(r["netToday"], 2) == 691.55
        # Fixed in euros, with statutory insurance, and at today's value of a point.
        assert round(compute({**DEFAULT_SHARED, "contrib": "fixed"}, DEFAULT_STATE)["netToday"], 2) == 550.41
        gkv = compute({**DEFAULT_SHARED, "mode": "gkv"}, DEFAULT_STATE)
        assert (round(gkv["health"], 2), round(gkv["net"], 2), round(gkv["netToday"], 2)) == (195.11, 1_119.30, 537.95)
        assert round(compute({**DEFAULT_SHARED, "rentenwert": 42.52}, DEFAULT_STATE)["netToday"], 2) == 1_177.45

    def test_a_point_costs_a_year_on_average_pay(self):
        # Rising with prices, every month's contribution buys the same: points = paid × months ÷ price.
        r = compute(SHARED, STATE)
        assert r["price"] == PAY * RATE / 100 and r["points"] == r["paid"] * (12 * 37) / r["price"]
        # Fixed in euros, each month's buys a month of prices less: the sum month by month.
        for s in (FIXED, {**FIXED, "inflation": -2}, {**FIXED, "years": 30}, {**FIXED, "inflation": 0}):
            r = compute(s, STATE)
            j = (1 + s["inflation"] / 100) ** (1 / 12)
            points = 0.0
            for m in range(1, 12 * r["payYears"] + 1):
                points += r["paid"] / (r["price"] * j ** m)
            assert math.isclose(r["points"], points, rel_tol=1e-9), s

    def test_the_points_join_the_state_pension(self):
        # The card's pension is what its points add to the state pension; its tax, the tax that adds.
        for s in (SHARED, DEFAULT_SHARED, GKV, RENT, {**SHARED, "work": 0}, {**GKV, "rentenwert": 80}):
            r, b = compute(s, STATE), base(s)
            more = base(s, r["points"])
            assert math.isclose(more["state"] - b["state"], r["gross"], rel_tol=1e-9), s
            assert r["taxYear"] == more["alone"]["total"] - b["alone"]["total"] and r["net"] == r["gross"] - r["tax"] - r["health"]

    def test_health_insurance_moves_with_the_pension(self):
        # Private: the subsidy grows by 8.75 % of the pension until it is half the premium.
        b, r = base(DEFAULT_SHARED), compute(DEFAULT_SHARED, DEFAULT_STATE)
        assert math.isclose(-r["health"], SUBSIDY * r["gross"], rel_tol=1e-9)
        big = compute(DEFAULT_SHARED, {**STATE, "own": 3000})
        assert math.isclose(-big["health"], b["premium"] / 2 - b["subsidy"], rel_tol=1e-12)
        assert compute(SHARED, STATE)["health"] == 0                     # half the premium already
        # Statutory: the KVdR's 12.35 % of the pension, up to its ceiling.
        g = compute({**DEFAULT_SHARED, "mode": "gkv"}, DEFAULT_STATE)
        assert math.isclose(g["health"], g["gross"] * SHARED["health"] / 100, rel_tol=1e-9)
        assert compute({**GKV, "rentenwert": 80}, STATE)["health"] == 0  # the state pension is over the ceiling

    def test_how_inefficient(self):
        # The value of a point at which the card pays as much as another, all of the page at that value: about 50 €
        # against the ETF, 62 € against the regular Nürnberger. Today's 42.52 € leaves it 9 % below the ETF.
        def even(other):
            lo, hi = 20.0, 100.0
            for _ in range(60):
                mid = (lo + hi) / 2
                s = {**DEFAULT_SHARED, "rentenwert": mid}
                lo, hi = (mid, hi) if compute(s, DEFAULT_STATE)["netToday"] < compute(s, other)["netToday"] else (lo, mid)
            return lo
        assert round(even(DEFAULT_ETF), 2) == 50.42 and round(even(DEFAULT_REGULAR), 2) == 61.93
        s = {**DEFAULT_SHARED, "rentenwert": 42.52}
        state, etf = compute(s, DEFAULT_STATE)["netToday"], compute(s, DEFAULT_ETF)["netToday"]
        assert (round(state, 2), round(etf, 2), round(100 * (1 - state / etf))) == (1_177.45, 1_299.64, 9)


# --- The page's JavaScript -----------------------------------------------------------------------------------

KS = [1.0, 1.02 ** 37, 0.6, 7.3]       # prices until withdrawals: none, the defaults, falling, high inflation


def run_js(cases: list[dict], xs: list[float], html: str = HTML) -> dict:
    model = re.search(r'<script id="model">(.*?)</script>', html, re.S).group(1)
    harness = """
const req = JSON.parse(require('fs').readFileSync(0, 'utf8')), M = MODEL, T = M.TAX;
process.stdout.write(JSON.stringify({now: M.NOW, shared: M.SHARED, planKeys: M.PLAN_KEYS, contribs: M.CONTRIBS,
  sharedKeys: M.SHARED_KEYS, sharedUses: M.SHARED_USES, keys: M.KEYS, uses: M.USES, modes: M.TAX_MODES, presets: M.PRESETS,
  blank: M.BLANK, limits: M.LIMITS, fund: M.FUND, gain: T.GAIN, subsidy: T.SUBSIDY, caps: [T.CAP, T.CAP_ALONE],
  breaks: T.BREAKS, soliStart: T.SOLI_START, soliFull: T.SOLI_FULL, healthCap: T.HEALTH_CAP,
  results: req.cases.map(c => M.compute(c.s, c.inst)), bases: req.cases.map(c => M.base(c.s)),
  shares: req.cases.map(c => (c.inst.taxMode === 'gain' ? M.gainShare(c.s, c.inst) : null)),
  curves: req.xs.map(x => T.curve(0, x)), marginals: req.xs.map(x => T.marginal(x)),
  laws: req.ks.map(k => { const L = T.at(k); return {k: L.k, same: T.at(k) === L, amounts: [L.ALLOWANCE, L.SPECIAL, L.CAP, L.CAP_ALONE,
    L.HEALTH_CAP, L.GAIN.allowance, L.SOLI.free], breaks: L.BREAKS, curves: req.xs.slice(0, 60).map(x => L.curve(0, k * x)),
    marginals: req.xs.slice(0, 60).map(x => L.marginal(k * x)), years: req.xs.slice(0, 60).map(x => L.year(k * x))}; })}));
"""
    proc = subprocess.run(["node", "-e", model + harness], input=json.dumps({"cases": cases, "xs": xs, "ks": KS}),
                          capture_output=True, text=True, check=True, timeout=120)
    return json.loads(proc.stdout)


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


@pytest.fixture(scope="module")
def js():
    rng = random.Random(20261207)
    cases = [{"s": DEFAULT_SHARED, "inst": p} for p in DEFAULT_PRESETS]
    cases += [{"s": s, "inst": p} for s in (SHARED, FIXED, TODAY, GKV, PKV_EXAMPLE) for p in PRESETS]
    cases += [{"s": s, "inst": i} for s, i in STATE_CASES]
    cases += [{"s": random_shared(rng), "inst": random_inst(rng)} for _ in range(400)]
    xs = [FREE, END1, END2, END3, 100_000.0] + [rng.uniform(0, 400_000) for _ in range(400)]
    return cases, xs, run_js(cases, xs)


def steps_at_the_borders(k: float = 1.0) -> float:
    """The statute's rounded coefficients leave the zones' formulas a few cents apart at their borders (7 cents at
    69,878 €), k times as many at k times the borders; the slope inside a zone is exact."""
    y1, z1, z2 = (END1 - FREE) / 10000, (END2 - END1) / 10000, 0.0
    return k * (abs((914.51 * y1 + 1400) * y1 - ((173.10 * z2 + 2397) * z2 + 1034.87))
                + abs((173.10 * z1 + 2397) * z1 + 1034.87 - (0.42 * END2 - 11135.63))
                + abs(0.42 * END3 - 11135.63 - (0.45 * END3 - 19470.38)))


@needs_node
class TestTheJavaScriptModel:
    def test_same_numbers_as_the_mirror(self, js):
        cases, _, out = js
        for case, got, got_base, got_share in zip(cases, out["results"], out["bases"], out["shares"]):
            same(got, compute(case["s"], case["inst"]), case)
            same(got_base, base(case["s"]), case)
            if case["inst"]["taxMode"] == "gain":
                same(got_share, gain_share(case["s"], case["inst"]), case)

    def test_pinned_defaults(self, js):
        page, results = js[2]["results"][:4], js[2]["results"][4:10]                # the page's defaults, the example
        assert [round(r["capital"], 2) for r in page[:3]] == [1_210_413.78, 1_956_721.04, 1_975_150.57]
        assert [round(r["net"], 2) for r in page] == [2_867.37, 3_725.39, 3_757.13, 1_438.89]
        assert [round(r["netToday"], 2) for r in page] == [1_378.09, 1_790.46, 1_805.72, 691.55]
        assert round(page[3]["points"], 4) == 37.9640 and round(page[3]["health"], 2) == -138.23
        assert [round(r["capital"], 2) for r in results[:3]] == [2_330_792.08, 3_817_657.22, 3_833_806.21]
        assert [round(r["net"], 2) for r in results[:3]] == [6_023.80, 5_704.97, 5_726.42]
        assert [round(r["netToday"], 2) for r in results[:3]] == [2_895.10, 2_741.87, 2_752.18]
        assert [round(r["netToday"], 2) for r in results[3:]] == [2_252.28, 2_174.31, 2_197.27]   # fixed in euros
        assert round(results[1]["feeAll"], 2) == 7.39 and round(results[4]["feeAll"], 2) == 8.13

    def test_the_defaults_are_the_four_instruments(self, js):
        out = js[2]
        assert out["now"] == YEAR_NOW and out["shared"] == DEFAULT_SHARED and out["planKeys"] == PLAN_KEYS and out["contribs"] == CONTRIBS
        assert out["sharedKeys"] == SHARED_KEYS and out["sharedUses"] == SHARED_USES
        assert out["keys"] == KEYS and out["uses"] == USES and out["modes"] == list(USES)
        assert out["presets"] == DEFAULT_PRESETS and out["blank"] == DEFAULT_BLANK and out["fund"] == FUND
        assert out["gain"] == {"rate": GAIN_RATE, "exempt": EXEMPT, "allowance": ALLOWANCE}
        assert out["subsidy"] == SUBSIDY and out["caps"] == [CAP, CAP_ALONE] and out["healthCap"] == HEALTH_CAP

    def test_limits_keep_the_formula_defined(self, js):
        limits = js[2]["limits"]
        assert set(limits) == {*SHARED_KEYS, *KEYS}
        assert limits["refund"][1] < 100                    # X ÷ (1 − r)
        assert limits["market"][0] - limits["yearlyFee"][1] > -100   # (1 + g)^(1/12)
        assert limits["inflation"][:2] == [-20, 50]          # (1 + inflation)^n, and the market's growth in euros
        assert (1 + limits["market"][0] / 100 - limits["yearlyFee"][1] / 100) * (1 + limits["inflation"][0] / 100) > 0
        assert all(limits[k][2] for k in ("years", "start", "work", "earlyYears"))   # whole years
        assert limits["earlyYears"] == limits["years"] and limits["earlyFee"] == limits["fee"]
        assert limits["basis"] == limits["premium"]         # and the page keeps the basic part within the premium
        assert limits["tax"][:2] == [0, 100]
        assert limits["contribRate"][0] > 0                 # a point's price, divided by

    def test_the_area_under_the_line_is_the_tax(self, js):
        steps = steps_at_the_borders()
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

    def test_the_law_of_the_year_withdrawals_start(self, js):
        # The law of 2026 with every amount k times: the mirror's law(k), its tax, its line and the area under it.
        _, xs, out = js
        for k, got in zip(KS, out["laws"]):
            L = law(k)
            assert got["k"] == k and got["same"]                         # asked again, the same law
            assert got["amounts"] == [L["werbung"], L["special"], L["cap"], L["capAlone"], L["healthCap"], L["saver"], L["soliFree"]]
            assert all(math.isclose(b, k * a, rel_tol=1e-9) for a, b in zip(out["breaks"], got["breaks"])), k
            for x, pts, m, year in zip(xs, got["curves"], got["marginals"], got["years"]):
                assert year == {**year_tax(k * x, L), "zone": year["zone"]} and year["zone"] == zone(math.floor(k * x), L), (k, x)
                assert math.isclose(m, marginal(k * x, L), rel_tol=1e-12, abs_tol=1e-15), (k, x)
                area = 0.0
                for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                    area += (x1 - x0) * (y0 + y1) / 2
                assert abs(area - unrounded(k * x, L)) <= steps_at_the_borders(k) * (1 + SOLI_PHASE) + 1e-6, (k, x)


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
    scenario("example", PRESETS),           # the defaults of 4.0, which the texts below are pinned on
    {"name": "defaults", "s": DEFAULT_SHARED, "insts": [without_key(i) for i in DEFAULT_PRESETS]},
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
    scenario("other income", PRESETS, extra=800, inflation=0),
    scenario("other income, prices rise", [ETF, NOW], extra=800),
    scenario("other income, statutory insurance", [NOW], mode="gkv", extra=800),
    scenario("other income, the tariff wins for the ETF", [ETF, NOW], work=5, extra=300),
    scenario("other income, no state pension", [ETF, NOW], work=0, extra=800),
    scenario("other income under the deductions", [NOW], work=1, points=1, extra=50),
    # The euros of the payout year (4.0): contributions fixed in euros, with years of waiting, prices that stay, fall
    # or rise fast, and the fund's Vorabpauschale in each of its branches.
    scenario("contributions fixed in euros", PRESETS, contrib="fixed"),
    scenario("fixed in euros, withdrawals start later", [ETF, NOW], contrib="fixed", years=30, start=37),
    scenario("fixed in euros, a loss in euros", [ETF], contrib="fixed", market=-5),
    scenario("prices that stay", PRESETS, inflation=0),
    scenario("prices that stay, fixed in euros", [ETF, NOW], inflation=0, contrib="fixed"),
    scenario("falling prices", [ETF, NOW], inflation=-2),
    scenario("falling prices, fixed in euros", [ETF], inflation=-2, contrib="fixed"),
    scenario("high inflation", [ETF, NOW], inflation=10),
    scenario("the advance sums capped by the growth", [ETF], market=0.25),
    # A state pension card (4.4), as in STATE_CASES: the words of each branch.
    scenario("state pension card", [STATE], work=30, points=1.9, rentenwert=20),
    scenario("state pension card, the subsidy reaches half the premium", [{**STATE, "own": 3000}], work=30, points=1.9, rentenwert=20),
    scenario("state pension card, the subsidy at half the premium", [STATE]),
    scenario("state pension card, the deduction stays", [STATE], premium=1500, basis=200, care=20),
    scenario("state pension card, statutory insurance", [STATE], mode="gkv", work=30, points=1.9, rentenwert=20),
    scenario("state pension card, reaching the ceiling", [STATE], mode="gkv"),
    scenario("state pension card, over the ceiling", [STATE], mode="gkv", rentenwert=80),
    scenario("state pension card, no KVdR", [STATE], mode="gkv", health=0),
    scenario("state pension card, fixed in euros", [STATE], contrib="fixed"),
    scenario("state pension card, fixed in euros, falling prices", [STATE], contrib="fixed", inflation=-2),
    scenario("state pension card, prices that stay", [STATE, {**STATE, "refund": 0}], inflation=0, contrib="fixed"),
    scenario("state pension card, no contributions", [STATE, {**STATE, "own": 0}], years=0, start=0),
    scenario("state pension card, no state pension", [STATE], work=0),
    scenario("state pension card, other income", [STATE], extra=800),
    scenario("state pension card, under the deductions", [{**STATE, "own": 20}], work=1, points=1),
    scenario("state pension card, the top zone", [{**STATE, "own": 10_000}], work=70, points=3, rentenwert=200),
]
NUMBERS = [0, 1234.5, -5, 0.004, -0.4, 51944, 1.925, 42.52, 1_000_000.125, 26.375, 12.5]
TYPED = ["1,925", "1.925", "51 944", "51.944", "51,944", "51.944,5", "51,944.5", "−5", "-5", "", "abc", "1.2.3", ",5",
         "3.5", "3,5", "0.500", "1,000", "10.000"]
# A point or comma that groups thousands where the language groups with it; otherwise the decimal separator.
READ = {"ru": [1.925, 1.925, 51944, 51.944, 51.944, 51944.5, 51944.5, -5, -5, None, None, None, 0.5, 3.5, 3.5, 0.5, 1, 10],
        "en": [1925, 1.925, 51944, 51.944, 51944, 51944.5, 51944.5, -5, -5, None, None, None, 0.5, 3.5, 3.5, 0.5, 1000, 10],
        "de": [1.925, 1925, 51944, 51944, 51.944, 51944.5, 51944.5, -5, -5, None, None, None, 0.5, 3.5, 3.5, 0.5, 1, 10000]}

TEXT_HARNESS = r"""
const req = JSON.parse(require('fs').readFileSync(0, 'utf8')), M = MODEL;
const shape = v => (typeof v === 'function' ? 'function' : Array.isArray(v) ? v.map(shape)
  : v && typeof v === 'object' ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, shape(x)])) : typeof v);
const strings = v => (typeof v === 'string' ? v : Array.isArray(v) ? v.map(strings)
  : v && typeof v === 'object' ? Object.fromEntries(Object.entries(v).filter(([, x]) => typeof x !== 'function').map(([k, x]) => [k, strings(x)])) : null);
const num = x => (Number.isFinite(x) ? x : null);
const out = {};
for (const code of Object.keys(TEXT)) {
  const E = EXPLAIN(code), t = TEXT[code], K = t.num, rendered = [];
  for (const sc of req.scenarios) {
    const s = sc.s, b = M.base(s), rs = sc.insts.map(inst => M.compute(s, inst)), max = Math.max(0, ...rs.map(r => r.net));
    const one = {name: sc.name, plan: E.planNote(s, true), head: E.resultHead(s, true), scale: E.scaleHtml(s), state: E.stateLine(b),
                 result: E.sharedResult(s, b, true), how: E.sharedHow(s, b), insts: []};
    sc.insts.forEach((inst, i) => {
      const r = rs[i], it = {id: i + 1, name: '', v: Object.fromEntries(Object.entries(inst).map(([k, x]) => [k, typeof x === 'number' ? K.inStr(x) : x]))};
      const x = {card: E.instHtml(it, true, true), sum: E.sumHtml(s, inst, r, b), how: E.instHow(s, b, inst, r), bar: E.barHtml(it, inst, r, max, b), chart: ''};
      const income = (inst.taxMode === 'income' || inst.taxMode === 'state') && r.yearly > 0, gain = inst.taxMode === 'gain' && r.byTariff;
      if (income || gain) {
        const parts = {s: b.stateAlone.zve, a: b.alone.zve, stateTotal: b.stateAlone.total, extraTax: b.extraTax, k: b.k, year: b.year};
        const d = income ? {kind: 'income', ...parts, b: r.both.zve, rate: r.rate, taxYear: r.taxYear}
          : {kind: 'gain', ...parts, b: r.both.zve, rate: r.tariffTax / r.taxable, flat: M.TAX.GAIN.rate, tariffTax: r.tariffTax, flatTax: r.flat};
        x.chart = [E.chart.legend(d, d.b > d.a, gain), E.chart.aria(d, d.b > d.a, gain), E.chart.average(d.rate), E.chart.axis(b.year),
                   ...[[0, 'state'], [d.s / 2, 'state'], [(d.s + d.a) / 2, 'extra'], [(d.a + d.b) / 2, gain ? 'gain' : 'pension'],
                       [d.b + 5000, '']].map(([v, p]) => E.chart.tip(v, p, b.k))].join('\n');
      }
      one.insts.push(x);
    });
    rendered.push(one);
  }
  const bad = [E.planNote(M.SHARED, false), E.resultHead(M.SHARED, false), E.sharedResult(M.SHARED, null, false),
               E.sharedResult(M.SHARED, null, true), E.sharedResult({...M.SHARED, mode: 'gkv'}, null, true), E.stateLine(null),
               E.instNote(true), E.instNote(false), E.barHtml({id: 1, name: '', v: {}}, {}, null, 1, null),
               E.chart.aria({a: 30000, b: 30000}, false, false)];
  out[code] = {shape: shape(t), strings: strings(t), rendered, bad, scale: E.scaleHtml(null),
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
        yield from (one["plan"], one["head"], one["scale"], one["state"], one["result"], one["how"])
        for inst in one["insts"]:
            yield from inst.values()


def pct(code: str, x: float) -> str:
    """A percentage as the fixed texts write it."""
    return f"{x:g}%" if code == "en" else f"{x:g}".replace(".", ",") + "&nbsp;%"


METHOD = {
    "ru": ["X ÷ (1 − r) × (1 − f)", "<code>(1 + инфляция)^n</code>", "<code>(1 + инфляция)^(годы до выплат)</code>",
           "<code>(1 + рост) × (1 + инфляция) − 1</code>", "<code>g = рост − комиссия</code>",
           "<code>G = (1 + g) × (1 + инфляция) − 1</code>", "<code>i = (1 + годовой рост)^(1/12) − 1</code>",
           "<code>V × ((1 + i)^(12n) − 1) ÷ i</code>", "<code>капитал × изъятие ÷ 12</code>",
           "<code>налог(гос.\u00a0пенсия + другой доход + эта пенсия) − налог(гос.\u00a0пенсия + другой доход)</code>",
           "<code>(изъятие × доля прибыли × 70&nbsp;% − 1&nbsp;000&nbsp;€) × 26,375&nbsp;%</code>", "<code>налог = пенсия × ставка</code>",
           "<code>цена балла = средняя зарплата × ставка взноса</code>", "<code>взнос ÷ цена балла</code>",
           "<code>баллы × стоимость балла</code>"],
    "en": ["X ÷ (1 − r) × (1 − f)", "<code>(1 + inflation)^n</code>", "<code>(1 + inflation)^(years until payouts)</code>",
           "<code>(1 + growth) × (1 + inflation) − 1</code>", "<code>g = growth − fee</code>",
           "<code>G = (1 + g) × (1 + inflation) − 1</code>", "<code>i = (1 + yearly growth)^(1/12) − 1</code>",
           "<code>V × ((1 + i)^(12n) − 1) ÷ i</code>", "<code>capital × withdrawal ÷ 12</code>",
           "<code>tax(state pension + other income + this pension) − tax(state pension + other income)</code>",
           "<code>(withdrawal × gain share × 70% − €1,000) × 26.375%</code>", "<code>tax = pension × rate</code>",
           "<code>price of a point = average pay × contribution rate</code>", "<code>contribution ÷ price of a point</code>",
           "<code>points × value of a point</code>"],
    "de": ["X ÷ (1 − r) × (1 − f)", "<code>(1 + Inflation)^n</code>", "<code>(1 + Inflation)^(Jahre bis zur Auszahlung)</code>",
           "<code>(1 + Rendite) × (1 + Inflation) − 1</code>", "<code>g = Rendite − Kosten</code>",
           "<code>G = (1 + g) × (1 + Inflation) − 1</code>", "<code>i = (1 + Jahreswachstum)^(1/12) − 1</code>",
           "<code>V × ((1 + i)^(12n) − 1) ÷ i</code>", "<code>Kapital × Entnahme ÷ 12</code>",
           "<code>Steuer(gesetzliche Rente + weitere Einkünfte + diese Rente) − Steuer(gesetzliche Rente + weitere Einkünfte)</code>",
           "<code>(Entnahme × Gewinnanteil × 70&nbsp;% − 1.000&nbsp;€) × 26,375&nbsp;%</code>", "<code>Steuer = Rente × Steuersatz</code>",
           "<code>Preis eines Entgeltpunkts = Durchschnittsentgelt × Beitragssatz</code>",
           "<code>Beitrag ÷ Preis eines Entgeltpunkts</code>", "<code>Entgeltpunkte × Rentenwert</code>"],
}
DEFAULTS = {   # what the section on the defaults must name, each language's way
    "ru": ["В каждое вложение — 600&nbsp;€ своих денег в месяц, 27&nbsp;лет", "последние 10&nbsp;лет капитал только растёт",
           "30&nbsp;лет по 1,9 балла", "Стоимость балла взята с запасом: 20&nbsp;€ в месяц вместо нынешних 42,52&nbsp;€", "20&nbsp;350&nbsp;€", "26,375&nbsp;%", "30&nbsp;%",
           "1&nbsp;000&nbsp;€", "638&nbsp;€", "349&nbsp;€", "57&nbsp;€", "15,7&nbsp;%", "638 × 84,3&nbsp;% ≈ 538&nbsp;€",
           "349 ÷ 1,1 ≈ 317&nbsp;€", "Это полные взносы, вместе 695&nbsp;€ в месяц",
           "возврат за год без счетов (Pauschalerstattung) из них не вычтен",
           "Изъятие 3&nbsp;% в год", "при этих числах 65,80&nbsp;%", "Выплата 3&nbsp;% капитала в год",
           "Налог — как с пенсии, по шкале вместе с гос.\u00a0пенсией",
           "Другого дохода на пенсии нет.", "1,05 × 1,02 − 1 = 7,1&nbsp;%", "1,02<sup>37</sup> ≈ 2,08", "Комиссия фонда 0,07&nbsp;%",
           "1,012 × 1,02 − 1 ≈ 3,2&nbsp;%", "3,224&nbsp;% × 70&nbsp;% × 70&nbsp;% × 26,375&nbsp;% ≈ 0,42&nbsp;% капитала в год",
           "дальше она растёт вместе с ценами", "Взносы ПКВ растут вместе с ценами.",
           "Пороги шкалы и все суммы в законе растут вместе с ценами", "Взносы растут вместе с ценами.",
           "Страница берёт круглые 3&nbsp;%", "600 ÷ (1 − 47&nbsp;%) = 1&nbsp;132,08&nbsp;€ взноса в месяц",
           "средняя зарплата 51&nbsp;944&nbsp;€", "Altersvorsorgeaufwendungen", "Erwerbsminderungsrente"],
    "en": ["€600 of your own money a month into each investment, for 27 years", "payouts start in 37 years",
           "30 years at 1.9 points each", "A point is taken at a cautious €20 a month instead of today’s €42.52", "€20,350", "26.375%", "30%", "€1,000", "€638", "€349", "€57",
           "15.7%", "638 × 84.3% ≈ €538", "349 ÷ 1.1 ≈ €317", "€695", "Pauschalerstattung", "Withdrawals of 3% a year", "65.80% with these numbers", "A payout of 3% of capital a year",
           "No other income in retirement.", "1.05 × 1.02 − 1 = 7.1%", "1.02<sup>37</sup> ≈ 2.08", "A fund fee of 0.07%",
           "1.012 × 1.02 − 1 ≈ 3.2%", "3.224% × 70% × 70% × 26.375% ≈ 0.42% of capital a year",
           "and rises with prices after that", "The PKV premiums rise with prices.",
           "The thresholds and every amount in the tax law rise with prices", "Contributions rise with prices.",
           "The page uses a round 3%", "600 ÷ (1 − 47%) = €1,132.08 of contributions a month", "average pay of €51,944",
           "Altersvorsorgeaufwendungen", "Erwerbsminderungsrente"],
    "de": ["In jede Anlage fließen 600&nbsp;€ eigenes Geld im Monat, 27 Jahre lang", "die Auszahlung beginnt in 37 Jahren",
           "30 Jahre mit je 1,9 Entgeltpunkten", "Der Rentenwert ist vorsichtig angesetzt: 20&nbsp;€ im Monat je Entgeltpunkt statt der aktuellen 42,52&nbsp;€", "20.350&nbsp;€", "26,375&nbsp;%", "30&nbsp;%",
           "1.000&nbsp;€", "638&nbsp;€", "349&nbsp;€", "57&nbsp;€", "15,7&nbsp;%", "638 × 84,3&nbsp;% ≈ 538&nbsp;€",
           "349 ÷ 1,1 ≈ 317&nbsp;€", "695&nbsp;€", "Pauschalerstattung", "Entnahme 3&nbsp;% im Jahr", "mit diesen Zahlen 65,80&nbsp;%",
           "Auszahlung 3&nbsp;% des Kapitals im Jahr",
           "Keine weiteren Einkünfte im Ruhestand.", "1,05 × 1,02 − 1 = 7,1&nbsp;%", "1,02<sup>37</sup> ≈ 2,08",
           "Fondskosten (TER) 0,07&nbsp;%", "1,012 × 1,02 − 1 ≈ 3,2&nbsp;%",
           "3,224&nbsp;% × 70&nbsp;% × 70&nbsp;% × 26,375&nbsp;% ≈ 0,42&nbsp;% des Kapitals im Jahr",
           "danach steigt er mit den Preisen", "Die PKV-Beiträge steigen mit den Preisen.",
           "Die Tarifgrenzen und alle Beträge im Steuerrecht steigen mit den Preisen", "Die Beiträge steigen mit den Preisen.",
           "Die Seite rechnet mit runden 3&nbsp;%", "600 ÷ (1 − 47&nbsp;%) = 1.132,08&nbsp;€ Beitrag im Monat",
           "Durchschnittsentgelt 51.944&nbsp;€", "Altersvorsorgeaufwendungen", "Erwerbsminderung"],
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
            for want in [*DEFAULTS[code], pct(code, SHARED["market"]), pct(code, SHARED["inflation"]), pct(code, SHARED["health"]),
                         pct(code, round(SUBSIDY * 100, 2))]:
                assert want in text, (code, want)
            for p in DEFAULT_PRESETS:
                for k in ["refund", "fee", "earlyFee", "yearlyFee", "withdrawal", "contribRate"]:
                    if p[k]:
                        assert pct(code, p[k]) in text, (code, p["key"], k)

    def test_the_defaults_add_up(self):
        # The fund's fee is its TER since 4.0; the tax on its Vorabpauschale is worked out, 0.42 % of the capital a year at
        # 2 % inflation, where 3.6 folded it into a fee of 0.48 %.
        assert ETF["yearlyFee"] == 0.07 and round(0.07 + 3.2 * 0.7 * 0.7 * 0.26375, 2) == 0.48
        assert round((1.012 * 1.02 - 1) * 100, 3) == 3.224 and round(100 * fund(SHARED, ETF)["tau"], 2) == 0.42
        assert round(1.02 ** 37, 2) == 2.08 and round((1.05 * 1.02 - 1) * 100, 1) == 7.1
        assert round(4.5 + 19.4, 1) == REGULAR["earlyFee"] and REGULAR["fee"] == 4.5   # 4.5 % and the A+V while they last
        assert round(14.6 / 2 + 2.9 / 2 + 3.6, 2) == SHARED["health"]    # the split the text gives
        assert round(14.6 / 2 + 2.9 / 2, 2) == round(SUBSIDY * 100, 2)
        # A rate typed in starts at the instrument's own: the ETF's flat tax on its gain share, the Nürnbergers' tariff.
        assert round(100 * gain_share(DEFAULT_SHARED, DEFAULT_ETF)["share"] * (1 - EXEMPT) * GAIN_RATE) == DEFAULT_ETF["tax"]
        assert round(100 * compute(DEFAULT_SHARED, DEFAULT_REGULAR)["rate"]) == DEFAULT_REGULAR["tax"]
        # The plan: payouts 10 years after the last contribution; the state pension 1,140 € a month in today's money.
        assert DEFAULT_SHARED["start"] - DEFAULT_SHARED["years"] == 10 and round(30 * 1.9 * 20, 2) == 1_140
        # The state pension card: 600 € and the refund make 1,132.08 € of contributions; a point costs 9,661.58 €.
        assert round(600 / (1 - 0.47), 2) == 1_132.08 and round(PAY * RATE / 100, 2) == 9_661.58

    def test_the_gain_share_is_worked_out_in_five_parts(self, page):
        # Pavel, 07.12.2026: «Вообще не понятно откуда это берется … Либо надо разжевать сильнее, либо дать ссылку на
        # объяснение». Both: five parts on one unit bought for 1 €, and a link to them from «Как считаем». Since 4.0 the
        # last part is the count lot by lot, with the share of every year of payouts in a table.
        assert round(1.070286 ** 37, 2) == 12.35 and round(100 * (1 - 1 / 12.35), 2) == 91.90
        assert round(100 * 0.022568 / 0.070286, 2) == 32.11 and round(67.89 * 0.919, 2) == 62.39
        numbers = {
            "ru": ["В среднем за 30 лет выплат прибыль — <b>65,34 %</b> изъятия", "лежали в среднем 37,1 года, в последний, 30-й, — 51,2 года",
                   "<i>r</i> = 7,0286 % в год (шаг 3)", "1,070286<sup>37</sup> = 12,35 €", "1 − 1 ÷ 12,35 = 91,90 %",
                   "<i>v</i> = 2,2568 % цены пая на начало года (шаг 2)", "2,2568 % ÷ 7,0286 % = 32,11 %", "1 − 32,11 % = 67,89 %",
                   "67,89 % × 91,90 % = 62,39 %", "В среднем — <b>65,34 %</b>."],
            "en": ["Averaged over 30 years of withdrawals, <b>65.34%</b> of each withdrawal is gain",
                   "held for 37.1 years on average, in the last, year 30, for 51.2 years", "<i>r</i> = 7.0286% a year (step 3)",
                   "1.070286<sup>37</sup> = €12.35", "1 − 1 ÷ 12.35 = 91.90%",
                   "<i>v</i> = 2.2568% of the unit’s price at the start of the year (step 2)", "2.2568% ÷ 7.0286% = 32.11%",
                   "1 − 32.11% = 67.89%", "67.89% × 91.90% = 62.39%", "On average, <b>65.34%</b>."],
            "de": ["Im Durchschnitt über 30 Jahre Entnahme sind <b>65,34 %</b> jeder Entnahme Gewinn",
                   "im Durchschnitt 37,1 Jahre gehalten, im letzten, dem 30. Jahr, 51,2 Jahre", "<i>r</i> = 7,0286 % im Jahr (Schritt 3)",
                   "1,070286<sup>37</sup> = 12,35 €", "1 − 1 ÷ 12,35 = 91,90 %", "<i>v</i> = 2,2568 % des Preises zu Jahresbeginn (Schritt 2)",
                   "2,2568 % ÷ 7,0286 % = 32,11 %", "1 − 32,11 % = 67,89 %", "67,89 % × 91,90 % = 62,39 %", "Im Durchschnitt: <b>65,34 %</b>."],
        }
        titles = {"ru": ["Какие паи продаются.", "Сколько в цене пая — рост.", "Часть роста уже обложена.", "Вместе.", "Точный счёт."],
                  "en": ["Which units are sold.", "How much of a unit’s price is growth.", "Part of the growth has already been taxed.",
                         "Together.", "The exact calculation."],
                  "de": ["Welche Fondsanteile verkauft werden.", "Wie viel vom Preis Wachstum ist.",
                         "Ein Teil des Wachstums ist schon versteuert.", "Zusammen.", "Die genaue Rechnung."]}
        shares = [f"{100 * x:.1f}" for x in gain_share(SHARED, ETF)["shares"]]
        for code in LANGS:
            how = page[code]["rendered"][0]["insts"][0]["how"]          # the defaults' ETF
            part = how.split('<h3 class="sh">')[1].split("<h3>")[0].replace("\u00a0", " ")
            step = re.search(r"<p><b>(\d+)\.</b> ", part).group(1)
            items = re.findall(r"<li>(.*?)</li>", part.split('<ol class="steps">')[1].split("</ol>")[0], re.S)
            assert [re.match(r"<b>(\d+\.\d)\.</b> <b>(.*?)</b>", x).groups() for x in items] == \
                   [(f"{step}.{n}", title) for n, title in enumerate(titles[code], 1)], code
            assert ["<math" in x for x in items] == [False, False, False, True, False], code   # the formula comes in part 4
            assert ["<table" in x for x in items] == [False, False, False, False, True], code  # every year's share in part 5
            cells = re.findall(r"<td>([^<]*)</td>", items[4])          # three columns of years, row by row
            table = sorted((int(y), v.replace(",", ".").replace(" %", "").replace("%", "")) for y, v in zip(cells[::2], cells[1::2]))
            assert table == list(zip(range(1, 31), shares)), code
            for x in numbers[code]:
                assert x in part, (code, x)
        # What 3.3–3.6 said and is no longer so: a formula fitted with 10 years more, and what was not so even then.
        for gone in ["выросли сильнее всех", "стоят дороже всех", "have grown the most", "worth the most", "am stärksten gewachsen",
                     "am meisten wert", "подробно — в «Как посчитано» у ETF", "the details are in the ETF’s", "im Rechenweg des ETF",
                     "Почему +10", "Why +10", "Warum +10", "не выведено, а подобрано", "not derived but fitted", "годы до выплат + 10",
                     "the years until payouts plus 10", "den Jahren bis zur Auszahlung plus 10", "2,5 пункта", "2.5 percentage points"]:
            assert gone not in HTML, gone

    def test_how_we_calculate_links_to_the_parts(self, page):
        links = {"ru": "Как это считается — по шагам", "en": "How this is worked out, step by step",
                 "de": "Wie das gerechnet wird, Schritt für Schritt"}
        fifo = {"ru": "изъятия продают самые старые паи (§&nbsp;20 Abs.&nbsp;4 Satz&nbsp;7 EStG)",
                "en": "withdrawals sell the oldest units first (§&nbsp;20 Abs.&nbsp;4 Satz&nbsp;7 EStG)",
                "de": "Entnahmen verkaufen die ältesten Fondsanteile zuerst (§&nbsp;20 Abs.&nbsp;4 Satz&nbsp;7 EStG)"}
        for code in LANGS:
            method = page[code]["strings"]["method"]
            assert method.count("data-share") == 2 and fifo[code] in method, code
            assert f'<span data-share-ref> <button type="button" class="lnk" data-share>{links[code]}</button>.</span>' in method, code
        assert '<ol id="ml" data-t="method"></ol>' in HTML
        ui = script("ui")
        assert "$('#ml').addEventListener('click', e => {" in ui
        assert "const it = S.list.find(x => x.v.taxMode === 'gain'), art = it && listEl.querySelector(`.inst[data-id=\"${it.id}\"]`);" in ui
        assert "if (art) reveal(art, art.querySelector('.hw .sh'));" in ui and "if (art) reveal(art);" in ui
        assert "if (at) { at.tabIndex = -1; at.focus({preventScroll: true}); }" in ui     # the keyboard follows the view
        # With no fund taxed on its gain there is nothing to open, so the link goes.
        assert "for (const el of document.querySelectorAll('[data-share-ref]')) el.hidden = !gain;" in ui

    def test_the_payouts_are_the_dynamic_forms_value(self, page):
        # Pavel, 10.12.2026: «Да, поставь», to «Поставить на странице пару для динамической формы — ETF 3,2 % и Нюрнбергер
        # 3,2 %?», then «Поменяй дефолт на 3% вместо 3.2% для всех инструментов на страницу». The dynamic form starts from the
        # base: the insurer's 39.84 € a month per 10,000 € of 2024–2026 (INSURER_SINCE_12_2024 in test_ruerup.py) less the
        # cuttable Zusatzrente of 1.87 %. It rises every year by the declared total interest less 0.25 %, each rise
        # guaranteed: 2.95 % at the 3.2 % of 2025–2026. A level payout of the same value (67, Gompertz 91/9, 2 % prices, 3 %
        # discount) is 3.24 % at 3.2 %, 3.09 % at the 2015–2026 average of 2.8 % and 2.94 % at 2.35 %, the lowest of those
        # years, declared for 2020–2023 (the insurer's total interest for pensions in payment, by its annual reports). The
        # page takes the round 3 % between the two, and the ETF withdraws the same. The chance that an ETF at 3 % runs out
        # while its owner lives, 4.3 % at a swing of 17 % a year, is a Monte Carlo of
        # data/ruerp/withdrawal_rate_2026-12-09/dynamic.py.
        assert round(39.84 * 12 / 100, 2) == 4.78 and round(4.78 - 1.87, 2) == 2.91 and round(3.2 - 0.25, 2) == 2.95
        start = (39.84 - 10_000 * 0.0187 / 12) * 12 / 10_000
        level = {d: indexed_equivalent(start, age=67, yearly_inflation_rate=0.02, yearly_discount_rate=0.03, yearly_increase_rate=d - 0.0025)
                 for d in (0.032, 0.028, 0.0235)}
        assert round(100 * start, 2) == 2.91 and [round(100 * v, 2) for v in level.values()] == [3.24, 3.09, 2.94]
        declared = {2015: 3.60, 2016: 3.10, 2017: 2.85, 2018: 2.60, 2019: 2.60, 2020: 2.35, 2021: 2.35, 2022: 2.35, 2023: 2.35,
                    2024: 3.00, 2025: 3.20, 2026: 3.20}
        assert round(sum(declared.values()) / len(declared), 1) == 2.8 and min(declared.values()) == 2.35
        assert level[0.0235] < 0.03 < level[0.028]
        assert 3 == DEFAULT_ETF["withdrawal"] == DEFAULT_REGULAR["withdrawal"] == DEFAULT_ZUZAHLUNG["withdrawal"] == DEFAULT_BLANK["withdrawal"]
        assert round(100 * (1.0295 / 1.02 - 1), 1) == 0.9          # how much faster than prices it rises
        for code, words in {"ru": ["<b>Выплата — 3&nbsp;% и у ETF, и у Нюрнбергера.</b>", "в динамической форме: в ней пенсия не снижается никогда",
                                   "39,84 × 12 ÷ 10&nbsp;000 = 4,78&nbsp;% в год", "4,78 − 1,87 = 2,91&nbsp;%",
                                   "это 2,95&nbsp;% в год, примерно на 0,9&nbsp;% быстрее цен",
                                   "около 21&nbsp;года. Эта стоимость зависит от объявленной доходности: при нынешних 3,2&nbsp;% — 3,24&nbsp;%",
                                   "при средних за 2015–2026 годы 2,8&nbsp;% — 3,09&nbsp;%", "при самых низких за эти годы 2,35&nbsp;% (2020–2023) — 2,94&nbsp;%",
                                   "Страница берёт круглые 3&nbsp;%. ETF изымает те же 3&nbsp;%", "примерно в 4 случаях из 100",
                                   "с 1,70 до 0,41&nbsp;% капитала в год"],
                            "en": ["<b>Payout: 3% for the ETF and the Nürnberger alike.</b>", "its dynamic form, in which the pension never falls",
                                   "39.84 × 12 ÷ 10,000 = 4.78% a year", "4.78 − 1.87 = 2.91%",
                                   "that is 2.95% a year, about 0.9% faster than prices",
                                   "about 21 years. That value depends on the declared interest: 3.24% at today’s 3.2%",
                                   "3.09% at the 2015–2026 average of 2.8%", "2.94% at the lowest of those years, 2.35% (2020–2023)",
                                   "The page uses a round 3%. The ETF withdraws the same 3%", "in about 4 cases in 100",
                                   "from 1.70% to 0.41% of capital a year"],
                            "de": ["<b>Auszahlung: 3&nbsp;% beim ETF wie bei der Nürnberger.</b>", "in der dynamischen Form gerechnet, in der die Rente nie sinkt",
                                   "39,84 × 12 ÷ 10.000 = 4,78&nbsp;% im Jahr", "4,78 − 1,87 = 2,91&nbsp;%",
                                   "sind das 2,95&nbsp;% im Jahr, etwa 0,9&nbsp;% schneller als die Preise",
                                   "etwa 21&nbsp;Jahren. Dieser Wert hängt von der deklarierten Gesamtverzinsung ab: 3,24&nbsp;% bei den heutigen 3,2&nbsp;%",
                                   "3,09&nbsp;% beim Mittel der Jahre 2015–2026 von 2,8&nbsp;%", "2,94&nbsp;% beim niedrigsten Wert dieser Jahre, 2,35&nbsp;% (2020–2023)",
                                   "Die Seite rechnet mit runden 3&nbsp;%. Der ETF entnimmt dieselben 3&nbsp;%", "in etwa 4 von 100 Fällen",
                                   "von 1,70 auf 0,41&nbsp;% des Kapitals im Jahr"]}.items():
            text = page[code]["strings"]["defaults"]
            for want in words:
                assert want in text, (code, want)
        # What 4.2 said of the 3.2 %, and what 4.1 said of the 4.8 %, an upper estimate, is gone.
        for gone in ["округлённо 3,2", "rounded to 3.2%", "gerundet 3,2", "5 случаях из 100", "5 cases in 100", "5 von 100",
                     "Выплата Нюрнбергера — 4,8", "The Nürnberger payout: 4.8%", "Auszahlung der Nürnberger: 4,8", "верхняя оценка",
                     "upper estimate", "obere Schätzung", "округлённо 4,8", "rounded to 4.8%", "gerundet 4,8"]:
            assert gone not in HTML, gone
        # What 3.3–4.0 said of the 3 % is gone.
        for gone in ["Округляем до 3&nbsp;%", "Rounded, that is 3%", "Gerundet: 3&nbsp;%", "3&nbsp;% верны при любой инфляции",
                     "so 3% holds at any inflation", "Deshalb gelten 3&nbsp;% bei jeder Inflation.", "1,0055<sup>10</sup>", "1.0055<sup>10</sup>"]:
            assert gone not in HTML, gone
        # The old payout of 2.94 % is gone too: since 4.3 the number stands only for the dynamic form's value at 2.35 %.
        assert [m.start() for m in re.finditer(r"2,94|2\.94%", HTML)] == [HTML.index(t) for t in (
            "2,94&nbsp;%. Страница берёт", "2.94% at the lowest of those years", "2,94&nbsp;% beim niedrigsten Wert")]
        assert "49,5" not in HTML and "49.5%" not in HTML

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
        for version in ["Версия 4.4 от 14.12.2026", "Version 4.4, 14 December 2026", "Version 4.4 vom 14.12.2026"]:
            assert version in HTML, version
        assert "Налог в год" not in HTML                        # one yearly field since version 1.1

    def test_the_page_mentions_no_other_page(self):
        assert not re.search(r"больш\w* страниц|странице сравнения|big (page|comparison)|other page|andere\w* Seite|Vergleichsseite", HTML)
        assert "Что упрощено" not in HTML and 'id="hs"' not in HTML   # dropped in version 1.3

    def test_numbers_and_units_stay_together(self, page):
        for name in ("text", "explain"):
            assert "NB = '\\u00a0'" in script(name), name     # a no-break space before € and % in Russian and German
        assert not re.search(r"\d [%€]", script("text") + script("explain"))   # the page's words are all in these two
        words = {code: re.sub(r"<[^>]+>", " ", " ".join(texts(page[code]))) for code in LANGS}   # not the bars' widths
        for code in ("ru", "de"):
            assert not re.search(r"\d[%€]", words[code]), code
        assert not re.search(r"\d(&nbsp;|\u00a0)[%€]", words["en"])   # English: 12.5%, €1,000


@needs_node
class TestTheEurosOfThePayoutYear:
    """Pavel, 09.12.2026: «давай скорее основной рассчет в номанальных евро, но в важных местах вроде финального значения
    пенсии подписываем в сегодняшних». Since 4.0 every sum is in the euros of the year payouts start; the state pension,
    each pension and its capital say under them what that is in today's money. With prices that stay, the page reads as
    in 3.6."""

    NB = " "

    def one(self, page, code, name):
        return page[code]["rendered"][next(k for k, sc in enumerate(SCENARIOS) if sc["name"] == name)]

    def test_the_head_names_the_year(self, page):
        heads = {"ru": "Пенсия в месяц после налога, в евро {} года", "en": "Monthly pension after tax, in {} euros",
                 "de": "Rente im Monat nach Steuern, in Euro des Jahres {}"}
        for code in LANGS:
            for sc, one in zip(SCENARIOS, page[code]["rendered"]):
                assert one["head"] == heads[code].format(YEAR_NOW + sc["s"]["start"]), (code, sc["name"])

    def test_the_main_sums_say_what_they_are_today(self, page):
        nb = self.NB
        want = {   # the state pension, then each card's pension and the line under it, at the defaults and fixed in euros
            "ru": (f"Гос.{nb}пенсия в 2063 году: <b>6{nb}812{nb}€</b> в месяц, в сегодняшних деньгах 3{nb}274{nb}€",
                   "Пенсия чистыми в 2063 году", "{}{nb}€ <small>в месяц</small>", "<b>в сегодняшних деньгах {}{nb}€</b>",
                   "в сегодняшних деньгах {}{nb}€ · "),
            "en": (f"State pension in 2063: <b>€6,812</b> a month, €3,274 in today’s money", "Net pension in 2063",
                   "€{} <small>a month</small>", "<b>€{} in today’s money</b>", "€{} in today’s money · "),
            "de": (f"Gesetzliche Rente 2063: <b>6.812{nb}€</b> im Monat, in heutigem Geld 3.274{nb}€", "Rente nach Steuern 2063",
                   "{}{nb}€ <small>im Monat</small>", "<b>in heutigem Geld {}{nb}€</b>", "in heutigem Geld {}{nb}€ · "),
        }
        sep = {"ru": nb, "en": ",", "de": "."}
        nets = {"example": ([6_024, 5_705, 5_726], [2_895, 2_742, 2_752]),
                "contributions fixed in euros": ([4_686, 4_524, 4_572], [2_252, 2_174, 2_197])}
        for code in LANGS:
            state, title, net, today, bar = want[code]
            num = lambda x: f"{x:,}".replace(",", sep[code])
            assert self.one(page, code, "example")["state"] == state, code
            for name, (euros, todays) in nets.items():
                for inst, e, t in zip(self.one(page, code, name)["insts"], euros, todays):
                    assert f'<p class="sk">{title}</p><p class="sv">{net.format(num(e), nb=nb)}</p>' in inst["sum"], (code, name)
                    assert f'<p class="ss">{today.format(num(t), nb=nb)}<br>' in inst["sum"], (code, name)
                    assert f'<div class="bs">{bar.format(num(t), nb=nb)}' in inst["bar"], (code, name)
        # The capital, both ways, on each card.
        for code, words in {"ru": f"к началу выплат накопится 2{nb}330{nb}792{nb}€ (1{nb}120{nb}204{nb}€ в сегодняшних деньгах)",
                            "en": "which grows to €2,330,792 (€1,120,204 in today’s money) by the time payouts start",
                            "de": f"Kapital bei Auszahlungsbeginn 2.330.792{nb}€ (in heutigem Geld 1.120.204{nb}€)"}.items():
            assert words in self.one(page, code, "example")["insts"][0]["sum"], code

    def test_with_prices_that_stay_nothing_is_said_twice(self, page):
        nb = self.NB
        for code, (state, scale, today) in {"ru": (f"Гос.{nb}пенсия в 2063 году: <b>3{nb}274{nb}€</b> в месяц", "<p><b>Шкала 2026 года</b>, x",
                                                   "в сегодняшних деньгах"),
                                            "en": ("State pension in 2063: <b>€3,274</b> a month", "<p><b>The 2026 income tax rates</b>, where x",
                                                   "in today’s money"),
                                            "de": (f"Gesetzliche Rente 2063: <b>3.274{nb}€</b> im Monat", "<p><b>Tarif 2026</b>, x",
                                                   "in heutigem Geld")}.items():
            one = self.one(page, code, "prices that stay")
            assert one["state"] == state and one["scale"].startswith(scale), code
            for x in [one["state"], one["result"], one["how"], *(i[k] for i in one["insts"] for k in ("sum", "bar", "how"))]:
                assert today not in x, (code, x[:200])
        # The arithmetic of 3.6, the fund's yearly tax apart: no inflation in its growth, its capital counted once.
        how = self.one(page, "ru", "prices that stay")["insts"][0]["how"]
        for x in [f"<b>3.</b> Рост капитала за год: 5{nb}% − 0,07{nb}% = 4,93{nb}%. После налога на авансовую сумму — "
                  f"4,93{nb}% − 0,1551{nb}% = 4,7749{nb}%.", f"<b>6.</b> Капитал: 1{nb}000,00 × 1{nb}185,55 = 1{nb}185{nb}548{nb}€.</p>",
                  f"Остальные 741{nb}548{nb}€ капитала — рост.</p>", f"в год 41{nb}494,17{nb}€.</p>"]:
            assert x in how, x

    def test_the_scale_of_the_payout_year(self, page):
        # The law of 2026 with every amount 2.0807 times: the basic allowance 12,348 € becomes 25,692 €, the first zone
        # ends at 37,034 €, and the zones' formulas are written with the grown amounts.
        nb = self.NB
        for code, words in {"ru": ["<p><b>Шкала 2063 года</b> — шкала 2026 года, где все суммы умножены на 2,0807; x",
                                   f"<td>до 25{nb}692{nb}€</td>", f"(439,52 × y + 1{nb}400) × y, где y = (x − 25{nb}692,30) ÷ 10{nb}000",
                                   f"(83,19 × z + 2{nb}397) × z + 2{nb}153,24, где z = (x − 37{nb}034,11) ÷ 10{nb}000"],
                            "en": ["<p><b>The 2063 income tax rates</b>: the 2026 rates with every amount multiplied by 2.0807; x",
                                   "<td>up to €25,692</td>", "(439.52 × y + 1,400) × y, where y = (x − 25,692.30) ÷ 10,000"],
                            "de": ["<p><b>Tarif 2063</b>: der Tarif 2026, alle Beträge mit 2,0807 multipliziert; x",
                                   f"<td>bis 25.692{nb}€</td>", "(439,52 × y + 1.400) × y, mit y = (x − 25.692,30) ÷ 10.000"]}.items():
            for w in words:
                assert w in self.one(page, code, "example")["scale"], (code, w)
        L = law(1.02 ** 37)
        assert round(L["free"], 2) == 25_692.30 and round(L["a1"], 2) == 439.52 and round(L["c2"], 2) == 2_153.24

    def test_the_fund_grows_in_euros_less_its_yearly_tax(self, page):
        nb = self.NB
        for code, words in {"ru": [f"(1 + 1,2{nb}%) × (1 + 2{nb}%) − 1 = 3,224{nb}%", f"2,2568{nb}% × 70{nb}% × 26,375{nb}% = 0,4167{nb}% капитала в год",
                                   f"(1 + 4,93{nb}%) × (1 + 2{nb}%) − 1 = 7,0286{nb}%", f"7,0286{nb}% − 0,4167{nb}% = 6,6119{nb}% в евро",
                                   f"(1 + 6,6119{nb}%) ÷ (1 + 2{nb}%) − 1 = 4,5215{nb}% сверх инфляции"],
                            "en": ["(1 + 1.2%) × (1 + 2%) − 1 = 3.224%", "2.2568% × 70% × 26.375% = 0.4167% of the capital a year",
                                   "(1 + 4.93%) × (1 + 2%) − 1 = 7.0286%", "7.0286% − 0.4167% = 6.6119% in euros",
                                   "(1 + 6.6119%) ÷ (1 + 2%) − 1 = 4.5215% above inflation"],
                            "de": [f"(1 + 1,2{nb}%) × (1 + 2{nb}%) − 1 = 3,224{nb}%", f"2,2568{nb}% × 70{nb}% × 26,375{nb}% = 0,4167{nb}% des Kapitals im Jahr",
                                   f"(1 + 4,93{nb}%) × (1 + 2{nb}%) − 1 = 7,0286{nb}%", f"7,0286{nb}% − 0,4167{nb}% = 6,6119{nb}% in Euro",
                                   f"(1 + 6,6119{nb}%) ÷ (1 + 2{nb}%) − 1 = 4,5215{nb}% über der Inflation"]}.items():
            how = self.one(page, code, "example")["insts"][0]["how"]
            for w in words:
                assert w in how, (code, w)

    def test_contributions_fixed_in_euros_are_counted_in_euros(self, page):
        nb = self.NB
        want = {
            "ru": [f"Свои 1{nb}000,00{nb}€ — одна и та же сумма каждый месяц, 37{nb}лет подряд. В сегодняшних деньгах взнос с каждым "
                   f"годом меньше: последний стоит 1{nb}000,00 ÷{nb}(1 + 2{nb}%)<sup>37</sup> = 480,61{nb}€. Поэтому капитал считаем в евро.",
                   f"(1 + 4,23{nb}%) × (1 + 2{nb}%) − 1 = 6,3146{nb}%",
                   f"Капитал: 1{nb}435,85 × 316,12 + 1{nb}801,89 × 1{nb}372,18 = 2{nb}926{nb}412{nb}€ — в евро 2063 года. В сегодняшних "
                   f"деньгах — с поправкой на цены за 37{nb}лет: ÷{nb}(1 + 2{nb}%)<sup>37</sup> = ÷{nb}2,0807, капитал 1{nb}406{nb}466{nb}€.",
                   f"23,9{nb}% × 18,7{nb}% + 4,5{nb}% × 81,3{nb}% = <b>8,13{nb}%</b>", "Откуда капитал — в евро, без поправки на цены:",
                   f"Остальные 2{nb}139{nb}552{nb}€ из 2{nb}926{nb}412{nb}€ капитала — рост вместе с инфляцией."],
            "en": ["Your own €1,000.00 is the same amount every month for 37 years. In today’s money the contribution is worth less "
                   "every year: the last one is worth 1,000.00 ÷ (1 + 2%)<sup>37</sup> = €480.61. So the capital is counted in euros.",
                   "(1 + 4.23%) × (1 + 2%) − 1 = 6.3146%",
                   "Capital: 1,435.85 × 316.12 + 1,801.89 × 1,372.18 = €2,926,412, in the euros of 2063. In today’s money, allowing for "
                   "37 years of price changes: ÷ (1 + 2%)<sup>37</sup> = ÷ 2.0807, so the capital is €1,406,466.",
                   "23.9% × 18.7% + 4.5% × 81.3% = <b>8.13%</b>", "Where the capital comes from, in euros not adjusted for prices:",
                   "The remaining €2,139,552 of the €2,926,412 capital is growth, inflation included."],
            "de": [f"Die eigenen 1.000,00{nb}€ sind jeden Monat derselbe Betrag, 37{nb}Jahre lang. In heutigem Geld ist der Beitrag jedes "
                   f"Jahr weniger wert: Der letzte ist 1.000,00 ÷{nb}(1 + 2{nb}%)<sup>37</sup> = 480,61{nb}€ wert. Deshalb wird das Kapital "
                   "in Euro gerechnet.", f"(1 + 4,23{nb}%) × (1 + 2{nb}%) − 1 = 6,3146{nb}%",
                   f"Kapital: 1.435,85 × 316,12 + 1.801,89 × 1.372,18 = 2.926.412{nb}€, in Euro des Jahres 2063. In heutigem Geld, "
                   f"bereinigt um 37{nb}Jahre Preisentwicklung: ÷{nb}(1 + 2{nb}%)<sup>37</sup> = ÷{nb}2,0807, das Kapital beträgt 1.406.466{nb}€.",
                   f"23,9{nb}% × 18,7{nb}% + 4,5{nb}% × 81,3{nb}% = <b>8,13{nb}%</b>", "Woher das Kapital kommt, in Euro ohne Preisbereinigung:",
                   f"Die übrigen 2.139.552{nb}€ der 2.926.412{nb}€ Kapital sind Wachstum, samt Inflation."],
        }
        cards = {"ru": f"одни и те же суммы в евро; это как одна комиссия 8,13{nb}% со всех взносов; к началу выплат накопится "
                       f"2{nb}926{nb}412{nb}€ (1{nb}406{nb}466{nb}€ в сегодняшних деньгах)",
                 "en": "the same euros every month; that equals one fee of 8.13% on every contribution; the capital grows to €2,926,412 "
                       "(€1,406,466 in today’s money) by the time payouts start",
                 "de": f"jeden Monat dieselben Euro; das entspricht Kosten von 8,13{nb}% auf alle Beiträge; Kapital bei Auszahlungsbeginn "
                       f"2.926.412{nb}€ (in heutigem Geld 1.406.466{nb}€)"}
        for code in LANGS:
            one = self.one(page, code, "contributions fixed in euros")
            for w in want[code]:
                assert w in one["insts"][1]["how"], (code, w)
            assert cards[code] in one["insts"][1]["sum"], code
        assert round(1000 / 1.02 ** 37, 2) == 480.61 and round((1.0423 * 1.02 - 1) * 100, 4) == 6.3146
        assert round(compute(FIXED, REGULAR)["capital"] - 786_860.27) == 2_139_552


@needs_node
class TestTheLanguages:
    def test_every_language_has_every_text(self, page):
        assert list(page) == LANGS
        for code in LANGS:
            assert json.dumps(page[code]["shape"]) == json.dumps(page["ru"]["shape"]), code   # the same keys, in order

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
                                                    "zuzahlung": "Нюрнбергер, Zuzahlung", "state": "Гос.\u00a0пенсия"}
        # The two cards 3.4 had keep their names, for a save that still holds them.
        assert page["ru"]["strings"]["was"] == {"regularNow": "Нюрнбергер, регулярный сейчас",
                                                "regular2031": "Нюрнбергер, регулярный с 2031"}
        for code in LANGS:
            names = page[code]["strings"]["presets"]
            assert list(names) == [p["key"] for p in DEFAULT_PRESETS] and len(set(names.values())) == len(DEFAULT_PRESETS), code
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
        rs = [r for sc, _, x in results for i, r in zip(sc["insts"], x) if i["taxMode"] != "state"]   # the cards with a capital
        assert {r["growth"] > 0 for r in rs} == {True, False} and any(r["growth"] == 0 for r in rs)
        assert any(r["payYears"] == 0 for r in rs) and any(r["wait"] > 0 for r in rs)
        # The fee on contributions: one, two in a row (with growth, without, at a loss, with years of waiting), early
        # years that cover every contribution, the same fee twice, nothing taken at first or after.
        fees = [(i, r, 0 < r["earlyYears"] < r["payYears"] and i["earlyFee"] != i["fee"])
                for sc, _, x in results for i, r in zip(sc["insts"], x) if i["taxMode"] != "state"]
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
        # A fund's gain share as written out: no gain where it does not grow in euros, nothing taxed in advance where
        # the Basiszins is below zero, all the growth where the advance sum reaches it, and some of it (4.0).
        shares = {"loss" if g["r"] <= 0 else "none" if g["v"] == 0 else "all" if g["limit"] == 0 else "some"
                  for sc, _, x in results for i, r in zip(sc["insts"], x) if i["taxMode"] == "gain" and r["yearly"] > 0
                  for g in [gain_share(sc["s"], i)]}
        assert shares == {"loss", "none", "all", "some"}
        funds = [fund(sc["s"], i) for sc, *_ in results for i in sc["insts"] if i["taxMode"] == "gain"]
        assert any(0 < f["v"] < f["deemed"] for f in funds)                  # the advance sum capped by the year's growth
        # The euros of the payout year: contributions both ways, prices that stay, fall and rise, with and without waiting.
        plans = [sc["s"] for sc, *_ in results]
        assert {s["contrib"] for s in plans} == set(CONTRIBS)
        assert {(s["inflation"] > 0) - (s["inflation"] < 0) for s in plans} == {1, 0, -1}
        assert any(s["contrib"] == "fixed" and s["start"] > s["years"] for s in plans)
        assert any(b["k"] == 1 for _, b, _ in results) and any(b["k"] < 1 for _, b, _ in results)
        # Other income (3.6): taxed on top of a taxed state pension, untaxed under the basic allowance, with no state
        # pension, under the deductions, with either insurance, and where the tariff still wins for a fund.
        rent = [(sc, b, x) for sc, b, x in results if b["extraYear"] > 0]
        assert any(b["stateAlone"]["zve"] > 0 and b["extraTax"] > 0 for _, b, _ in rent)
        assert any(b["stateAlone"]["zve"] > 0 and b["extraTax"] == 0 for _, b, _ in rent)
        assert any(b["stateYear"] == 0 for _, b, _ in rent) and any(b["aloneIncome"] < 0 for _, b, _ in rent)
        assert {sc["s"]["mode"] for sc, *_ in rent} == set(SHARED_USES)
        assert any(r.get("byTariff") for *_, x in rent for r in x) and any(r.get("byTariff") is False for *_, x in rent for r in x)
        # A state pension card (4.4): every branch of its points, its health insurance and its tax.
        cards = [(sc["s"], i, b, r) for sc, b, x in results for i, r in zip(sc["insts"], x) if i["taxMode"] == "state"]
        pkv = [(b, r) for s, _, b, r in cards if s["mode"] == "pkv" and r["yearly"] > 0]
        assert {"there" if r["health"] == 0 else "grows" if r["all"]["subsidy"] < r["all"]["premium"] / 2 else "reaches"
                for b, r in pkv} == {"there", "grows", "reaches"}
        assert {r["all"]["healthYear"] == b["healthYear"] for b, r in pkv if r["health"] < 0} == {True, False}
        assert {"none" if s["health"] == 0 else "below" if r["all"]["healthBase"] == r["all"]["state"]
                else "over" if r["health"] == 0 else "reaches" for s, _, b, r in cards if s["mode"] == "gkv" and r["yearly"] > 0} == \
               {"none", "below", "reaches", "over"}
        assert {(s["contrib"], (s["inflation"] > 0) - (s["inflation"] < 0)) for s, _, _, r in cards if r["payYears"]} >= \
               {("rise", 1), ("fixed", 1), ("fixed", 0), ("fixed", -1)}
        assert any(r["payYears"] == 0 for *_, r in cards) and any(r["wait"] > 0 for *_, r in cards)
        assert {i["refund"] > 0 for _, i, _, _ in cards} == {True, False} and any(i["own"] == 0 for _, i, _, _ in cards)
        assert any(b["stateYear"] == 0 for _, _, b, _ in cards) and any(b["extraYear"] > 0 for _, _, b, _ in cards)
        assert any(r["all"]["aloneIncome"] < 0 for *_, r in cards) and any(r["both"]["soli"] > 0 for *_, r in cards)

    def test_every_branch_reads_in_every_language(self, page):
        for code in LANGS:
            for text in texts(page[code]):
                plain = re.sub(r"(weniger als|unter|ist|als) null", "", text) if code == "de" else text   # German null is zero
                assert not BAD.search(plain), (code, text[:200])
                if code != "ru":
                    assert not re.search(r"[А-Яа-яЁё]", text), (code, text[:200])
            for one in page[code]["rendered"]:
                for inst in one["insts"]:                   # the steps are numbered 1, 2, 3… with none skipped
                    steps = [int(n) for n in re.findall(r"<b>(\d+)\.</b>", inst["how"])]
                    assert steps == list(range(1, len(steps) + 1)), (code, one["name"])

    def test_each_language_has_its_quotes(self, page):
        joined = {code: " ".join(texts(page[code])) for code in LANGS}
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
        # Since 4.0 inflation sits with the plan, and contributions rise with prices or stay one sum in euros.
        plan = shared.split('data-t="hPlan"')[1].split('<div class="box')[0]
        assert '<input id="s-inflation" class="num" data-s="inflation"' in plan
        assert re.findall(r'name="s-contrib" value="(\w+)"', plan) == CONTRIBS and '<p class="hint" data-t="contribHint"></p>' in plan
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
        # A fund's gain share is worked out, not typed (3.3); a state pension card asks for its contribution rate (4.4).
        assert "const MODE_FIELDS = [['manual', 'tax'], ['state', 'contribRate']], PICKED = M.TAX_MODES.filter(m => m !== 'state');" in code
        for heading in ["hGain", "hManual", "hCapital", "hGross", "hNet"]:
            assert f"<h3>${{t.{heading}}}</h3>" in code, heading
        assert "title = `<h3>${extra ? t.hIncomeExtra : t.hIncome}</h3>`" in code   # with other income it names it (3.6)
        assert 'head = `<h3 class="sh">${t.hShare}</h3>`' in code     # the method's link scrolls to it (3.4)
        assert "${INCOME_FIG(extra)}" in code and "GAIN_FIG" in code.split("const gainHow")[1].split("const manualHow")[0]

    @needs_node
    def test_a_state_pension_card_asks_only_for_its_own_numbers(self, page):
        # 4.4: no choice of tax on it, its contribution rate after the refund, and no other card turns into one.
        assert ": !M.USES[it.v.taxMode].includes(k) ? ' hidden'" in script("explain")
        one = page["ru"]["rendered"][1]                     # the defaults
        etf, card = one["insts"][0]["card"], one["insts"][3]["card"]
        assert "<select" in etf and '<option value="state"' not in etf and "<select" not in card
        for k in ("own", "refund", "contribRate"):
            assert re.search(rf'<div class="fl"( data-mode="state")?><label for="f4-{k}">', card), k
        for k in ("fee", "earlyYears", "earlyFee", "yearlyFee", "withdrawal", "tax"):
            assert re.search(rf'<div class="fl"[^>]* hidden><label for="f4-{k}">', card), k
        assert '<div class="fl" data-mode="state" hidden><label for="f1-contribRate">' in etf
        # Its chart is a pension's on top of the state pension, and it has a say in the common scale.
        assert "inst.taxMode === 'income' || inst.taxMode === 'state' ? r.yearly > 0 : inst.taxMode === 'gain' && r.byTariff));" in script("ui")
        assert "chartData.set(it.id, inst.taxMode !== 'gain'" in script("ui")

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
                     "самих взносов и ", "Откуда капитал, в сегодняшних деньгах: своих денег",
                     "Капитал в сегодняшних деньгах: 1\u00a0000,00 × 1\u00a0120,20 = 1\u00a0120\u00a0204\u00a0€. В евро 2063 года — с поправкой "
                     "на цены за 37\u00a0лет: ×\u00a0(1 + 2\u00a0%)<sup>37</sup> = ×\u00a02,0807, капитал 2\u00a0330\u00a0792\u00a0€.",
                     "Остальные 676\u00a0204\u00a0€ из 1\u00a0120\u00a0204\u00a0€ — рост сверх инфляции."]:
            assert want in etf, want
        for want in ["и возврат налога", "Комиссия со взноса забрала", "— рост сверх инфляции."]:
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
                     f"Капитал в сегодняшних деньгах: 1{nb}435,85 × 156,52 + 1{nb}801,89 × 893,54 = 1{nb}834{nb}808{nb}€.",
                     f"Одна комиссия вместо двух. Первые 36{nb}взносов дают 156,52 ÷ 1{nb}050,07 = 14,9{nb}% суммы; "
                     f"по числу их 36 из 444, то есть 8,1{nb}%, но лежат они дольше остальных.",
                     f"одна комиссия со всех взносов: 23,9{nb}% × 14,9{nb}% + 4,5{nb}% × 85,1{nb}% = <b>7,39{nb}%</b>.",
                     f"Комиссия со взноса забрала 50{nb}875{nb}€, в капитал попало 786{nb}860{nb}€. "
                     f"Остальные 1{nb}047{nb}947{nb}€ из 1{nb}834{nb}808{nb}€ — рост сверх инфляции."]:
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
                     "E.chart.tip(v, v < g.s ? 'state' : v < g.a ? 'extra' : v < g.b ? (g.gain ? 'gain' : 'pension') : '', g.k);",
                     "const parts = b ? {s: b.stateAlone.zve, a: b.alone.zve, stateTotal: b.stateAlone.total, extraTax: b.extraTax, "
                     "k: b.k, year: b.year} : {};",
                     "E.sumHtml(s, inst, r, b)", "E.barHtml(it, inst, r, max, b)"]:
            assert line in ui, line
        assert "if (d.a > d.s) leg.push(`<li><span class=\"sw e\"></span>${L.extra(eur0(d.extraTax))}</li>`);" in explain
        # Amber against the state pension's teal: 14 apart in colour-blind vision, 16 in full colour (dark 15 and 21).
        assert "--ex:light-dark(#a85d08,#e39a3b)" in HTML and ".tsvg .be{fill:var(--ex);fill-opacity:.7}" in HTML
        assert ".sw.e{background:color-mix(in srgb,var(--ex) 70%,var(--bg))}" in HTML

    def test_every_chart_shares_one_scale(self):
        code = script("ui")
        # At least 80,000 of today's euros: in 2063 at 2 % a year, 166,000 of its own.
        assert "const x1 = niceCeil(Math.max(80000 * (b ? b.k : 1), ...drawn.map(x => 1.12 * x.r.both.zve)));" in code
        assert code.count(", x1}") == 2                        # the tariff's charts and the funds' alike

    def test_saved_states_carry_over(self):
        code = script("ui")
        assert "const STORE = 'pension-simple-v3', OLD_STORE = 'pension-simple-v2';" in code
        assert "NOMINAL" not in HTML and "pension-simple-nominal" not in HTML     # one page since 4.0
        assert "return key ? JSON.parse(localStorage.getItem(key)) : null;" in code   # no older save to read there
        assert "const old = now ? {} : {premium: '600', basis: '450', care: '60'};" in code
        assert {k: str(PKV_EXAMPLE[k]) for k in ("premium", "basis", "care")} == {"premium": "600", "basis": "450", "care": "60"}
        # A card's rate from version 1: the ETF's default then, 9.1 %, becomes the tax on gains, the Nürnbergers' the
        # tariff. The v2 page wrote numbers the Russian way.
        assert (f"rate === ru.inStr(9.1) ? 'gain' : rate === ru.inStr({NUERNBERGER['tax']:g}) ? 'income' : 'manual'"
                in code)
        # Saved before 3.3: a card still at the old defaults (a payout of 2.94 %, the ETF's unused own rate 9.1 %) takes
        # the new ones; a save made since says so and keeps what it holds.
        assert "const DEFAULTS_REV = 8;" in code
        assert f"if (v.withdrawal === K.inStr(2.94)) v.withdrawal = K.inStr({NUERNBERGER['withdrawal']:g});" in code
        assert f"if (v.taxMode === 'gain' && v.tax === K.inStr(9.1)) v.tax = K.inStr({ETF['tax']:g});" in code
        # Saved before 3.5 (no revision, or 2): no card has an early fee, and the regular Nürnberger was two cards. The
        # one at 23.9 % takes the fee in two steps and the new name, the one at 4.5 % goes if nothing on it was touched.
        assert "if (saved.rev === DEFAULTS_REV) return {shared, list};" in code
        assert ("const kept = saved.rev === 4 ? list : saved.rev === 3 ? list.map(fundFee) : "
                "twoFees(saved.rev === 2 ? list : list.map(renew)).map(fundFee);") in code
        assert "return {shared: newShared(shared), list: withState(kept.map(newCard))};" in code
        assert ("return old && {shared: newShared(old.shared), list: withState(twoFees(old.list.map(renew)).map(fundFee).map(newCard))};"
                in code)
        # Saved before 4.0: a fund's yearly fee of 0.48 % held the tax on its advance sums, worked out by the page since.
        assert ("const fundFee = it => (it.v.taxMode === 'gain' && it.v.yearlyFee === K.inStr(0.48) "
                "? {...it, v: {...it.v, yearlyFee: K.inStr(0.07)}} : it);") in code
        assert ("const kept = k => (typeof v[k] === 'string' ? v[k] : k === 'earlyYears' || k === 'earlyFee' ? K.inStr(0)\n"
                "    : k === 'contribRate' ? K.inStr(M.BLANK.contribRate) : '');") in code   # and no contribution rate before 4.4
        migrate = code.split("const twoFees = list => {")[1].split("\n};")[0]
        for line in ["it.name === t.was.regularNow && is(it, 'fee', p.earlyFee) && is(it, 'earlyYears', 0)",
                     "name: t.presets.regular, v: {...it.v, fee: K.inStr(p.fee), earlyYears: K.inStr(p.earlyYears), earlyFee: K.inStr(p.earlyFee)}",
                     "it.name === t.was.regular2031 && it.v.taxMode === p.taxMode && is(it, 'earlyYears', 0)",
                     "['own', 'refund', 'fee', 'yearlyFee', 'withdrawal'].every(k => is(it, k, p[k]))",
                     "return left.length ? left : out;"]:
            assert line in migrate, line
        assert FLAT_LATER["fee"] == REGULAR["fee"] and FLAT_NOW["fee"] == REGULAR["earlyFee"]   # what those cards held
        # Saved before 4.1: what still holds the defaults of 4.0, the worked example here, takes today's.
        assert "const OLD_SHARED = {years: 37, work: 40, points: 1.925, rentenwert: 42.52};" in code
        assert {k: SHARED[k] for k in ("years", "work", "points", "rentenwert")} == {"years": 37, "work": 40, "points": 1.925, "rentenwert": 42.52}
        assert ("const OLD_CARD = {gain: {own: 1000, withdrawal: 3.5}, income: {own: 1000, withdrawal: 3, tax: 40}, "
                "manual: {own: 1000, withdrawal: 3.5}};") in code
        assert (ETF["own"], ETF["withdrawal"], NUERNBERGER["own"], NUERNBERGER["withdrawal"], NUERNBERGER["tax"], BLANK["withdrawal"]) == \
               (1000, 3.5, 1000, 3, 40, 3.5)
        # Saved with the defaults of 4.1 (revision 5): a card still at 4 %, 4.8 % or the typed 28 % takes today's. Saved with
        # those of 4.2 (revision 6): a card still at 3.2 % takes today's 3 %.
        assert "const RATES_41 = {gain: {withdrawal: 4}, income: {withdrawal: 4.8, tax: 28}, manual: {withdrawal: 4}};" in code
        assert "const RATES_42 = {gain: {withdrawal: 3.2}, income: {withdrawal: 3.2}, manual: {withdrawal: 3.2}};" in code
        assert "const newCard = fromDefaults(OLD_CARD), newRates = fromDefaults(RATES_41), newRates42 = fromDefaults(RATES_42);" in code
        assert "if (saved.rev === 6) return {shared, list: withState(list.map(newRates42))};" in code
        assert "if (saved.rev === 5) return {shared, list: withState(list.map(newRates))};" in code
        # Saved before 4.4 (revision 7 and every one before): the state pension card is added at the end.
        assert "if (saved.rev === 7) return {shared, list: withState(list)};" in code
        assert (code.index("if (saved.rev === DEFAULTS_REV)") < code.index("if (saved.rev === 7)") < code.index("if (saved.rev === 6)")
                < code.index("if (saved.rev === 5)") < code.index("const kept = saved.rev === 4"))

    @needs_node
    def test_saves_at_the_old_defaults_take_the_new_ones(self):
        # The two functions run on their own, numbers written as plain strings.
        code = script("ui")
        part = code[code.index("const OLD_SHARED"):code.index("const load = () =>")]
        js = script("model") + "const M = MODEL, K = {inStr: x => String(x)};\n" + part + """
const old = {years: '37', start: '37', market: '5', inflation: '2', work: '40', points: '1.925', rentenwert: '42.52', health: '12.35'};
const typed = {...old, years: '30', work: '35', points: '1.7', rentenwert: '42'};
const card = (taxMode, v) => newCard({name: '', v: {taxMode, own: '1000', refund: '0', fee: '0', earlyYears: '0', earlyFee: '0', yearlyFee: '0', withdrawal: '3.5', tax: '0', ...v}}).v;
process.stdout.write(JSON.stringify({shared: newShared(old), typed: newShared(typed), etf: card('gain', {tax: '12'}),
  nb: card('income', {withdrawal: '3', tax: '40'}), manual: card('manual', {}), mine: card('income', {own: '750', withdrawal: '2.8', tax: '35'}),
  rates: ['gain', 'income', 'manual'].map(m => newRates({name: '', v: {taxMode: m, own: '600', withdrawal: m === 'income' ? '4.8' : '4', tax: m === 'income' ? '28' : '12'}}).v),
  ratesTyped: newRates({name: '', v: {taxMode: 'gain', own: '600', withdrawal: '3.5', tax: '12'}}).v,
  ratesOld: newRates({name: '', v: {taxMode: 'income', own: '1000', withdrawal: '3', tax: '40'}}).v,
  rates42: ['gain', 'income', 'manual'].map(m => newRates42({name: '', v: {taxMode: m, own: '600', withdrawal: '3.2', tax: m === 'income' ? '24' : '12'}}).v),
  rates42Typed: newRates42({name: '', v: {taxMode: 'income', own: '600', withdrawal: '3.5', tax: '30'}}).v}));
"""
        out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True, timeout=60).stdout)
        assert out["shared"] == {"years": "27", "start": "37", "market": "5", "inflation": "2", "work": "30", "points": "1.9",
                                 "rentenwert": "20", "health": "12.35"}
        assert out["typed"] == {"years": "30", "start": "37", "market": "5", "inflation": "2", "work": "35", "points": "1.7",
                                "rentenwert": "42", "health": "12.35"}
        assert (out["etf"]["own"], out["etf"]["withdrawal"], out["etf"]["tax"]) == ("600", "3", "12")
        assert (out["nb"]["own"], out["nb"]["withdrawal"], out["nb"]["tax"]) == ("600", "3", "24")
        assert (out["manual"]["own"], out["manual"]["withdrawal"]) == ("600", "3")
        assert (out["mine"]["own"], out["mine"]["withdrawal"], out["mine"]["tax"]) == ("750", "2.8", "35")   # typed stays
        # A save of 4.1: what still holds its defaults takes today's 3 % and 24 %; anything else, older defaults included, stays.
        assert [(v["withdrawal"], v["tax"]) for v in out["rates"]] == [("3", "12"), ("3", "24"), ("3", "12")]
        assert (out["ratesTyped"]["withdrawal"], out["ratesOld"]["withdrawal"], out["ratesOld"]["tax"]) == ("3.5", "3", "40")
        # A save of 4.2: 3.2 % takes 3 %, the rest stays; so does anything typed.
        assert [(v["withdrawal"], v["tax"]) for v in out["rates42"]] == [("3", "12"), ("3", "24"), ("3", "12")]
        assert (out["rates42Typed"]["withdrawal"], out["rates42Typed"]["tax"]) == ("3.5", "30")

    @needs_node
    def test_saves_made_before_get_the_state_pension_card(self):
        code = script("ui")
        js = (script("model") + "const M = MODEL, K = {inStr: x => String(x)}, t = {presets: {state: 'Гос. пенсия'}};\nlet seq = 0;\n"
              + code[code.index("const fresh = "):code.index("const presets = ")]
              + code[code.index("const withState = "):code.index("const load = () =>")] + """
const card = taxMode => ({id: ++seq, name: '', v: {taxMode}});
process.stdout.write(JSON.stringify({added: withState([card('gain'), card('income'), card('income')]),
                                     kept: withState([card('state'), card('gain')])}));
""")
        out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True, timeout=60).stdout)
        assert [c["v"]["taxMode"] for c in out["added"]] == ["gain", "income", "income", "state"]
        assert out["added"][3]["name"] == "Гос. пенсия" and out["added"][3]["v"] == {**{k: str(DEFAULT_STATE[k]) for k in KEYS},
                                                                                     "taxMode": "state"}
        assert [c["v"]["taxMode"] for c in out["kept"]] == ["state", "gain"]     # one there already: nothing added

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
