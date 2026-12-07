"""The simple pension page pages/pension_simple.html.

Every number on it is typed by hand in today's money; the page only computes what goes into the
capital, the compound growth and the pension after tax, and in its tax calculator the income tax on
a pension paid on top of the state pension. Four layers:
- the formula the page uses is the month-by-month growth it describes;
- the page's JavaScript model gives the same numbers as the Python formula below, on the
  defaults (pinned) and on random inputs (needs node; skipped without it);
- the calculator's tariff, Soli and health deduction (KVdR, or private insurance less the pension
  fund's subsidy) are those of src/model/german_tax.py, its tax is the big page's once the health
  deduction is left out, and the area under its chart's line is the tax;
- the defaults are the four instruments asked for, and the page's text names the same numbers.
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

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "pages" / "pension_simple.html"
HTML = PAGE.read_text(encoding="utf-8")
_spec = importlib.util.spec_from_file_location("pension_compare_reference", ROOT / "pages" / "pension_compare_reference.py")
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

PLAN = {"years": 37, "start": 37, "market": 5}
ETF = {"name": "ETF", "own": 1000, "refund": 0, "fee": 0, "yearlyFee": 0.48, "withdrawal": 3.5, "tax": 9.1}
NUERNBERGER = {"own": 1000, "refund": 47, "yearlyFee": 0.77, "withdrawal": 2.94, "tax": 40}
PRESETS = [ETF,
           {"name": "Нюрнбергер, регулярный сейчас", **NUERNBERGER, "fee": 23.9},
           {"name": "Нюрнбергер, регулярный с 2031", **NUERNBERGER, "fee": 4.5},
           {"name": "Нюрнбергер, Zuzahlung", **NUERNBERGER, "fee": 7}]
KEYS = ["own", "refund", "fee", "yearlyFee", "withdrawal", "tax"]


def compute(plan: dict, inst: dict) -> dict:
    """The page's arithmetic, step by step as its section «Как считаем» writes it."""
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
    gross = capital * inst["withdrawal"] / 100 / 12
    tax = gross * inst["tax"] / 100
    return {"payYears": pay, "wait": wait, "paid": paid, "invested": invested, "growth": growth,
            "monthly": monthly, "grown": grown, "perEuro": per_euro, "atStop": at_stop, "later": later,
            "capital": capital, "gross": gross, "tax": tax, "net": gross - tax, "ownTotal": inst["own"] * 12 * pay}


def by_month(plan: dict, inst: dict) -> float:
    """The capital grown one month at a time: the month's growth, then the month's contribution."""
    r = compute(plan, inst)
    capital = 0.0
    for _ in range(12 * r["payYears"]):
        capital = capital * (1 + r["monthly"]) + r["invested"]
    for _ in range(r["wait"]):
        capital *= 1 + r["growth"]
    return capital


def random_case(rng: random.Random) -> dict:
    years = rng.randint(0, 60)
    plan = {"years": years, "start": rng.choice([years, rng.randint(0, 70)]),
            "market": rng.choice([round(rng.uniform(-5, 10), 2), 1.0])}
    inst = {"own": rng.choice([0, round(rng.uniform(1, 3000), 2)]), "refund": round(rng.uniform(0, 60), 2),
            "fee": round(rng.uniform(0, 30), 2), "yearlyFee": rng.choice([1.0, round(rng.uniform(0, 3), 2)]),
            "withdrawal": round(rng.uniform(0, 8), 2), "tax": round(rng.uniform(0, 50), 2)}
    return {"plan": plan, "inst": inst}


class TestTheFormula:
    def test_it_is_the_month_by_month_growth(self):
        rng = random.Random(20261207)
        for case in [{"plan": PLAN, "inst": p} for p in PRESETS] + [random_case(rng) for _ in range(200)]:
            assert math.isclose(compute(**case)["capital"], by_month(**case), rel_tol=1e-9, abs_tol=1e-6)

    def test_twelve_months_make_the_year(self):
        r = compute(PLAN, ETF)
        assert math.isclose((1 + r["monthly"]) ** 12, 1 + r["growth"], rel_tol=1e-14)

    def test_the_refund_and_the_fee(self):
        r = compute(PLAN, PRESETS[3])
        assert round(r["paid"], 2) == 1_886.79           # 1,000 ÷ (1 − 47 %)
        assert round(r["invested"], 2) == 1_754.72       # less the 7 % fee
        assert round(compute(PLAN, PRESETS[1])["invested"], 2) == 1_435.85   # less 23.9 %

    def test_zero_growth_is_the_sum_of_contributions(self):
        r = compute({"years": 10, "start": 10, "market": 1}, {**ETF, "yearlyFee": 1})
        assert r["growth"] == 0 and r["perEuro"] == 120 and r["capital"] == 120 * 1000

    def test_withdrawals_before_the_last_contribution_stop_the_contributions(self):
        early = compute({"years": 37, "start": 30, "market": 5}, ETF)
        assert early["payYears"] == 30 and early["wait"] == 0
        assert early["capital"] == compute({"years": 30, "start": 30, "market": 5}, ETF)["capital"]

    def test_years_with_no_contributions_grow_the_capital(self):
        later = compute({"years": 20, "start": 37, "market": 5}, ETF)
        assert later["wait"] == 17
        assert math.isclose(later["capital"], later["atStop"] * (1 + later["growth"]) ** 17, rel_tol=1e-15)


def run_js(cases: list[dict]) -> dict:
    model = re.search(r'<script id="model">(.*?)</script>', HTML, re.S).group(1)
    harness = """
const req = JSON.parse(require('fs').readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify({plan: MODEL.PLAN, keys: MODEL.KEYS, presets: MODEL.PRESETS, blank: MODEL.BLANK,
  limits: MODEL.LIMITS, results: req.map(c => MODEL.compute(c.plan, c.inst))}));
"""
    proc = subprocess.run(["node", "-e", model + harness], input=json.dumps(cases),
                          capture_output=True, text=True, check=True, timeout=60)
    return json.loads(proc.stdout)


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


@pytest.fixture(scope="module")
def js():
    rng = random.Random(20261207)
    cases = [{"plan": PLAN, "inst": p} for p in PRESETS] + [random_case(rng) for _ in range(300)]
    return cases, run_js(cases)


@needs_node
class TestTheJavaScriptModel:
    def test_same_numbers_as_the_formula(self, js):
        cases, out = js
        for case, got in zip(cases, out["results"]):
            want = compute(**case)
            assert set(got) == set(want)
            for k, v in want.items():
                assert math.isclose(got[k], v, rel_tol=1e-12, abs_tol=1e-9), (case, k, got[k], v)

    def test_pinned_defaults(self, js):
        results = js[1]["results"][:4]
        assert [round(r["capital"], 2) for r in results] == [1_119_827.75, 1_507_736.71, 1_892_100.61, 1_842_569.18]
        assert [round(r["net"], 2) for r in results] == [2_968.94, 2_216.37, 2_781.39, 2_708.58]

    def test_the_defaults_are_the_four_instruments(self, js):
        out = js[1]
        assert out["plan"] == PLAN
        assert out["keys"] == KEYS
        assert out["presets"] == PRESETS
        assert set(out["blank"]) == {"name", *KEYS}

    def test_limits_keep_the_formula_defined(self, js):
        limits = js[1]["limits"]
        assert set(limits) == {*PLAN, *KEYS}
        assert limits["refund"][1] < 100                    # X ÷ (1 − r)
        lowest = limits["market"][0] - limits["yearlyFee"][1]
        assert lowest > -100                                # (1 + g)^(1/12)
        assert limits["years"][2] and limits["start"][2]    # whole years


def section(heading_id: str) -> str:
    return re.search(rf'<h2 id="{heading_id}">.*?</section>', HTML, re.S).group(0)


def ru(x: float) -> str:
    return f"{x:g}".replace(".", ",") + "&nbsp;%"


class TestTheText:
    def test_the_method_writes_out_each_formula(self):
        method = section("hm")
        for formula in ["X ÷ (1 − r) × (1 − f)", "<code>g = рост − комиссия</code>", "i = (1 + g)^(1/12) − 1",
                        "V × ((1 + g)^n − 1) ÷ i", "× (1 + g)^(лет ожидания)", "капитал × изъятие ÷ 12"]:
            assert formula in method

    def test_the_defaults_section_names_every_default(self):
        text = section("hd")
        assert "37 лет" in text and ru(PLAN["market"]) in text
        for p in PRESETS:
            for k in ["refund", "fee", "yearlyFee", "withdrawal", "tax"]:
                if p[k]:
                    assert ru(p[k]) in text, (p["name"], k)

    def test_the_defaults_add_up(self):
        assert round(0.07 + 3.2 * 0.7 * 0.7 * 0.26375, 2) == ETF["yearlyFee"]   # the fund's fee and the tax on the Vorabpauschale
        assert round(49.5 * 0.7 * 0.26375, 1) == ETF["tax"]              # its tax share of a withdrawal
        assert round(4.5 + 19.4, 1) == PRESETS[1]["fee"]                 # 4.5 % and the A+V until 03.2030

    def test_the_page_stands_alone(self):
        assert "<script src" not in HTML and "<link" not in HTML and "http" not in HTML
        assert "Версия 1.6 от 07.12.2026" in HTML
        assert "Налог в год" not in HTML                        # one yearly field since version 1.1

    def test_each_card_shows_the_pension_before_tax_and_sends_it_to_the_calculator(self):
        assert "Пенсия до налога: <b>${eur0(r.gross)}</b>" in HTML and "Пенсия чистыми: <b>${eur0(r.net)}</b>" in HTML
        assert '<button type="button" data-act="tax">Вставить в калькулятор налога</button>' in HTML
        assert "S.tax.extra = inStr(Math.round(x * 100) / 100)" in HTML     # the pension on top, to the cent
        assert "b.dataset.act === 'del' && S.list.length > 1" in HTML      # only its own button removes a card

    def test_the_page_mentions_no_other_page(self):
        assert not re.search(r"больш\w* страниц|странице сравнения|big (page|comparison)", HTML)
        assert "Что упрощено" not in HTML and 'id="hs"' not in HTML   # dropped in version 1.3


# --- The tax calculator --------------------------------------------------------------------------------

TAX_DEFAULTS = {"work": 40, "points": 1.925, "rentenwert": 42.52, "mode": "pkv", "health": 12.35,
                "premium": 538, "basis": 317, "care": 57, "extra": 3700}
TAX_KEYS = ["work", "points", "rentenwert", "health", "premium", "basis", "care", "extra"]
TAX_USES = {"gkv": ["work", "points", "rentenwert", "health", "extra"],
            "pkv": ["work", "points", "rentenwert", "premium", "basis", "care", "extra"]}
GKV = {**TAX_DEFAULTS, "mode": "gkv"}
PKV_EXAMPLE = {**TAX_DEFAULTS, "premium": 600, "basis": 450, "care": 60}   # the example premiums of versions 1.4 and 1.5
FREE, END1, END2, END3 = 12_348, 17_799, 69_878, 277_825
SOLI_RATE, SOLI_PHASE, SOLI_FREE = 0.055, 0.119, 20_350
HEALTH_CAP = 69_750 / 12
SUBSIDY = (0.146 + 0.029) / 2      # §106 SGB VI, a share of the state pension
CAP, CAP_ALONE = 1_900, 2_800      # §10 Abs. 4, with a subsidy toward the premium and without one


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


def tax_calc(p: dict) -> dict:
    """The calculator's arithmetic, as its «Как посчитано» writes it."""
    state = p["work"] * p["points"] * p["rentenwert"]
    state_year, extra_year = 12 * state, 12 * p["extra"]
    health_base = subsidy = basic_year = leftover = rest_year = cap = math.nan
    if p["mode"] == "pkv":
        subsidy = min(state * SUBSIDY, p["premium"] / 2)                 # a month, tax-free
        basic_year = 12 * max(0, p["basis"] + p["care"] - subsidy)       # deducted in full
        leftover = 12 * max(0, subsidy - p["basis"] - p["care"])
        rest_year = max(0, 12 * (p["premium"] - p["basis"]) - leftover)  # the rest of the health premium
        cap = CAP if subsidy > 0 else CAP_ALONE
        health_year = max(basic_year, min(basic_year + rest_year, cap))
    else:
        health_base = min(state, HEALTH_CAP)
        health_year = 12 * health_base * p["health"] / 100
    deductions = health_year + 102 + 36
    alone_income, both_income = state_year - deductions, state_year + extra_year - deductions
    alone, both = year_tax(alone_income), year_tax(both_income)
    extra_tax = both["total"] - alone["total"]
    return {"state": state, "stateYear": state_year, "extraYear": extra_year, "healthBase": health_base,
            "subsidy": subsidy, "basicYear": basic_year, "leftover": leftover, "restYear": rest_year, "cap": cap,
            "healthYear": health_year, "deductions": deductions, "aloneIncome": alone_income,
            "bothIncome": both_income, "alone": alone, "both": both, "extraTax": extra_tax,
            "rate": extra_tax / extra_year if extra_year > 0 else math.nan,
            "aloneRate": alone["total"] / state_year if state_year > 0 else math.nan}


def unrounded(x: float) -> float:
    """The tax and Soli on x before any rounding: what the area under the chart's line adds up to."""
    t = tariff(x)
    return t + (0.0 if t <= SOLI_FREE else min(SOLI_RATE * t, SOLI_PHASE * (t - SOLI_FREE)))


def random_tax_case(rng: random.Random) -> dict:
    premium = rng.choice([0, 600, round(rng.uniform(0, 1_500), 2)])
    return {"work": rng.randint(0, 50), "points": rng.choice([1.0, round(rng.uniform(0, 2.5), 3)]),
            "rentenwert": rng.choice([42.52, round(rng.uniform(20, 80), 2)]),
            "health": rng.choice([0, 12.35, round(rng.uniform(0, 20), 2)]),
            "extra": rng.choice([0, round(rng.uniform(0, 20_000), 2)]),
            "mode": rng.choice(["gkv", "pkv"]), "premium": premium, "basis": round(rng.uniform(0, premium), 2),
            "care": round(rng.uniform(0, 150), 2)}


class TestTheTaxFormula:
    def test_the_tariff_and_the_soli_are_the_models(self):
        system, rng = TaxSystem(), random.Random(7)
        incomes = [b + d for b in (FREE, END1, END2, END3) for d in (-1, 0, 1)] + [rng.randint(0, 400_000) for _ in range(3000)]
        for x in incomes:
            assert math.floor(tariff(x)) == income_tax(x, system), x
        for est in [SOLI_FREE - 1, SOLI_FREE, SOLI_FREE + 1] + [rng.randint(0, 150_000) for _ in range(3000)]:
            assert soli(est) == solidarity_surcharge(est, system, joint=False), est

    def test_the_health_deduction_is_the_models(self):
        system = TaxSystem()
        assert round(((system.kv_base_rate + system.kv_extra_rate) / 2 + system.pv_rate) * 100, 2) == TAX_DEFAULTS["health"]
        assert HEALTH_CAP == system.bbg_health / 12
        for pension in [1_000.0, 3_274.04, 6_000.0]:
            paid = retiree_contributions(pension, system, n_children=1)
            assert math.isclose(paid.health + paid.care, min(pension, HEALTH_CAP) * TAX_DEFAULTS["health"] / 100, rel_tol=1e-12)

    def test_the_private_deduction_is_the_models(self):
        system, rng = TaxSystem(), random.Random(17)
        assert SUBSIDY == (system.kv_base_rate + system.kv_extra_rate) / 2
        assert (CAP, CAP_ALONE) == (system.other_vorsorge_cap, system.other_vorsorge_cap_unsubsidised)
        for _ in range(500):
            p = {**random_tax_case(rng), "mode": "pkv"}
            r = tax_calc(p)
            assert r["subsidy"] == pension_subsidy(r["state"], p["premium"], system)
            if p["premium"] > 0:   # the model takes the basic part as a share of the premium
                model = private_deductible(p["premium"], p["care"], p["basis"] / p["premium"], system, subsidy=r["subsidy"])
                assert math.isclose(r["basicYear"], model, rel_tol=1e-12, abs_tol=1e-9), (p, r["basicYear"], model)

    def test_the_rest_of_the_premium_counts_up_to_the_cap(self):
        def health(**pkv):
            r = tax_calc({**PKV_EXAMPLE, **pkv})
            return round(r["basicYear"], 2), round(r["restYear"], 2), r["cap"], round(r["healthYear"], 2)
        assert health() == (2_682.26, 1_800, 1_900, 2_682.26)                            # the basic part alone is above the cap
        assert health(basis=300, care=50) == (762.26, 3_600, 1_900, 1_900)               # the rest fills it up
        assert health(premium=200, basis=150, care=20) == (840, 600, 1_900, 1_440)       # all of it stays under
        assert health(basis=200, care=50) == (0, 4_362.26, 1_900, 1_900)                 # the subsidy is bigger than both
        assert health(work=0, premium=300, basis=100, care=20) == (1_440, 2_400, 2_800, 2_800)   # no pension, no subsidy

    def test_pinned_private_example(self):
        r = tax_calc(PKV_EXAMPLE)
        assert round(r["subsidy"], 2) == 286.48 and round(r["healthYear"], 2) == 2_682.26
        assert (r["alone"]["zve"], r["both"]["zve"]) == (36_468, 80_868)
        assert round(r["extraTax"], 2) == 17_009.88 and round(r["rate"] * 100, 1) == 38.3

    def test_without_the_health_deduction_it_is_the_big_pages_tax(self):
        rng = random.Random(11)
        assert ref.DEDUCTIONS == 102 + 36 and ref.RENTENWERT == TAX_DEFAULTS["rentenwert"]
        assert ref.DEFAULTS["state"]["points"] == TAX_DEFAULTS["points"]
        assert ref.DEFAULTS["state"]["years_before"] + ref.DEFAULTS["state"]["years_from"] == TAX_DEFAULTS["work"]
        for _ in range(500):
            state, extra = round(rng.uniform(0, 4_000), 2), round(rng.uniform(0, 8_000), 2)
            r = tax_calc({"work": 1, "points": 1, "rentenwert": state, "mode": "gkv", "health": 0, "extra": extra})
            assert r["alone"]["total"] == ref.year_tax(state)["total"]
            assert abs(r["both"]["total"] - ref.year_tax(state + extra)["total"]) <= 1   # 12 × (a + b) against 12a + 12b

    def test_pinned_defaults(self):
        r = tax_calc(TAX_DEFAULTS)
        assert round(r["state"], 2) == 3_274.04 and r["subsidy"] == 269   # half the premium, under 8.75 % of the pension
        assert (r["basicYear"], r["restYear"], r["cap"], r["healthYear"]) == (1_260, 2_652, 1_900, 1_900)
        assert (r["alone"]["zve"], r["both"]["zve"]) == (37_250, 81_650)
        assert round(r["extraTax"], 2) == 17_139.03
        assert round(r["rate"] * 100, 1) == 38.6 and round(r["aloneRate"] * 100, 1) == 16.2

    def test_pinned_statutory_insurance(self):
        r = tax_calc(GKV)
        assert round(r["state"], 2) == 3_274.04 and round(r["healthYear"], 2) == 4_852.13
        assert (r["alone"]["zve"], r["alone"]["est"], r["alone"]["soli"]) == (34_298, 5_460, 0)
        assert (r["both"]["zve"], r["both"]["est"], r["both"]["soli"]) == (78_698, 21_917, 186.47)
        assert round(r["extraTax"], 2) == 16_643.47
        assert round(r["rate"] * 100, 1) == 37.5 and round(r["aloneRate"] * 100, 1) == 13.9

    def test_the_pension_on_top_pays_more_than_the_state_pension_alone(self):
        rng = random.Random(13)
        for _ in range(300):
            r = tax_calc({**random_tax_case(rng), "extra": round(rng.uniform(100, 10_000), 2)})
            if r["stateYear"] > 0 and r["alone"]["zve"] > 0:
                assert r["rate"] >= r["aloneRate"] - 1e-3, r     # it sits on the higher rates


def run_tax_js(cases: list[dict], xs: list[float]) -> dict:
    model = re.search(r'<script id="model">(.*?)</script>', HTML, re.S).group(1)
    harness = """
const req = JSON.parse(require('fs').readFileSync(0, 'utf8')), T = MODEL.TAX;
process.stdout.write(JSON.stringify({defaults: T.DEFAULTS, keys: T.KEYS, uses: T.USES, limits: T.LIMITS, breaks: T.BREAKS,
  subsidy: T.SUBSIDY, caps: [T.CAP, T.CAP_ALONE],
  soliStart: T.SOLI_START, soliFull: T.SOLI_FULL, healthCap: T.HEALTH_CAP,
  results: req.cases.map(c => T.calc(c)), curves: req.xs.map(x => T.curve(0, x)),
  marginals: req.xs.map(x => T.marginal(x))}));
"""
    proc = subprocess.run(["node", "-e", model + harness], input=json.dumps({"cases": cases, "xs": xs}),
                          capture_output=True, text=True, check=True, timeout=60)
    return json.loads(proc.stdout)


@pytest.fixture(scope="module")
def tax_js():
    rng = random.Random(20261207)
    cases = [TAX_DEFAULTS, GKV, PKV_EXAMPLE] + [random_tax_case(rng) for _ in range(400)]
    xs = [FREE, END1, END2, END3, 100_000.0] + [rng.uniform(0, 400_000) for _ in range(400)]
    return cases, xs, run_tax_js(cases, xs)


@needs_node
class TestTheTaxJavaScript:
    def test_same_numbers_as_the_formula(self, tax_js):
        cases, _, out = tax_js
        for case, got in zip(cases, out["results"]):
            want = tax_calc(case)
            assert set(got) == set(want)
            for k, v in want.items():
                if isinstance(v, dict):
                    assert got[k] == v, (case, k)
                elif math.isnan(v):
                    assert got[k] is None, (case, k)
                else:
                    assert math.isclose(got[k], v, rel_tol=1e-12, abs_tol=1e-9), (case, k, got[k], v)

    def test_the_area_under_the_line_is_the_tax(self, tax_js):
        # The statute's rounded coefficients leave the zones' formulas a few cents apart at their borders (7 cents at
        # 69,878 €); the slope inside a zone is exact, so the area may miss the tax by those steps and no more.
        y1, z1, z2 = (END1 - FREE) / 10000, (END2 - END1) / 10000, 0.0
        steps = (abs((914.51 * y1 + 1400) * y1 - ((173.10 * z2 + 2397) * z2 + 1034.87))
                 + abs((173.10 * z1 + 2397) * z1 + 1034.87 - (0.42 * END2 - 11135.63))
                 + abs(0.42 * END3 - 11135.63 - (0.45 * END3 - 19470.38)))
        assert steps < 0.15
        _, xs, out = tax_js
        for x, pts in zip(xs, out["curves"]):
            area = 0.0
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                area += (x1 - x0) * (y0 + y1) / 2
            assert abs(area - unrounded(x)) <= steps * (1 + SOLI_PHASE) + 1e-6, (x, area, unrounded(x))

    def test_the_line_is_the_slope_of_the_tax(self, tax_js):
        _, xs, out = tax_js
        for x, m in zip(xs, out["marginals"]):
            if min(abs(x - b) for b in out["breaks"]) >= 1:
                assert abs(unrounded(x + 0.5) - unrounded(x - 0.5) - m) < 1e-6, (x, m)

    def test_the_line_bends_where_the_tariff_and_the_soli_do(self, tax_js):
        out = tax_js[2]
        assert math.isclose(out["soliStart"], (SOLI_FREE + 11135.63) / 0.42, abs_tol=1e-6)
        assert math.isclose(out["soliFull"], (SOLI_PHASE * SOLI_FREE / (SOLI_PHASE - SOLI_RATE) + 11135.63) / 0.42, abs_tol=1e-6)
        assert out["breaks"] == sorted([FREE, END1, END2, out["soliStart"], out["soliFull"], END3])
        assert out["healthCap"] == HEALTH_CAP

    def test_the_defaults_and_limits(self, tax_js):
        out = tax_js[2]
        assert out["defaults"] == TAX_DEFAULTS and out["keys"] == TAX_KEYS
        assert set(out["limits"]) == set(TAX_KEYS) and out["limits"]["work"][2]
        assert out["uses"] == TAX_USES and out["subsidy"] == SUBSIDY and out["caps"] == [CAP, CAP_ALONE]
        assert out["limits"]["basis"] == out["limits"]["premium"]   # and the page keeps the basic part within the premium


class TestTheTaxText:
    def test_the_calculator_sits_above_the_instruments(self):
        assert HTML.index('<h2 id="ht">') < HTML.index('<h2 id="hc">') < HTML.index('<h2 id="hi">')

    def test_the_defaults_section_names_the_tax_defaults(self):
        text = section("hd")
        rate = f"{round(tax_calc(TAX_DEFAULTS)['rate'] * 100, 1):g}".replace(".", ",")
        for want in ["40 лет", "1,925", "42,52&nbsp;€", "12,35&nbsp;%", "3&nbsp;700&nbsp;€", f"{rate}&nbsp;%"]:
            assert want in text, want
        assert round(14.6 / 2 + 2.9 / 2 + 3.6, 2) == TAX_DEFAULTS["health"]   # the split the text gives

    def test_the_defaults_section_names_the_private_insurance_defaults(self):
        text = section("hd")
        assert ru(round(SUBSIDY * 100, 2)) in text and round(14.6 / 2 + 2.9 / 2, 2) == round(SUBSIDY * 100, 2)
        for k in ["premium", "basis", "care"]:
            assert f"{TAX_DEFAULTS[k]}&nbsp;€" in text, k

    def test_the_private_defaults_are_the_2026_premiums_in_retirement(self):
        # The insurer's statement to the tax office for 2026 (also in test_real_payslips.py): 638 € health, 349 € of it
        # basic, 57 € care. Sick pay and the 10 % surcharge were 15.7 % of the health premium in the 2024 tariffs
        # (the offer of 21.08.2024 in the documents repository); the basic part carries the surcharge in full.
        premium, basis, care, gone = 638, 349, 57, 15.7
        assert round(premium * (100 - gone) / 100) == TAX_DEFAULTS["premium"]
        assert round(basis / 1.1) == TAX_DEFAULTS["basis"] and care == TAX_DEFAULTS["care"]
        text = section("hd")
        for want in ["638&nbsp;€", "349&nbsp;€", "57&nbsp;€", "15,7&nbsp;%", "638 × 84,3&nbsp;% ≈ 538&nbsp;€",
                     "349 ÷ 1,1 ≈ 317&nbsp;€"]:
            assert want in text, want

    def test_premiums_saved_at_the_old_example_take_the_new_defaults(self):
        old = {k: f"{PKV_EXAMPLE[k]}" for k in ("premium", "basis", "care")}
        assert f"const OLD_TAX = {{premium: '{old['premium']}', basis: '{old['basis']}', care: '{old['care']}'}};" in HTML
        assert "tax: S.tax, taxv: TAX_V}" in HTML and "const now = d.taxv === TAX_V" in HTML

    def test_the_mode_switch_holds_both_sets_of_fields(self):
        assert re.findall(r'name="t-mode" value="(\w+)"', HTML) == list(TAX_USES)
        for k in TAX_KEYS:
            assert f'id="t-{k}"' in HTML, k
        gkv = re.search(r'<div id="t-gkv" hidden>(.*?)</div></div>', HTML, re.S).group(1)   # private insurance shows first
        pkv = re.search(r'<div id="t-pkv">(.*?)\n        </div>', HTML, re.S).group(1)
        assert re.findall(r'id="t-(\w+)"', gkv) == ["health"]
        assert re.findall(r'id="t-(\w+)"', pkv) == ["premium", "basis", "care"]

    def test_the_defaults_section_names_the_calculators_range_for_the_nuernberger_pensions(self):
        rates = [tax_calc({**TAX_DEFAULTS, "extra": compute(PLAN, p)["gross"]})["rate"] * 100 for p in PRESETS[1:]]
        low, high = (f"{round(r, 1):g}".replace(".", ",") + "&nbsp;%" for r in (min(rates), max(rates)))
        assert f"от {low} до {high}" in section("hd")
        assert all(min(rates) < p["tax"] < max(rates) for p in PRESETS[1:])   # «примерно то»
