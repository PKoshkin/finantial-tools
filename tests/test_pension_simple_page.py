"""The simple pension page pages/pension_simple.html.

Every number on it is typed by hand in today's money; the page only computes what goes into the
capital, the compound growth and the pension after tax. Three layers:
- the formula the page uses is the month-by-month growth it describes;
- the page's JavaScript model gives the same numbers as the Python formula below, on the
  defaults (pinned) and on random inputs (needs node; skipped without it);
- the defaults are the four instruments asked for, and the page's text names the same numbers.
"""
from __future__ import annotations

import json
import math
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "pages" / "pension_simple.html"
HTML = PAGE.read_text(encoding="utf-8")

PLAN = {"years": 37, "start": 37, "market": 5}
ETF = {"name": "ETF", "own": 1000, "refund": 0, "fee": 0, "yearlyFee": 0.07, "yearlyTax": 0.41,
       "withdrawal": 3.5, "tax": 9.1}
NUERNBERGER = {"own": 1000, "refund": 47, "yearlyFee": 0.77, "yearlyTax": 0, "withdrawal": 2.94, "tax": 40}
PRESETS = [ETF,
           {"name": "Нюрнбергер, регулярный сейчас", **NUERNBERGER, "fee": 23.9},
           {"name": "Нюрнбергер, регулярный с 2031", **NUERNBERGER, "fee": 4.5},
           {"name": "Нюрнбергер, Zuzahlung", **NUERNBERGER, "fee": 7}]
KEYS = ["own", "refund", "fee", "yearlyFee", "yearlyTax", "withdrawal", "tax"]


def compute(plan: dict, inst: dict) -> dict:
    """The page's arithmetic, step by step as its section «Как считаем» writes it."""
    pay = min(plan["years"], plan["start"])
    wait = plan["start"] - pay
    paid = inst["own"] / (1 - inst["refund"] / 100)
    invested = paid * (1 - inst["fee"] / 100)
    growth = (plan["market"] - inst["yearlyFee"] - inst["yearlyTax"]) / 100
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
            "fee": round(rng.uniform(0, 30), 2), "yearlyFee": rng.choice([0.5, round(rng.uniform(0, 2), 2)]),
            "yearlyTax": rng.choice([0.5, round(rng.uniform(0, 1), 2)]),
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
        r = compute({"years": 10, "start": 10, "market": 1}, {**ETF, "yearlyFee": 0.5, "yearlyTax": 0.5})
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
        lowest = limits["market"][0] - limits["yearlyFee"][1] - limits["yearlyTax"][1]
        assert lowest > -100                                # (1 + g)^(1/12)
        assert limits["years"][2] and limits["start"][2]    # whole years


def section(heading_id: str) -> str:
    return re.search(rf'<h2 id="{heading_id}">.*?</section>', HTML, re.S).group(0)


def ru(x: float) -> str:
    return f"{x:g}".replace(".", ",") + "&nbsp;%"


class TestTheText:
    def test_the_method_writes_out_each_formula(self):
        method = section("hm")
        for formula in ["X ÷ (1 − r) × (1 − f)", "g = рост − комиссия − налог", "i = (1 + g)^(1/12) − 1",
                        "V × ((1 + g)^n − 1) ÷ i", "× (1 + g)^(лет ожидания)", "капитал × изъятие ÷ 12"]:
            assert formula in method

    def test_the_defaults_section_names_every_default(self):
        text = section("hd")
        assert "37 лет" in text and ru(PLAN["market"]) in text
        for p in PRESETS:
            for k in ["refund", "fee", "yearlyFee", "yearlyTax", "withdrawal", "tax"]:
                if p[k]:
                    assert ru(p[k]) in text, (p["name"], k)

    def test_the_defaults_follow_from_the_big_page(self):
        assert round(3.2 * 0.7 * 0.7 * 0.26375, 2) == ETF["yearlyTax"]   # the Vorabpauschale a year
        assert round(49.5 * 0.7 * 0.26375, 1) == ETF["tax"]              # its tax share of a withdrawal
        assert round(4.5 + 19.4, 1) == PRESETS[1]["fee"]                 # 4.5 % and the A+V until 03.2030

    def test_the_page_stands_alone(self):
        assert "<script src" not in HTML and "<link" not in HTML and "http" not in HTML
        assert "Версия 1.0 от 07.12.2026" in HTML
