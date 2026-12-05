"""The consultant page pages/pension_compare.html and its Python reference.

Four layers:
- the reference's tax tariff and Soli agree with the engine's (src/model/german_tax.py), which is
  pinned to the published 2026 examples;
- the reference reproduces the numbers of the decision board it was built from, within the
  0.2–0.3 % the yearly booking of contributions costs;
- the formulas the page prints (the year-table recursion, the 0.41 % Vorabpauschale) are the
  model's own;
- the page's JavaScript model gives exactly the same doubles as the reference, on the defaults
  and on 300 random plans (needs node; skipped without it).
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from src.model.german_tax import TaxSystem, income_tax, solidarity_surcharge

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "pages" / "pension_compare.html"
_spec = importlib.util.spec_from_file_location("pension_compare_reference", ROOT / "pages" / "pension_compare_reference.py")
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

SYSTEM = TaxSystem()


def leave_at_50(inp: dict) -> dict:
    out = copy.deepcopy(inp)
    out["plan"]["years_pay"], out["state"]["years_from"] = 20, 21
    return out


def nets(inp: dict) -> list[float]:
    return [r["net"] for r in ref.compute(inp)["results"]]


class TestTax:
    def test_the_tariff_is_the_engines_on_every_zone(self):
        rng = random.Random(1)
        points = [0, 12_348, 12_349, 17_799, 17_800, 69_878, 69_879, 277_825, 277_826, 400_000]
        points += [rng.randrange(0, 350_000) for _ in range(2_000)]
        for x in points:
            assert math.floor(ref.tariff(float(x))) == income_tax(x, SYSTEM), x

    def test_published_points(self):
        assert ref.year_tax((100_000 + 138) / 12)["est"] == 30_864.0
        assert ref.year_tax((17_799 + 138) / 12)["est"] == 1_034.0
        assert ref.year_tax((69_878 + 138) / 12)["est"] == 18_213.0
        assert ref.year_tax((12_348 + 138) / 12)["total"] == 0.0

    def test_soli_is_the_engines(self):
        rng = random.Random(2)
        for est in [0.0, 20_350.0, 20_351.0, 30_864.0, 37_838.0, 80_000.0] + [float(rng.randrange(0, 120_000)) for _ in range(500)]:
            assert ref.soli(est) == solidarity_surcharge(est, SYSTEM, joint=False), est

    def test_soli_in_the_phase_in(self):
        # zvE 100,000: income tax 30,864, the 11.9 % cap binds
        t = ref.year_tax((100_000 + 138) / 12)
        assert t["soli"] == 1_251.16
        assert t["total"] == 30_864.0 + 1_251.16

    def test_the_tax_on_a_pension_is_the_difference_of_two_years(self):
        r = ref.compute(ref.DEFAULTS)
        zuz = r["results"][1]
        assert zuz["tax"] == (ref.year_tax(r["base"] + zuz["gross"])["total"] - r["base_tax"]["total"]) / 12


class TestBoardNumbers:
    """Round 2 of the board (calc/round2_numbers.py, monthly booking): ETF 906, Zuzahlung 1,291,
    regular 1,278 € to 67; 712, 1,124, 1,101 € when leaving work at 50 (P-F1 a)."""

    def test_the_state_pension_and_the_contribution(self):
        r = ref.compute(ref.DEFAULTS)
        assert r["points"] == pytest.approx(77.0)
        assert r["grv"] == pytest.approx(3_274.04)
        assert r["results"][1]["c_month"] == pytest.approx(754.72, abs=0.005)
        assert r["results"][1]["refund_month"] == pytest.approx(354.72, abs=0.005)

    @pytest.mark.parametrize("make, board", [
        (lambda: ref.DEFAULTS, (906, 1_291, 1_278)),
        (lambda: leave_at_50(ref.DEFAULTS), (712, 1_124, 1_101)),
    ])
    def test_within_half_a_percent_of_the_board(self, make, board):
        for got, want in zip(nets(make()), board):
            assert got == pytest.approx(want, rel=0.005)

    def test_pinned_results(self):
        assert [round(x, 2) for x in nets(ref.DEFAULTS)] == [904.85, 1_288.37, 1_274.49]
        assert [round(x, 2) for x in nets(leave_at_50(ref.DEFAULTS))] == [710.70, 1_121.44, 1_097.99]

    def test_the_regular_contribution_pays_the_av_of_the_contract(self):
        reg = ref.compute(ref.DEFAULTS)["results"][2]
        c = reg["c_month"]
        # 2027 and 2028 at 4.5 % + 19.4 %, 2029: ten months at 19.4 % and two at 6.4 %, 2030: three at 6.4 %
        assert reg["years"][0]["cost"] == pytest.approx(12 * c * (0.045 + 0.194))
        assert reg["years"][2]["cost"] == pytest.approx(12 * c * 0.045 + c * (10 * 0.194 + 2 * 0.064))
        assert reg["years"][3]["cost"] == pytest.approx(12 * c * 0.045 + c * 3 * 0.064)
        assert reg["years"][4]["cost"] == pytest.approx(12 * c * 0.045)
        assert reg["av_total"] == pytest.approx(c * (34 * 0.194 + 5 * 0.064))


class TestPrintedFormulas:
    def test_the_year_table_recursion(self):
        for r in ref.compute(ref.DEFAULTS)["results"]:
            prev = 0.0
            for y in r["years"]:
                assert y["capital"] == prev * r["g"] + (y["contrib"] - y["cost"]) * r["h"] - y["vap_tax"]
                prev = y["capital"]

    def test_the_vorabpauschale_takes_0_41_percent_a_year(self):
        assert ref.VAP_SHARE * ref.BASISZINS * ref.TAXED_SHARE * ref.FLAT_TAX == pytest.approx(0.0041356, abs=1e-7)
        etf = ref.compute(ref.DEFAULTS)["results"][0]
        start = etf["years"][9]["capital"]
        assert etf["years"][10]["vap_tax"] == pytest.approx(0.0041356 * start, rel=1e-4)

    def test_todays_euros(self):
        r = ref.compute(ref.DEFAULTS)["results"][1]
        assert r["deflator"] == pytest.approx(1.02 ** 37)
        assert r["capital"] == pytest.approx(r["capital_nominal"] / 1.02 ** 37)
        assert r["gross"] == pytest.approx(r["capital"] / 10_000 * 36.75)

    def test_nothing_paid_gives_nothing(self):
        inp = copy.deepcopy(ref.DEFAULTS)
        inp["plan"]["years_pay"] = 0
        for r in ref.compute(inp)["results"]:
            assert (r["capital"], r["gross"], r["tax"], r["net"]) == (0.0, 0.0, 0.0, 0.0)


# ---- the page's JavaScript against the reference ----

def random_input(rng: random.Random) -> dict:
    years_total = rng.randint(1, 45)
    inst = []
    for _ in range(rng.randint(1, 5)):
        kind = rng.choice(["etf", "ruerup"])
        inst.append({"kind": kind, "entry": round(rng.uniform(0, 0.25), 4), "av": rng.random() < 0.5,
                     "yearly": round(rng.uniform(0, 0.02), 5), "withdrawal": round(rng.uniform(0.01, 0.06), 4),
                     "factor": round(rng.uniform(10, 60), 2)})
    return {
        "plan": {"own": rng.choice([0.0, 50.0, round(rng.uniform(1, 3_000), 2)]),
                 "years_pay": rng.randint(0, years_total), "years_total": years_total,
                 "market": round(rng.uniform(-0.05, 0.12), 4), "inflation": round(rng.uniform(0, 0.05), 4),
                 "refund": round(rng.uniform(0, 0.6), 4)},
        "state": {"points": round(rng.uniform(0, 2.2), 3), "years_before": rng.randint(0, 20),
                  "years_from": rng.randint(0, 45), "other": round(rng.uniform(0, 4_000), 2)},
        "instruments": inst,
    }


def run_js(request: dict) -> dict:
    html = PAGE.read_text(encoding="utf-8")
    model = re.search(r'<script id="model">(.*?)</script>', html, re.S).group(1)
    harness = """
const req = JSON.parse(require('fs').readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify({defaults: MODEL.DEFAULTS, presets: MODEL.PRESETS,
  results: req.cases.map(c => MODEL.compute(c))}));
"""
    proc = subprocess.run(["node", "-e", model + harness], input=json.dumps(request),
                          capture_output=True, text=True, check=True, timeout=60)
    return json.loads(proc.stdout)


def assert_same(js, py, path="$"):
    if isinstance(py, dict):
        assert set(js) == set(py), (path, sorted(set(js) ^ set(py)))
        for k in py:
            assert_same(js[k], py[k], f"{path}.{k}")
    elif isinstance(py, list):
        assert len(js) == len(py), path
        for i, (a, b) in enumerate(zip(js, py)):
            assert_same(a, b, f"{path}[{i}]")
    else:
        assert js == py, (path, js, py)


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


@pytest.fixture(scope="module")
def run():
    rng = random.Random(20261205)
    cases = [ref.DEFAULTS, leave_at_50(ref.DEFAULTS)] + [random_input(rng) for _ in range(300)]
    return cases, run_js({"cases": cases})


@needs_node
class TestJavaScriptModel:
    def test_the_defaults_and_presets_are_the_references(self, run):
        _, js = run
        assert js["defaults"] == ref.DEFAULTS
        assert js["presets"] == ref.PRESETS

    def test_every_number_is_the_same_double(self, run):
        cases, js = run
        for case, got in zip(cases, js["results"]):
            assert_same(got, ref.compute(case))


class TestPageFile:
    def test_it_loads_nothing_from_the_internet(self):
        html = PAGE.read_text(encoding="utf-8")
        assert not re.search(r"<script[^>]+src=", html)
        assert not re.search(r"<link[^>]+href=", html)
        assert not re.search(r"<img[^>]+src=[\"']?https?:", html)
        assert "@import" not in html
        assert not re.search(r"url\(\s*[\"']?https?:", html)

    def test_names_and_contract_numbers_stay_out(self):
        html = PAGE.read_text(encoding="utf-8")
        for word in ("Pavel", "Павел", "Koshkin", "Кошкин", "Anastasia", "Анастасия"):
            assert word not in html
        assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", html)
