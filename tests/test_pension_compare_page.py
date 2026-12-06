"""The consultant page pages/pension_compare.html and its Python reference.

Four layers:
- the reference's tax tariff and Soli agree with the engine's (src/model/german_tax.py), which is
  pinned to the published 2026 examples;
- the reference reproduces the numbers of the decision board it was built from, within the
  0.2–0.3 % the yearly booking of contributions costs;
- the formulas the page prints (the year-table recursion, the 0.41 % Vorabpauschale, the
  incomes in old age besides the columns) are the model's own;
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


def with_presets(inp: dict, keys: list[str]) -> dict:
    out = copy.deepcopy(inp)
    out["instruments"] = [dict(next(p for p in ref.PRESETS if p["key"] == k)) for k in keys]
    return out


def with_own(inp: dict, own: float) -> dict:
    out = copy.deepcopy(inp)
    out["plan"]["own"] = own
    return out


def with_income(inp: dict, monthly: float) -> dict:
    """The incomes besides the columns as one entered amount, as up to version 1.1."""
    out = copy.deepcopy(inp)
    out["base"] = [{"kind": "income", "monthly": monthly}]
    return out


# The plan of versions 1–1.5: 400 € of own money a month, what today's 750 € regular contribution
# costs after the refund. Version 1.6 makes 1,000 € the default (Pavel, 06.12.2026).
AT_400 = with_own(ref.DEFAULTS, 400.0)

# Versions 1–1.6 took 0.70 % a year on the contract's capital: 0.40 % the contract's own and 0.30 % for
# the funds at their catalogue TER. Version 1.7 takes 0.77 %, the funds at the 0.37 % of the insurer's
# statement for 2025 (Pavel, 06.12.2026: «поменяй ... на более реалистичный»). The board and the pins
# of earlier versions run at the old rate.
OLD_YEARLY = 0.007


def at_old_yearly(inp: dict) -> dict:
    out = copy.deepcopy(inp)
    for inst in out["instruments"]:
        if inst["kind"] == "ruerup":
            inst["yearly"] = OLD_YEARLY
    return out


# The board's three instruments: its regular contribution followed the contract's A+V dates. The
# board taxed them on top of 485 € a month of other pensions (the current contract kept as it is,
# from the big model).
BOARD = at_old_yearly(with_income(with_presets(AT_400, ["etf", "zuz", "reg_contract"]), 485.0))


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
    regular 1,278 € to 67; 712, 1,124, 1,101 € when leaving work at 50 (P-F1 a). The board's
    regular contribution carried the A+V of the contract's dates; its yearly cost was 0.70 %."""

    def test_the_state_pension_and_the_contribution(self):
        r = ref.compute(AT_400)
        assert r["points"] == pytest.approx(77.0)
        assert r["grv"] == pytest.approx(3_274.04)
        assert r["results"][1]["c_month"] == pytest.approx(754.72, abs=0.005)
        assert r["results"][1]["refund_month"] == pytest.approx(354.72, abs=0.005)

    @pytest.mark.parametrize("make, board", [
        (lambda: BOARD, (906, 1_291, 1_278)),
        (lambda: leave_at_50(BOARD), (712, 1_124, 1_101)),
    ])
    def test_within_half_a_percent_of_the_board(self, make, board):
        for got, want in zip(nets(make()), board):
            assert got == pytest.approx(want, rel=0.005)

    def test_pinned_results(self):
        assert [round(x, 2) for x in nets(BOARD)] == [904.85, 1_288.37, 1_274.49]
        assert [round(x, 2) for x in nets(leave_at_50(BOARD))] == [710.70, 1_121.44, 1_097.99]

    def test_the_regular_contribution_pays_the_av_of_the_contract(self):
        reg = ref.compute(BOARD)["results"][2]
        c = reg["c_month"]
        # 2027 and 2028 at 4.5 % + 19.4 %, 2029: ten months at 19.4 % and two at 6.4 %, 2030: three at 6.4 %
        assert reg["years"][0]["cost"] == pytest.approx(12 * c * (0.045 + 0.194))
        assert reg["years"][2]["cost"] == pytest.approx(12 * c * 0.045 + c * (10 * 0.194 + 2 * 0.064))
        assert reg["years"][3]["cost"] == pytest.approx(12 * c * 0.045 + c * 3 * 0.064)
        assert reg["years"][4]["cost"] == pytest.approx(12 * c * 0.045)
        assert reg["av_total"] == pytest.approx(c * (34 * 0.194 + 5 * 0.064))


class TestTheRegularContributionUnderTodaysTerms:
    """Asked for on 05.12.2026: the regular contribution as if today's terms never changed —
    today's 19.4 % A+V on every month paid, on top of the 4.5 %. The page's default; the
    contract's dates stay a preset."""

    def test_it_is_the_default_regular_column(self):
        assert [i["key"] for i in ref.DEFAULTS["instruments"]] == ["etf", "zuz", "reg_now"]
        assert ref.DEFAULTS["instruments"][2]["av"] == "now"
        assert ref.AV_NOW == 0.194

    def test_pinned_results(self):
        # version 1.7: 1,000 € of own money a month, 0.77 % a year on the contract, its kept line included
        assert [round(x, 2) for x in nets(ref.DEFAULTS)] == [2_262.11, 2_906.49, 2_417.49]
        assert [round(x, 2) for x in nets(leave_at_50(ref.DEFAULTS))] == [1_776.76, 2_554.58, 2_138.27]

    def test_pinned_results_of_earlier_versions(self, monkeypatch):
        monkeypatch.setattr(ref, "BASE_YEARLY", OLD_YEARLY)   # the kept line's yearly cost as well
        # version 1.1: 485 € a month of other pensions entered as a number
        old = at_old_yearly(with_income(AT_400, 485.0))
        assert [round(x, 2) for x in nets(old)] == [904.85, 1_288.37, 1_067.43]
        assert [round(x, 2) for x in nets(leave_at_50(old))] == [710.70, 1_121.44, 925.88]
        # versions 1.4–1.5: the contract kept as it stands, 29,500 € on 31.12.2026, 491.13 € a month
        assert [round(x, 2) for x in nets(at_old_yearly(AT_400))] == [904.85, 1_287.79, 1_067.02]
        assert [round(x, 2) for x in nets(leave_at_50(at_old_yearly(AT_400)))] == [710.70, 1_121.02, 925.46]
        # version 1.6: 1,000 € of own money a month
        assert [round(x, 2) for x in nets(at_old_yearly(ref.DEFAULTS))] == [2_262.11, 2_952.43, 2_454.76]
        assert [round(x, 2) for x in nets(leave_at_50(at_old_yearly(ref.DEFAULTS)))] == [1_776.76, 2_595.69, 2_176.03]

    def test_every_year_withholds_todays_share(self):
        reg = ref.compute(ref.DEFAULTS)["results"][2]
        c = reg["c_month"]
        for y in reg["years"]:
            assert y["cost"] == pytest.approx(12 * c * (0.045 + 0.194))
        assert reg["av_total"] == pytest.approx(c * 0.194 * 12 * 37)
        assert reg["cost_total"] == pytest.approx(reg["contrib_total"] * (0.045 + 0.194))

    def test_it_parts_from_the_contract_once_the_contracts_av_fall(self):
        now, contract = ref.compute(with_presets(ref.DEFAULTS, ["reg_now", "reg_contract"]))["results"]
        for k in (0, 1):   # 2027 and 2028: 19.4 % all year in both
            assert now["years"][k]["cost"] == contract["years"][k]["cost"]
        assert now["years"][2]["cost"] > contract["years"][2]["cost"]   # 2029: the contract's tier ends in October
        for k in range(4, 37):   # from 2031 the contract's A+V are over: 4.5 % only
            assert contract["years"][k]["cost"] == pytest.approx(12 * contract["c_month"] * 0.045)
            assert now["years"][k]["cost"] > contract["years"][k]["cost"]
        assert now["net"] < contract["net"]

    def test_no_av_on_months_not_paid(self):
        reg = ref.compute(leave_at_50(ref.DEFAULTS))["results"][2]
        assert reg["av_total"] == pytest.approx(reg["c_month"] * 0.194 * 12 * 20)
        assert all(y["cost"] == 0.0 for y in reg["years"][20:])

    def test_the_modes_rank_by_what_they_withhold(self):
        inp = copy.deepcopy(ref.DEFAULTS)
        inp["instruments"] = [dict(ref.DEFAULTS["instruments"][2], av=m) for m in ref.AV_MODES]
        none, contract, now = ref.compute(inp)["results"]
        assert none["av_total"] == 0.0 < contract["av_total"] < now["av_total"]
        assert none["net"] > contract["net"] > now["net"]


class TestTheDefaultPlan:
    def test_a_thousand_euros_of_own_money(self):
        # Pavel, 06.12.2026: «дефолтный взнос в месяц был 1000 евро на не 400»
        assert ref.DEFAULTS["plan"]["own"] == 1_000.0
        etf, zuz, _ = ref.compute(ref.DEFAULTS)["results"]
        assert etf["c_month"] == 1_000.0
        assert zuz["c_month"] == pytest.approx(1_886.79, abs=0.005)   # 1,000 ÷ (1 − 47 %), as the field's hint says
        assert zuz["refund_month"] == pytest.approx(886.79, abs=0.005)


class TestTheEtfProfitShare:
    """Asked for on 06.12.2026: where the ETF's profit share comes from, on the page. Only the profit in
    what is sold is taxed; the rest is the contributions and the Vorabpauschale already taxed (§ 19 Abs. 1
    Satz 3 InvStG)."""

    def test_the_rows_as_printed(self):
        etf = ref.compute(ref.DEFAULTS)["results"][0]
        vap = etf["basis"] - etf["contrib_total"]   # the page's «Vorabpauschale за N лет»
        assert vap == pytest.approx(etf["vap_total"] / (0.7 * 0.26375), rel=1e-12)
        gain = etf["capital_nominal"] - etf["contrib_total"] - vap
        assert etf["gain_share"] == pytest.approx(gain / etf["capital_nominal"], rel=1e-12)
        assert etf["tax"] == pytest.approx(etf["gross"] * etf["gain_share"] * 0.7 * 0.26375, rel=1e-12)

    def test_pinned(self):
        etf = ref.compute(ref.DEFAULTS)["results"][0]
        assert round(etf["capital_nominal"], 2) == 1_776_028.02
        assert etf["contrib_total"] == 444_000.0
        assert round(etf["basis"] - etf["contrib_total"], 2) == 453_023.71
        assert round(etf["gain_share"] * 100, 3) == 49.493
        assert (round(etf["gross"], 2), round(etf["tax"], 2)) == (2_489.60, 227.49)

    def test_the_printed_tax_recomputes_to_the_cent(self):
        # the page prints the share with three decimals in the tax formula
        etf = ref.compute(ref.DEFAULTS)["results"][0]
        share = round(etf["gain_share"] * 100, 3) / 100
        assert round(round(etf["gross"], 2) * share * 0.7 * 0.26375, 2) == round(etf["tax"], 2)

    def test_the_share_does_not_depend_on_the_amount(self):
        a = ref.compute(ref.DEFAULTS)["results"][0]["gain_share"]
        b = ref.compute(AT_400)["results"][0]["gain_share"]
        assert a == pytest.approx(b, rel=1e-12)


class TestTheYearlyCost:
    """Asked for on 06.12.2026: a more realistic default than 0.70 % a year. The contract's own 0.40 % (a
    replay of the contract on its funds' prices with it meets the portal's value) and 0.37 % at fund
    level: the insurer's statement for 2025, its fund-level costs over the year's average fund value
    (data/pension_compare/decision-log.md, 48). The funds' catalogue TER, 0.30 %, leaves part out."""

    def test_the_contract_and_its_funds(self):
        assert ref.BASE_YEARLY == 0.0077
        for p in ref.PRESETS:
            if p["key"] in ("zuz", "reg_now", "reg_contract"):
                assert p["yearly"] == ref.BASE_YEARLY

    def test_the_page_says_the_same(self):
        html = PAGE.read_text(encoding="utf-8")
        assert "0,70\u00a0%" not in html
        # the instruments' notes, the incomes' lead, the year table's lead, the simplifications
        assert html.count("0,77\u00a0%") == 4
        assert "0,77\u00a0% = 0,40\u00a0% за договор + 0,37\u00a0% за фонды" in html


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
        assert r["gross"] == r["capital"] * 0.0441 / 12

    def test_nothing_paid_gives_nothing(self):
        inp = copy.deepcopy(ref.DEFAULTS)
        inp["plan"]["years_pay"] = 0
        for r in ref.compute(inp)["results"]:
            assert (r["capital"], r["gross"], r["tax"], r["net"]) == (0.0, 0.0, 0.0, 0.0)


class TestTheIncomesInOldAge:
    """Asked for on 06.12.2026: the tax in one place, nothing hidden, and lines to add for any income
    a month (rent). The incomes besides the columns are lines; the old single number of «other
    pensions» mixed in the compared pensions themselves. Lines for a regular contribution or a
    Zuzahlung to the current contract came the same day and went again at Pavel's request: such money
    is a column."""

    PLAN = ref.DEFAULTS["plan"]

    def test_the_default_is_what_the_contract_holds(self):
        # one value on 31.12.2026 (asked for on 06.12.2026: no 2026 contributions to enter)
        assert ref.DEFAULTS["base"] == [{"kind": "kept", "value": 29_500.0}]
        r = ref.compute(ref.DEFAULTS)
        assert round(r["lines"][0]["gross"], 2) == 478.48   # 491.13 at 0.70 % a year (versions 1.4–1.6)
        assert round(r["base"], 2) == 3_752.52

    def test_the_kept_line_as_printed(self):
        line = ref.base_line(self.PLAN, {"kind": "kept", "value": 29_500.0})
        g = 1.07 * 0.9923   # the market less 0.77 % a year
        assert line["g"] == g and line["start"] == 29_500.0
        capital = 29_500.0
        for _ in range(37):   # no contributions from 2027: value × g^37
            capital *= g
        assert line["capital_nominal"] == capital
        assert line["capital"] == capital / line["deflator"]
        assert line["gross"] == line["capital"] * 0.0441 / 12
        assert [y["year"] for y in line["years"]] == list(range(2027, 2064))
        assert line["years"][-1]["capital"] == capital

    def test_only_what_the_contract_holds_and_other_incomes(self):
        # 06.12.2026: no lines for new contributions to the current contract, so nothing on the page
        # counts a compared contribution twice
        assert ref.BASE_KINDS == ("kept", "income")
        html = PAGE.read_text(encoding="utf-8")
        fields = re.search(r"const BL = \{(.*?)\n\};", html, re.S).group(1)
        assert re.findall(r"^  (\w+):", fields, re.M) == list(ref.BASE_KINDS)
        buttons = re.search(r"  blAdd: \{(.*?)\},\n", html).group(1)
        assert re.findall(r"(\w+): '", buttons) == list(ref.BASE_KINDS)

    def test_an_income_counts_as_entered(self):
        assert ref.base_line(self.PLAN, {"kind": "income", "monthly": 485.0}) == {"kind": "income", "gross": 485.0}

    def test_the_base_is_the_state_pension_and_every_line(self):
        inp = copy.deepcopy(ref.DEFAULTS)
        inp["base"] += [{"kind": "income", "monthly": 600.0}, {"kind": "income", "monthly": 250.5}]
        r = ref.compute(inp)
        total = r["grv"]
        for line in r["lines"]:
            total += line["gross"]
        assert r["base"] == total
        assert r["base_tax"] == ref.year_tax(total)
        for x in r["results"]:
            if x["kind"] == "ruerup":
                assert x["tax"] == (ref.year_tax(total + x["gross"])["total"] - r["base_tax"]["total"]) / 12

    def test_more_income_besides_raises_only_the_rurup_tax(self):
        low, high = ref.compute(ref.DEFAULTS), ref.compute(with_income(ref.DEFAULTS, 2_000.0))
        for a, b in zip(low["results"], high["results"]):
            assert a["gross"] == b["gross"]
            if a["kind"] == "etf":
                assert a["tax"] == b["tax"]
            else:
                assert b["tax"] > a["tax"]



class TestThePayout:
    """Asked for on 06.12.2026: the Rürup factor as the share of the capital paid out a year, like
    the ETF's withdrawal rate. The insurer quotes euros a month per 10,000 € of capital."""

    FACTORS = {0.0255: 21.25, 0.0441: 36.75, 0.047808: 39.84}   # guaranteed, realistic, declared

    def test_a_payout_is_the_insurers_factor_a_year(self):
        for rate, factor in self.FACTORS.items():
            assert 10_000 * rate / 12 == pytest.approx(factor, abs=1e-9)

    def test_the_pages_buttons_are_the_three_factors(self):
        html = PAGE.read_text(encoding="utf-8")
        buttons = [float(x) / 100 for x in re.search(r"const PAYOUTS = \[([^\]]+)\]", html).group(1).split(",")]
        assert buttons == pytest.approx(list(self.FACTORS), abs=1e-15)

    def test_every_rurup_preset_and_line_pays_the_realistic_rate(self):
        assert ref.BASE_PAYOUT == 0.0441
        for p in ref.PRESETS:
            assert p["payout"] == (0.0441 if p["kind"] == "ruerup" else 0.0)

    def test_the_pension_is_the_capital_times_the_rate(self):
        for r in ref.compute(ref.DEFAULTS)["results"]:
            rate = 0.035 if r["kind"] == "etf" else 0.0441
            assert r["gross"] == r["capital"] * rate / 12

# ---- the page's JavaScript against the reference ----

def random_line(rng: random.Random, years_total: int) -> dict:
    kind = rng.choice(ref.BASE_KINDS)
    if kind == "kept":
        return {"kind": kind, "value": round(rng.uniform(0, 100_000), 2)}
    return {"kind": kind, "monthly": round(rng.uniform(0, 3_000), 2)}


def random_input(rng: random.Random) -> dict:
    years_total = rng.randint(1, 45)
    inst = []
    for _ in range(rng.randint(1, 5)):
        kind = rng.choice(["etf", "ruerup"])
        inst.append({"kind": kind, "entry": round(rng.uniform(0, 0.25), 4), "av": rng.choice(ref.AV_MODES),
                     "yearly": round(rng.uniform(0, 0.02), 5), "withdrawal": round(rng.uniform(0.01, 0.06), 4),
                     "payout": round(rng.uniform(0.01, 0.07), 5)})
    return {
        "plan": {"own": rng.choice([0.0, 50.0, round(rng.uniform(1, 3_000), 2)]),
                 "years_pay": rng.randint(0, years_total), "years_total": years_total,
                 "market": round(rng.uniform(-0.05, 0.12), 4), "inflation": round(rng.uniform(0, 0.05), 4),
                 "refund": round(rng.uniform(0, 0.6), 4)},
        "state": {"points": round(rng.uniform(0, 2.2), 3), "years_before": rng.randint(0, 20),
                  "years_from": rng.randint(0, 45)},
        "base": [random_line(rng, years_total) for _ in range(rng.randint(0, 4))],
        "instruments": inst,
    }


def run_js(request: dict) -> dict:
    html = PAGE.read_text(encoding="utf-8")
    model = re.search(r'<script id="model">(.*?)</script>', html, re.S).group(1)
    harness = """
const req = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const {BASE_KINDS, BASE_YEARLY, BASE_PAYOUT, KEPT, AV_TIERS, AV_NOW, FIRST_YEAR, DEDUCTIONS, RENTENWERT} = MODEL;
process.stdout.write(JSON.stringify({defaults: MODEL.DEFAULTS, presets: MODEL.PRESETS,
  constants: {BASE_KINDS, BASE_YEARLY, BASE_PAYOUT, KEPT, AV_TIERS, AV_NOW, FIRST_YEAR, DEDUCTIONS, RENTENWERT},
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
    every_kind = copy.deepcopy(ref.DEFAULTS)
    every_kind["base"] += [{"kind": "income", "monthly": 600.0}]
    cases = [ref.DEFAULTS, leave_at_50(ref.DEFAULTS), BOARD, every_kind] + [random_input(rng) for _ in range(300)]
    return cases, run_js({"cases": cases})


@needs_node
class TestJavaScriptModel:
    def test_the_defaults_and_presets_are_the_references(self, run):
        _, js = run
        assert js["defaults"] == ref.DEFAULTS
        assert js["presets"] == ref.PRESETS
        assert js["constants"] == {
            "BASE_KINDS": list(ref.BASE_KINDS), "BASE_YEARLY": ref.BASE_YEARLY,
            "BASE_PAYOUT": ref.BASE_PAYOUT, "KEPT": ref.KEPT, "AV_TIERS": [list(t) for t in ref.AV_TIERS],
            "AV_NOW": ref.AV_NOW, "FIRST_YEAR": ref.FIRST_YEAR, "DEDUCTIONS": ref.DEDUCTIONS, "RENTENWERT": ref.RENTENWERT}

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
