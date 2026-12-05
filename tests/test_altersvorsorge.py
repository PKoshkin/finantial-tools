"""The Altersvorsorgedepot against the law that creates it.

Source: the Altersvorsorgereformgesetz of 26.05.2026 (BGBl. 2026 I Nr. 156),
in force for contribution years from 2027. Its §84 EStG pays 50 cents on
each of the first 360 EUR of own contributions and 25 cents on each euro
from there to 1,800 EUR — 540 EUR at most, nothing under 120 EUR — and its
§10a lets the saver deduct the contributions to that ceiling plus the
Zulage. The Günstigerprüfung is the Riester one: the tax is computed with
the deduction and raised by the Zulage, and the deduction only stands if
that is less than the tax without it.

Worked from the statute for 1,800 EUR of own contributions: a Zulage of
540 EUR and a deduction of 2,340 EUR. At 42% the deduction saves 982.80
EUR, 442.80 more than the Zulage, and with the 5.5% Soli on that the
refund is 467.15 EUR; at 30% without Soli it is 162.00 EUR.
"""

import pytest

from src.model import (
    AltersvorsorgeDepot,
    Altersvorsorgezulage,
    Earner,
    Etf,
    FinancialModel,
    GermanHousehold,
    Salary,
    TaxSystem,
)
from src.model.german_tax import assessed_tax

SYSTEM = TaxSystem()


def household(yearly_gross=200_000.0):
    return GermanHousehold(earners=(Earner(monthly_gross=yearly_gross / 12.0),), joint=False)


def depot(**changes):
    params = dict(monthly_contribution=150.0, contribution_months=12, deferral_months=12)
    params.update(changes)
    return AltersvorsorgeDepot(**params)


def run(*components, years, gross=200_000.0):
    parts = [household(gross), *components, Etf()]
    return FinancialModel(parts, years=years).run().set_index("year")


class TestTheZulage:
    @pytest.mark.parametrize(
        "own, zulage",
        [(0.0, 0.0), (119.99, 0.0), (120.0, 60.0), (360.0, 180.0), (1_000.0, 340.0),
         (1_800.0, 540.0), (2_500.0, 540.0)],
    )
    def test_the_statutory_formula(self, own, zulage):
        assert Altersvorsorgezulage().amount(own) == pytest.approx(zulage)

    def test_what_may_be_deducted(self):
        assert Altersvorsorgezulage().deductible(1_800.0) == pytest.approx(2_340.0)
        assert Altersvorsorgezulage().deductible(2_500.0) == pytest.approx(2_340.0)
        assert Altersvorsorgezulage().deductible(1_000.0) == pytest.approx(1_340.0)


class TestTheAssessment:
    def test_the_refund_at_the_top_rate(self):
        plain = run(years=1)
        frame = run(depot(), years=1)
        saved = plain.loc[1, "household.yearly_assessed_tax"] - frame.loc[1, "household.yearly_assessed_tax"]
        assert saved == pytest.approx(467.15, abs=1.5)
        assert frame.loc[1, "household.yearly_altersvorsorge_deduction"] == pytest.approx(2_340.0)
        assert frame.loc[1, "altersvorsorge.yearly_allowance"] == pytest.approx(540.0)

    def test_the_added_back_zulage_carries_the_soli(self):
        zve = 150_000.0
        favoured = assessed_tax(zve - 2_340.0, SYSTEM, joint=False, n_children=0, addback=540.0)
        without = assessed_tax(zve, SYSTEM, joint=False, n_children=0)
        assert without.income_tax - favoured.income_tax == pytest.approx(442.80, abs=1.0)
        assert without.solidarity - favoured.solidarity == pytest.approx(24.35, abs=0.1)

    def test_at_a_low_rate_the_zulage_is_all_there_is(self):
        # 22,000 EUR gross: the deduction would save less than 540 EUR.
        plain = run(years=1, gross=22_000.0)
        frame = run(depot(), years=1, gross=22_000.0)
        assert frame.loc[1, "household.yearly_assessed_tax"] == plain.loc[1, "household.yearly_assessed_tax"]
        assert frame.loc[1, "household.yearly_altersvorsorge_deduction"] == 0.0
        assert frame.loc[1, "altersvorsorge.yearly_allowance"] == pytest.approx(540.0)

    def test_it_needs_a_taxpayer(self):
        with pytest.raises(ValueError, match="GermanHousehold"):
            FinancialModel([Salary(monthly_amount=3_000.0), depot(), Etf()], years=1)


class TestTheAccount:
    def test_the_zulage_arrives_the_next_may(self):
        frame = run(depot(), years=2)
        assert frame.loc[1, "altersvorsorge.capital"] == pytest.approx(1_800.0)
        assert frame.loc[1, "altersvorsorge.cumulative_allowances"] == 0.0
        assert frame.loc[2, "altersvorsorge.capital"] == pytest.approx(2_340.0)
        assert frame.loc[2, "altersvorsorge.cumulative_allowances"] == pytest.approx(540.0)

    def test_the_contribution_leaves_the_sink(self):
        plain = run(years=1)
        frame = run(depot(), years=1)
        assert frame.loc[1, "etf_capital"] == pytest.approx(plain.loc[1, "etf_capital"] - 1_800.0)
        assert frame.loc[1, "monthly_leftover"] == plain.loc[1, "monthly_leftover"]

    def test_growth_and_the_providers_charge(self):
        account = depot(monthly_contribution=1_000.0, contribution_months=1, deferral_months=11,
                        yearly_return_rate=0.07, yearly_cost_rate=0.012)
        frame = run(account, years=1)
        step = (1.0 + 0.07) ** (1.0 / 12.0) * (1.0 - 0.001)
        assert frame.loc[1, "altersvorsorge.capital"] == pytest.approx(1_000.0 * step**11)

    def test_a_later_start(self):
        frame = run(depot(start_delay_months=12, deferral_months=0), years=2)
        assert frame.loc[1, "altersvorsorge.yearly_contributions"] == 0.0
        assert frame.loc[2, "altersvorsorge.yearly_contributions"] == pytest.approx(1_800.0)
        assert frame.loc[2, "household.yearly_altersvorsorge_deduction"] == pytest.approx(2_340.0)

    def test_nothing_inside_is_taxed(self):
        frame = run(depot(yearly_return_rate=0.07), years=2)
        plain = run(years=2)
        # Year 2 pays nothing in and takes nothing out: the same tax as without it.
        assert frame.loc[2, "household.yearly_assessed_tax"] == plain.loc[2, "household.yearly_assessed_tax"]


class TestThePayoutPlan:
    def plan(self, **changes):
        return depot(deferral_months=0, payout_months=24, **changes)

    def test_the_remaining_capital_over_the_remaining_months(self):
        frame = run(self.plan(), years=4)
        # 1,800 EUR paid in, the Zulage of 540 EUR joins in May of year 2.
        early = 1_800.0 / 24.0
        late = (1_800.0 - 4 * early + 540.0) / 20.0
        assert frame.loc[2, "altersvorsorge.yearly_payout"] == pytest.approx(4 * early + 8 * late)
        assert frame.loc[3, "altersvorsorge.yearly_payout"] == pytest.approx(12 * late)
        assert frame.loc[3, "altersvorsorge.capital"] == pytest.approx(0.0, abs=1e-9)
        assert frame.loc[4, "altersvorsorge.yearly_payout"] == 0.0
        total = frame["altersvorsorge.yearly_payout"].sum()
        assert total == pytest.approx(1_800.0 + 540.0)

    def test_the_payments_rise_with_the_return(self):
        frame = run(self.plan(yearly_return_rate=0.07), years=3)
        assert frame.loc[3, "altersvorsorge.yearly_payout"] > frame.loc[2, "altersvorsorge.yearly_payout"]

    def test_the_payout_is_taxed_in_full(self):
        plain = run(years=3)
        frame = run(self.plan(), years=3)
        assert frame.loc[3, "household.yearly_pension_income"] == pytest.approx(
            frame.loc[3, "altersvorsorge.yearly_payout"]
        )
        extra = frame.loc[3, "household.yearly_assessed_tax"] - plain.loc[3, "household.yearly_assessed_tax"]
        taxable = frame.loc[3, "altersvorsorge.yearly_payout"] - 102.0
        assert extra == pytest.approx(taxable * 0.42 * 1.055, abs=2.0)

    def test_a_zulage_that_comes_after_the_plan_is_paid_out_too(self):
        # Contributions from July of year 1 to June of year 2, six payouts to
        # December of year 2: the Zulage for year 1 arrives in May of year 2,
        # inside the saving phase, the one for year 2 in May of year 3, after
        # the plan has ended. Both are paid out: 1,800 + 2 * 315.
        frame = run(depot(start_delay_months=6, deferral_months=0, payout_months=6), years=3)
        assert frame.loc[2, "altersvorsorge.yearly_allowance"] == pytest.approx(315.0)
        assert frame.loc[3, "altersvorsorge.yearly_payout"] == pytest.approx(315.0)
        assert frame["altersvorsorge.yearly_payout"].sum() == pytest.approx(1_800.0 + 630.0)
        assert frame.loc[3, "household.yearly_pension_income"] == pytest.approx(315.0)

    def test_the_capital_the_plan_started_from(self):
        frame = run(depot(deferral_months=12, payout_months=12), years=3)
        assert frame.loc[3, "altersvorsorge.capital_at_payout_start"] == pytest.approx(2_340.0)


class TestValidation:
    def test_more_than_the_ceiling_is_refused(self):
        with pytest.raises(ValueError, match="ceiling"):
            depot(monthly_contribution=151.0)
        depot(monthly_contribution=1_800.0, contribution_months=1)

    @pytest.mark.parametrize(
        "changes",
        [dict(contribution_months=0), dict(deferral_months=-1), dict(start_delay_months=-1),
         dict(payout_months=0), dict(allowance_month=13), dict(yearly_cost_rate=1.0)],
    )
    def test_bad_terms_are_refused(self, changes):
        with pytest.raises(ValueError):
            depot(**changes)
