"""Fund income at assessment: the Sparer-Pauschbetrag and the Günstigerprüfung.

A broker withholds 26.375% on every taxable euro of fund income. The
assessment frees the first 1,000 EUR per person (§20 Abs. 9 EStG) and taxes
the rest with the other income instead, where that costs less (§32d Abs. 6)
— which it does for anyone without a wage. A portfolio with `taxable_share`
set reports its income, and the difference comes back with the July
settlement.
"""

import pytest

from src.model import (
    Earner,
    Etf,
    FinancialModel,
    GermanHousehold,
    PrivateHealthInsurance,
    Salary,
    Spending,
    TaxSystem,
)
from src.model.german_tax import income_tax

SYSTEM = TaxSystem()
TAX = 0.26375 * 0.7
RATE = 0.7 * 0.032


def portfolio(**changes):
    # A holding that takes no new money, so its Vorabpauschale is the plain
    # rate on what the year opened with; the wage goes to a cash account,
    # which also pays the January debit.
    params = dict(initial_capital=1_000_000.0, yearly_return_rate=0.07, tax_rate=TAX,
                  vorabpauschale_rate=RATE, taxable_share=0.7, monthly_investment=0.0, name="fund")
    params.update(changes)
    return Etf(**params)


def run(*components, years, gross=200_000.0, joint=False, earners=1):
    household = GermanHousehold(
        earners=tuple(Earner(monthly_gross=gross / 12.0) for _ in range(earners)),
        joint=joint or earners == 2,
        tax_classes="IV/IV",
    )
    parts = [household, *components]
    if all(getattr(part, "monthly_investment", None) == 0.0 or not isinstance(part, Etf) for part in parts):
        parts.append(Etf.cash(10_000.0, name="cash"))
    return FinancialModel(parts, years=years).run().set_index("year")


class TestTheSparerPauschbetrag:
    def test_a_high_earner_gets_the_allowance_back_and_nothing_else(self):
        frame = run(portfolio(), years=2)
        # 22,400 EUR of Vorabpauschale, 15,680 taxable, 4,135.60 debited in
        # January of year 2 — of which the first 1,000 EUR were not owed.
        assert frame.loc[1, "fund.vorabpauschale_tax_due"] == pytest.approx(4_135.60)
        assert frame.loc[1, "household.yearly_capital_tax_refund"] == 0.0
        assert frame.loc[2, "household.yearly_capital_tax_refund"] == pytest.approx(263.75)

    def test_jointly_it_is_doubled(self):
        frame = run(portfolio(), years=2, gross=100_000.0, earners=2)
        assert frame.loc[2, "household.yearly_capital_tax_refund"] == pytest.approx(527.50)

    def test_it_lowers_the_assessment(self):
        plain = run(portfolio(taxable_share=None), years=2)
        frame = run(portfolio(), years=2)
        assert frame.loc[2, "household.yearly_assessed_tax"] == pytest.approx(
            plain.loc[2, "household.yearly_assessed_tax"] - 263.75
        )
        assert plain.loc[2, "household.yearly_capital_tax_refund"] == 0.0


class TestTheGuenstigerpruefung:
    def test_without_a_wage_the_personal_rate_wins(self):
        frame = run(portfolio(), years=2, gross=0.0)
        system = SYSTEM.for_year(1)  # debited, and assessed, in year 2
        # With no other income even the Sonderausgaben-Pauschbetrag comes off it.
        charged = 15_680.0 - 1_000.0 - system.special_expenses_allowance
        personal = income_tax(charged, system)
        assert 0.0 < personal < 500.0
        assert frame.loc[2, "household.yearly_capital_tax_refund"] == pytest.approx(4_135.60 - personal)

    def test_sales_count_like_the_vorabpauschale(self):
        # No wage and 3,000 EUR a month to pay: the sink sells at a gain.
        sink = Etf(initial_capital=500_000.0, yearly_return_rate=0.07, tax_rate=TAX, taxable_share=0.7)
        frame = run(Spending(monthly_amount=3_000.0), sink, years=2, gross=0.0)
        withheld = frame.loc[1, "etf.yearly_sale_tax"]
        assert withheld > 0.0
        taxable = withheld / 0.26375
        # A first year's gains stay under the Grundfreibetrag: all of it comes back.
        personal = income_tax(max(taxable - 1_000.0, 0.0), SYSTEM)
        assert personal == 0.0
        assert frame.loc[1, "household.yearly_capital_tax_refund"] == pytest.approx(withheld - personal)
        # It arrives with the next July settlement.
        assert frame.loc[2, "household.yearly_refund_received"] == pytest.approx(withheld - personal)

    def test_a_small_income_is_free_altogether(self):
        frame = run(portfolio(initial_capital=50_000.0), years=2, gross=0.0)
        # 1,120 EUR of Vorabpauschale, 784 taxable: under the allowance.
        due = frame.loc[1, "fund.vorabpauschale_tax_due"]
        assert frame.loc[2, "household.yearly_capital_tax_refund"] == pytest.approx(due)


class TestUnusedDeductions:
    def test_a_premium_the_wage_could_not_absorb_offsets_the_fund_income(self):
        # No wage and a private premium of 7,200 EUR a year to deduct: the
        # 14,680 EUR of fund income are taxed as 14,680 less what the premium
        # and the Pauschbetrag leave of it.
        contract = PrivateHealthInsurance(monthly_premium=600.0, monthly_care_premium=60.0,
                                          deductible_share=0.9, yearly_increase_rate=0.0)
        household = GermanHousehold(earners=(Earner(monthly_gross=0.0, private_health=contract),), joint=False)
        parts = [household, portfolio(), Etf.cash(30_000.0, name="cash")]
        frame = FinancialModel(parts, years=2).run().set_index("year")
        system = SYSTEM.for_year(1)
        deductions = (0.9 * 600.0 + 60.0) * 12 + system.special_expenses_allowance
        personal = income_tax(15_680.0 - 1_000.0 - deductions, system)
        assert personal == 0.0
        assert frame.loc[2, "household.yearly_capital_tax_refund"] == pytest.approx(4_135.60)

    def test_they_shrink_a_larger_income(self):
        contract = PrivateHealthInsurance(monthly_premium=600.0, monthly_care_premium=60.0,
                                          deductible_share=0.9, yearly_increase_rate=0.0)
        household = GermanHousehold(earners=(Earner(monthly_gross=0.0, private_health=contract),), joint=False)
        parts = [household, portfolio(initial_capital=3_000_000.0), Etf.cash(60_000.0, name="cash")]
        frame = FinancialModel(parts, years=2).run().set_index("year")
        system = SYSTEM.for_year(1)
        deductions = (0.9 * 600.0 + 60.0) * 12 + system.special_expenses_allowance
        withheld = 3 * 4_135.60
        personal = income_tax(3 * 15_680.0 - 1_000.0 - deductions, system)
        assert personal > 0.0
        assert frame.loc[2, "household.yearly_capital_tax_refund"] == pytest.approx(withheld - personal, abs=1.0)


class TestTheSwitch:
    def test_left_out_nothing_is_reported(self):
        frame = run(portfolio(taxable_share=None), years=2, gross=0.0)
        assert (frame["household.yearly_capital_tax_refund"] == 0.0).all()

    def test_it_needs_a_taxpayer(self):
        with pytest.raises(ValueError, match="GermanHousehold"):
            FinancialModel(
                [Salary(monthly_amount=1_000.0), Etf(tax_rate=TAX, taxable_share=0.7)], years=1
            )

    def test_the_share_is_a_share(self):
        with pytest.raises(ValueError):
            Etf(taxable_share=0.0)
        with pytest.raises(ValueError):
            Etf(taxable_share=1.5)
