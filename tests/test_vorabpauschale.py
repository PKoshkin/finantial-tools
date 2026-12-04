"""The Vorabpauschale of §18 InvStG on an accumulating fund.

The rule, in the model's terms: the deemed income of a year is 70% of the
Basiszins on the value the year opened with, a twelfth less for every full
month before a purchase, never more than the year's actual gain; its tax is
debited the following January and the deemed income joins the cost basis.

The 2026 figure: the Bundesbank's Basiszins of 3.20% (BMF letter of January
2026) gives a deemed yield of 2.24%. On 10,000 EUR held all year that is
224 EUR of Vorabpauschale, 156.80 EUR after the 30% Teilfreistellung, and
41.36 EUR of Abgeltungsteuer with Soli — the worked example every broker
publishes for the year.
"""

import pytest

from src.model import Etf, FinancialModel, Salary, Spending

RATE = 0.7 * 0.032
TAX = 0.26375 * 0.7


def run(*components, years):
    return FinancialModel(list(components), years=years).run().set_index("year")


def portfolio(**changes):
    params = dict(initial_capital=10_000.0, yearly_return_rate=0.07, tax_rate=TAX,
                  vorabpauschale_rate=RATE)
    params.update(changes)
    return Etf(**params)


class TestTheRule:
    def test_the_published_example(self):
        frame = run(portfolio(), years=1)
        assert frame.loc[1, "etf.yearly_vorabpauschale"] == pytest.approx(224.0)
        assert frame.loc[1, "etf.vorabpauschale_tax_due"] == pytest.approx(41.36, abs=0.005)

    def test_it_joins_the_cost_basis(self):
        frame = run(portfolio(), years=1)
        assert frame.loc[1, "etf.cost_basis"] == pytest.approx(10_224.0)

    def test_a_purchase_counts_from_its_month(self):
        # 100 EUR on the first of every month: twelve twelfths for January's,
        # one for December's — 78 twelfths of 100 EUR.
        frame = run(Salary(monthly_amount=100.0), portfolio(), years=1)
        deemed = RATE * (10_000.0 + 100.0 * 78.0 / 12.0)
        assert frame.loc[1, "etf.yearly_vorabpauschale"] == pytest.approx(deemed)

    def test_never_more_than_the_gain(self):
        frame = run(portfolio(yearly_return_rate=0.01), years=1)
        assert frame.loc[1, "etf.yearly_vorabpauschale"] == pytest.approx(100.0)

    @pytest.mark.parametrize("rate", [0.0, -0.05])
    def test_nothing_without_a_gain(self, rate):
        frame = run(portfolio(yearly_return_rate=rate), years=2)
        assert (frame["etf.yearly_vorabpauschale"] == 0.0).all()
        assert (frame["etf.vorabpauschale_tax_due"] == 0.0).all()
        assert frame.loc[2, "etf.cost_basis"] == 10_000.0

    def test_switched_off_by_default(self):
        plain = run(Etf(initial_capital=10_000.0, yearly_return_rate=0.07, tax_rate=TAX), years=3)
        assert (plain["etf.yearly_vorabpauschale"] == 0.0).all()
        assert plain.loc[3, "etf.cost_basis"] == 10_000.0


class TestTheCash:
    def test_the_tax_is_debited_next_january(self):
        salary = Salary(monthly_amount=1_000.0)
        frame = run(salary, portfolio(), years=2)
        due = frame.loc[1, "etf.vorabpauschale_tax_due"]
        # Eleven full months and a January that is short by the tax.
        assert frame.loc[2, "monthly_leftover"] == pytest.approx(1_000.0 - due / 12.0)
        assert frame.loc[1, "monthly_leftover"] == pytest.approx(1_000.0)

    def test_the_year_it_accrues_it_changes_no_wealth(self):
        # The tax still to be debited and the stepped-up basis cancel.
        with_it = run(portfolio(), years=1)
        without = run(portfolio(vorabpauschale_rate=0.0), years=1)
        assert with_it.loc[1, "etf.capital"] == without.loc[1, "etf.capital"]
        assert with_it.loc[1, "etf.capital_after_tax"] == pytest.approx(
            without.loc[1, "etf.capital_after_tax"]
        )

    def test_a_sale_does_not_tax_the_same_gain_twice(self):
        # Sold right after the first year: the tax paid in advance plus the
        # tax at sale is the tax on the whole gain.
        frame = run(portfolio(), years=1)
        gain = frame.loc[1, "etf.capital"] - 10_000.0
        at_sale = (frame.loc[1, "etf.capital"] - frame.loc[1, "etf.cost_basis"]) * TAX
        assert at_sale + frame.loc[1, "etf.vorabpauschale_tax_due"] == pytest.approx(gain * TAX)

    def test_what_the_advance_costs_over_decades(self):
        # Paying part of the tax every January instead of at sale costs the
        # growth on it: about a tenth of the after-tax wealth after 37 years
        # at 7%, with the portfolio paying its own tax.
        years = 37
        with_it = run(portfolio(), years=years)
        without = run(portfolio(vorabpauschale_rate=0.0), years=years)
        ratio = with_it.loc[years, "etf.capital_after_tax"] / without.loc[years, "etf.capital_after_tax"]
        assert 0.86 < ratio < 0.93

    def test_sold_units_owe_none(self):
        # A year that sells half of the opening holding in January owes the
        # advance on the half it still holds.
        frame = run(portfolio(), years=1)
        whole = frame.loc[1, "etf.yearly_vorabpauschale"]
        drained = FinancialModel(
            [Salary(monthly_amount=0.0), portfolio(yearly_withdrawal_rate=0.5)], years=1
        ).run().set_index("year")
        assert drained.loc[1, "etf.yearly_vorabpauschale"] == pytest.approx(whole / 2.0)


class TestValidation:
    def test_the_rate_is_a_share(self):
        with pytest.raises(ValueError):
            Etf(vorabpauschale_rate=1.0)
        with pytest.raises(ValueError):
            Etf(vorabpauschale_rate=-0.01)


class TestTheGainCap:
    def test_gains_a_sale_already_realized_are_not_deemed_again(self):
        # 1% growth, then half the holding is withdrawn at the year end. The
        # withdrawal is taxed on its own 500 EUR of gain; the advance is owed
        # on the 500 EUR the remaining half gained — not on the whole 1,000.
        frame = run(Etf(initial_capital=100_000.0, yearly_return_rate=0.01, tax_rate=TAX,
                        vorabpauschale_rate=RATE, yearly_withdrawal_rate=0.5), years=1)
        assert frame.loc[1, "etf.yearly_withdrawal_gross"] == pytest.approx(50_500.0)
        assert frame.loc[1, "etf.yearly_vorabpauschale"] == pytest.approx(500.0)
        assert frame.loc[1, "etf.cost_basis"] == pytest.approx(50_500.0)
        assert frame.loc[1, "etf.cost_basis"] <= frame.loc[1, "etf.capital"] + 1e-9

    def test_monthly_sales_at_a_low_return(self):
        # The same with a sink that sells every month to pay bills: the cap
        # is the growth of what is still held at the end.
        frame = run(Salary(monthly_amount=0.0), Spending(monthly_amount=1_000.0),
                    Etf(initial_capital=100_000.0, yearly_return_rate=0.01, tax_rate=TAX,
                        vorabpauschale_rate=RATE), years=2)
        for year in (1, 2):
            surviving = frame.loc[year, "etf.capital"] / 1.01
            assert frame.loc[year, "etf.yearly_vorabpauschale"] == pytest.approx(0.01 * surviving)

    def test_a_purchase_counts_with_what_it_gained(self):
        # 1,000 EUR bought every month of a 1% year: the deemed yield on the
        # purchases is more than they gained, so the gain is the advance.
        fund = Etf(yearly_return_rate=0.01, tax_rate=TAX, vorabpauschale_rate=RATE, name="fund",
                   monthly_investment=1_000.0)
        frame = run(Salary(monthly_amount=1_000.0), fund, Etf.cash(0.0, name="cash"), years=1)
        gained = frame.loc[1, "fund.capital"] - 12_000.0
        assert 0.0 < gained < RATE * 1_000.0 * 78.0 / 12.0
        assert frame.loc[1, "fund.yearly_vorabpauschale"] == pytest.approx(gained)
