"""From a pot or a pension to money to live on."""

import pytest

from src.model.retirement_income import (
    ABGELTUNGSTEUER,
    annuity_factor,
    average_real_income,
    capital_gains_rate,
    gompertz_survival,
    indexed_equivalent,
    life_expectancy,
    withdrawal_plan,
)

TAX = ABGELTUNGSTEUER * 0.7


class TestCapitalGainsRate:
    def test_the_flat_rate_with_the_teilfreistellung(self):
        assert capital_gains_rate(0.42) == pytest.approx(0.26375 * 0.7)
        assert capital_gains_rate(0.30) == pytest.approx(0.26375 * 0.7)

    def test_a_lower_personal_rate_wins(self):
        assert capital_gains_rate(0.20) == pytest.approx(0.14)
        assert capital_gains_rate(0.0) == 0.0

    def test_validation(self):
        with pytest.raises(ValueError):
            capital_gains_rate(1.0)


class TestWithdrawalPlan:
    def test_a_share_of_the_starting_capital(self):
        plan = withdrawal_plan(100_000.0, 100_000.0, withdrawal_rate=0.035, yearly_return_rate=0.0, years=3)
        assert [entry.gross for entry in plan] == pytest.approx([3_500.0] * 3)
        assert plan[-1].capital == pytest.approx(100_000.0 - 3 * 3_500.0)
        assert plan[0].net == pytest.approx(3_500.0)

    def test_raised_with_inflation(self):
        plan = withdrawal_plan(100_000.0, 100_000.0, withdrawal_rate=0.04, yearly_return_rate=0.05,
                               yearly_inflation_rate=0.02, years=3)
        assert [entry.gross for entry in plan] == pytest.approx([4_000.0, 4_080.0, 4_161.6])
        assert [entry.real_net for entry in plan] == pytest.approx([4_000.0] * 3)

    def test_the_gain_share_of_each_sale_is_taxed(self):
        # A basis of zero: every euro sold is gain.
        plan = withdrawal_plan(100_000.0, 0.0, withdrawal_rate=0.035, yearly_return_rate=0.07,
                               tax_rate=TAX, years=2)
        assert plan[0].sale_tax == pytest.approx(3_500.0 * TAX)
        assert plan[0].net == pytest.approx(3_500.0 * (1.0 - TAX))

    def test_a_fresh_pot_is_taxed_on_little_at_first(self):
        plan = withdrawal_plan(100_000.0, 100_000.0, withdrawal_rate=0.035, yearly_return_rate=0.07,
                               tax_rate=TAX, years=25)
        assert plan[0].sale_tax < 0.02 * plan[0].gross
        assert plan[-1].sale_tax > plan[0].sale_tax
        assert plan[0].net > plan[-1].real_net

    def test_it_runs_out(self):
        plan = withdrawal_plan(10_000.0, 10_000.0, withdrawal_rate=0.5, yearly_return_rate=0.0, years=3)
        assert [entry.gross for entry in plan] == pytest.approx([5_000.0, 5_000.0, 0.0])
        assert plan[1].capital == pytest.approx(0.0, abs=1e-9)

    def test_the_portfolio_pays_its_own_vorabpauschale(self):
        kwargs = dict(withdrawal_rate=0.035, yearly_return_rate=0.07, tax_rate=TAX, years=20)
        plain = withdrawal_plan(100_000.0, 20_000.0, **kwargs)
        advanced = withdrawal_plan(100_000.0, 20_000.0, vorabpauschale_rate=0.0224, **kwargs)
        # Nothing is due in the first year, and the income is never cut by it.
        assert advanced[0].advance_tax == 0.0
        assert advanced[0].net == pytest.approx(plain[0].net)
        assert advanced[1].advance_tax == pytest.approx(
            0.0224 * min(100_000.0, advanced[0].capital / 1.07) * TAX
        )
        # It costs capital instead, and steps the basis up, so later sales are taxed less.
        assert advanced[-1].capital < plain[-1].capital
        assert advanced[-1].sale_tax < plain[-1].sale_tax

    def test_the_last_advance_is_still_owed(self):
        plan = withdrawal_plan(500_000.0, 200_000.0, withdrawal_rate=0.0, yearly_return_rate=0.06,
                               tax_rate=TAX, vorabpauschale_rate=0.0224, years=1)
        assert plan[0].advance_tax_due == pytest.approx(0.0224 * 500_000.0 * TAX)
        assert plan[0].cost_basis == pytest.approx(200_000.0 + 0.0224 * 500_000.0)

    def test_the_advance_is_capped_at_what_the_holding_gained(self):
        plan = withdrawal_plan(100_000.0, 50_000.0, withdrawal_rate=0.0, yearly_return_rate=0.01,
                               tax_rate=TAX, vorabpauschale_rate=0.0224, years=1)
        assert plan[0].advance_tax_due == pytest.approx(1_000.0 * TAX)

    def test_the_average_income(self):
        plan = withdrawal_plan(100_000.0, 100_000.0, withdrawal_rate=0.04, yearly_return_rate=0.05,
                               yearly_inflation_rate=0.02, years=10)
        assert average_real_income(plan) == pytest.approx(4_000.0)
        assert average_real_income(plan, years=5) == pytest.approx(4_000.0)
        with pytest.raises(ValueError):
            average_real_income([])

    def test_validation(self):
        with pytest.raises(ValueError):
            withdrawal_plan(-1.0, 0.0, withdrawal_rate=0.03, yearly_return_rate=0.05)
        with pytest.raises(ValueError):
            withdrawal_plan(1.0, 0.0, withdrawal_rate=1.5, yearly_return_rate=0.05)


class TestAnnuities:
    @staticmethod
    def certain(years):
        return lambda age, elapsed: 1.0 if elapsed < years else 0.0

    def test_a_certain_term_without_interest(self):
        assert annuity_factor(67, yearly_discount_rate=0.0, survival=self.certain(20)) == pytest.approx(20.0)

    def test_growth_at_the_discount_rate_cancels_within_a_year(self):
        level = annuity_factor(67, yearly_discount_rate=0.0, survival=self.certain(10))
        rising = annuity_factor(67, yearly_discount_rate=0.03, yearly_increase_rate=0.03,
                                survival=self.certain(10))
        # The step comes once a year, the discount every month: just under par.
        assert 0.98 * level < rising < level

    def test_the_default_lifetime(self):
        assert life_expectancy(67, gompertz_survival()) == pytest.approx(20.8, abs=0.1)
        assert life_expectancy(67, gompertz_survival(modal_age=95.0)) > 23.0

    def test_survival_falls_from_one(self):
        survival = gompertz_survival()
        assert survival(67, 0.0) == 1.0
        assert 0.0 < survival(67, 30.0) < survival(67, 10.0) < 1.0
        with pytest.raises(ValueError):
            gompertz_survival(spread=0.0)

    def test_a_level_pension_restated_as_an_indexed_one(self):
        # 4.87% of the capital for life, never raised, against 2% inflation
        # at the insurer's 3%: worth a pension that starts a fifth lower.
        indexed = indexed_equivalent(4.87, age=67, yearly_inflation_rate=0.02, yearly_discount_rate=0.03)
        assert indexed == pytest.approx(3.96, abs=0.03)

    def test_a_pension_that_already_follows_prices_stays(self):
        same = indexed_equivalent(100.0, age=67, yearly_inflation_rate=0.02,
                                  yearly_discount_rate=0.03, yearly_increase_rate=0.02)
        assert same == pytest.approx(100.0)
