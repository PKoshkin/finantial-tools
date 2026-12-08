"""What a rental flat's plain yearly figures leave out.

A rent that steps up for a few years and then follows the market, a single
large bill, a second loan next to the mortgage — and the plain one-off
payment used to take the same money out of a comparison world.
"""

import pytest

from src.model import (
    Earner,
    Etf,
    FinancialModel,
    GermanHousehold,
    InvestmentProperty,
    Loan,
    Mortgage,
    OneOffCost,
    OneOffSpending,
    OperatingCosts,
    RentalTaxation,
    Salary,
)


def household():
    return GermanHousehold(earners=(Earner(monthly_gross=200_000 / 12.0),), joint=False)


def flat(**changes):
    params = dict(price=300_000.0, monthly_rental_income=1_000.0,
                  mortgage=Mortgage(interest_rate=0.04, down_payment_rate=0.2, fees_rate=0.1,
                                    yearly_repayment_rate=0.02))
    params.update(changes)
    return InvestmentProperty(**params)


def run(*components, years):
    return FinancialModel(list(components), years=years).run().set_index("year")


class TestRentSteps:
    def test_the_steps_then_the_long_run_rate(self):
        stepped = flat(yearly_rental_income_increase_rate=0.02, rental_increase_steps=((2, 0.10),))
        frame = run(Salary(monthly_amount=5_000.0), stepped, Etf(initial_capital=200_000.0), years=4)
        rents = [frame.loc[year, "flat.monthly_rental_income"] for year in (1, 2, 3, 4)]
        assert rents == pytest.approx([1_000.0, 1_100.0, 1_210.0, 1_234.2])

    def test_no_steps_is_the_plain_rate(self):
        plain = flat(yearly_rental_income_increase_rate=0.02)
        explicit = flat(yearly_rental_income_increase_rate=0.02, rental_increase_steps=())
        cash = Etf(initial_capital=200_000.0)
        left = run(Salary(monthly_amount=5_000.0), plain, cash, years=3)
        right = run(Salary(monthly_amount=5_000.0), explicit, cash, years=3)
        assert (left == right).all().all()

    def test_malformed_steps_are_refused(self):
        with pytest.raises((TypeError, ValueError)):
            flat(rental_increase_steps=((0, 0.02),))
        with pytest.raises((TypeError, ValueError)):
            flat(rental_increase_steps=((1.5, 0.02),))
        with pytest.raises(ValueError, match="ascending"):
            flat(rental_increase_steps=((6, 0.025), (3, 0.05)))
        with pytest.raises(ValueError, match="ascending"):
            flat(rental_increase_steps=((3, 0.025), (3, 0.05)))

    def test_two_steps(self):
        stepped = flat(yearly_rental_income_increase_rate=0.0, rental_increase_steps=((1, 0.10), (2, 0.05)))
        frame = run(Salary(monthly_amount=5_000.0), stepped, Etf(initial_capital=200_000.0), years=4)
        rents = [frame.loc[year, "flat.monthly_rental_income"] for year in (1, 2, 3, 4)]
        assert rents == pytest.approx([1_000.0, 1_100.0, 1_155.0, 1_155.0])


class TestOneOffCosts:
    def worlds(self, cost):
        taxation = RentalTaxation(afa_rate=0.02, building_share=0.8)
        cash = Etf(initial_capital=200_000.0)
        plain = run(household(), flat(taxation=taxation), cash, years=4)
        billed = run(household(), flat(taxation=taxation, one_off_costs=(cost,)), cash, years=4)
        return plain, billed

    def test_it_is_paid_in_its_year(self):
        plain, billed = self.worlds(OneOffCost(year=3, amount=12_000.0))
        assert billed.loc[2, "monthly_leftover"] == plain.loc[2, "monthly_leftover"]
        assert billed.loc[3, "monthly_leftover"] == pytest.approx(plain.loc[3, "monthly_leftover"] - 1_000.0)
        assert billed.loc[3, "flat.cumulative_cashflow"] == pytest.approx(
            plain.loc[3, "flat.cumulative_cashflow"] - 12_000.0
        )

    def test_it_is_deducted_in_its_year(self):
        plain, billed = self.worlds(OneOffCost(year=3, amount=12_000.0))
        assert billed.loc[3, "flat.yearly_taxable_result"] == pytest.approx(
            plain.loc[3, "flat.yearly_taxable_result"] - 12_000.0
        )
        # 200k gross: 42% plus the full Soli on the last euro.
        saved = plain.loc[3, "household.yearly_assessed_tax"] - billed.loc[3, "household.yearly_assessed_tax"]
        assert saved == pytest.approx(12_000.0 * 0.42 * 1.055, abs=2.0)
        assert billed.loc[4, "flat.yearly_taxable_result"] == plain.loc[4, "flat.yearly_taxable_result"]

    def test_a_cost_that_deducts_nothing(self):
        plain, billed = self.worlds(OneOffCost(year=3, amount=12_000.0, deductible=False))
        assert billed.loc[3, "flat.yearly_taxable_result"] == plain.loc[3, "flat.yearly_taxable_result"]
        assert billed.loc[3, "flat.cumulative_cashflow"] == pytest.approx(
            plain.loc[3, "flat.cumulative_cashflow"] - 12_000.0
        )

    def test_validation(self):
        with pytest.raises(ValueError):
            OneOffCost(year=0, amount=1.0)
        with pytest.raises(TypeError):
            flat(one_off_costs=(12_000.0,))


class TestCostRelief:
    """A seller who lets the rooms himself for the first year and charges no manager's fee."""

    def worlds(self, **relief):
        taxation = RentalTaxation(afa_rate=0.02, building_share=0.8)
        cash = Etf(initial_capital=200_000.0)
        costs = dict(monthly_deductible=400.0, monthly_own_reserve=50.0, yearly_increase_rate=0.02)
        plain = run(household(), flat(taxation=taxation, operating_costs=OperatingCosts(**costs)), cash, years=3)
        relieved = run(household(), flat(taxation=taxation, operating_costs=OperatingCosts(**costs, **relief)), cash,
                       years=3)
        return plain, relieved

    def test_the_first_year_costs_less(self):
        plain, relieved = self.worlds(monthly_relief=200.0, relief_years=1)
        assert relieved.loc[0, "flat.monthly_operating_costs"] == pytest.approx(250.0)
        assert relieved.loc[1, "flat.monthly_operating_costs"] == pytest.approx(250.0)
        assert relieved.loc[1, "monthly_leftover"] == pytest.approx(plain.loc[1, "monthly_leftover"] + 200.0)
        assert relieved.loc[1, "flat.cumulative_cashflow"] == pytest.approx(
            plain.loc[1, "flat.cumulative_cashflow"] + 2_400.0
        )

    def test_what_is_not_paid_is_not_deducted(self):
        plain, relieved = self.worlds(monthly_relief=200.0, relief_years=1)
        assert relieved.loc[1, "flat.yearly_taxable_result"] == pytest.approx(
            plain.loc[1, "flat.yearly_taxable_result"] + 2_400.0
        )
        # 200k gross: 42% plus the full Soli on the last euro.
        more = relieved.loc[1, "household.yearly_assessed_tax"] - plain.loc[1, "household.yearly_assessed_tax"]
        assert more == pytest.approx(2_400.0 * 0.42 * 1.055, abs=2.0)

    def test_afterwards_the_costs_are_the_plain_ones(self):
        plain, relieved = self.worlds(monthly_relief=200.0, relief_years=1)
        for year in (2, 3):
            assert relieved.loc[year, "flat.monthly_operating_costs"] == plain.loc[year, "flat.monthly_operating_costs"]
            assert relieved.loc[year, "flat.yearly_taxable_result"] == plain.loc[year, "flat.yearly_taxable_result"]
        assert relieved.loc[3, "flat.cumulative_cashflow"] == pytest.approx(
            plain.loc[3, "flat.cumulative_cashflow"] + 2_400.0
        )

    def test_two_years_of_it_are_not_escalated(self):
        plain, relieved = self.worlds(monthly_relief=200.0, relief_years=2)
        assert relieved.loc[2, "flat.monthly_operating_costs"] == pytest.approx(
            plain.loc[2, "flat.monthly_operating_costs"] - 200.0
        )

    def test_no_years_of_it_change_nothing(self):
        plain, relieved = self.worlds(monthly_relief=200.0, relief_years=0)
        assert relieved.equals(plain)

    def test_validation(self):
        with pytest.raises(ValueError):
            OperatingCosts(monthly_deductible=100.0, monthly_relief=200.0, relief_years=1)
        with pytest.raises(ValueError):
            OperatingCosts(monthly_deductible=100.0, monthly_relief=50.0, relief_years=-1)
        with pytest.raises(TypeError):
            OperatingCosts(monthly_deductible=100.0, monthly_relief=50.0, relief_years=1.0)


class TestLoan:
    def test_the_payout_funds_the_purchase(self):
        # 90,000 EUR of down payment and fees against 60,000 of own money.
        short = [Salary(monthly_amount=5_000.0), flat(), Etf(initial_capital=60_000.0)]
        with pytest.raises(ValueError, match="insufficient"):
            FinancialModel(short, years=1)
        frame = run(*short, Loan(amount=40_000.0, interest_rate=0.06, yearly_repayment_rate=0.04), years=1)
        assert frame.loc[0, "etf_capital"] == pytest.approx(60_000.0 + 40_000.0 - 90_000.0)

    def test_the_annuity(self):
        loan = Loan(amount=40_000.0, interest_rate=0.06, yearly_repayment_rate=0.04)
        assert loan.monthly_payment == pytest.approx(40_000.0 * 0.10 / 12.0)
        frame = run(Salary(monthly_amount=5_000.0), loan, Etf(), years=2)
        balance = 40_000.0
        interest = 0.0
        for _ in range(12):
            charge = balance * 0.06 / 12.0
            interest += charge
            balance -= loan.monthly_payment - charge
        assert frame.loc[1, "loan.balance"] == pytest.approx(balance)
        assert frame.loc[1, "loan.yearly_interest"] == pytest.approx(interest)
        assert frame.loc[1, "loan.monthly_payment"] == pytest.approx(loan.monthly_payment)
        assert frame.loc[1, "monthly_leftover"] == pytest.approx(5_000.0 - loan.monthly_payment)

    def test_the_year_zero_leftover_knows_the_payment(self):
        loan = Loan(amount=40_000.0, interest_rate=0.06, yearly_repayment_rate=0.04)
        frame = run(Salary(monthly_amount=5_000.0), loan, Etf(), years=1)
        assert frame.loc[0, "monthly_leftover"] == pytest.approx(frame.loc[1, "monthly_leftover"])

    def test_it_ends(self):
        loan = Loan(amount=12_000.0, interest_rate=0.0, yearly_repayment_rate=0.5)
        frame = run(Salary(monthly_amount=5_000.0), loan, Etf(), years=3)
        assert frame.loc[2, "loan.balance"] == 0.0
        assert frame.loc[3, "loan.monthly_payment"] == 0.0
        assert frame.loc[3, "monthly_leftover"] == 5_000.0

    def test_the_debt_counts_against_the_total_capital(self):
        loan = Loan(amount=40_000.0, interest_rate=0.06, yearly_repayment_rate=0.04)
        frame = run(Salary(monthly_amount=5_000.0), loan, Etf(), years=1)
        assert frame.loc[0, "estimated_total_capital"] == pytest.approx(0.0)
        assert frame.loc[1, "estimated_total_capital"] == pytest.approx(
            frame.loc[1, "etf_capital_after_tax"] - frame.loc[1, "loan.balance"]
        )
        assert frame.loc[1, "total_loan"] == 0.0

    def test_deductible_interest_lowers_the_tax(self):
        plain = run(household(), Etf(), years=1)
        loan = Loan(amount=40_000.0, interest_rate=0.06, yearly_repayment_rate=0.04, deductible=True)
        frame = run(household(), loan, Etf(), years=1)
        saved = plain.loc[1, "household.yearly_assessed_tax"] - frame.loc[1, "household.yearly_assessed_tax"]
        assert saved == pytest.approx(frame.loc[1, "loan.yearly_interest"] * 0.42 * 1.055, abs=2.0)
        assert frame.loc[1, "household.yearly_rental_result"] == pytest.approx(
            -frame.loc[1, "loan.yearly_interest"]
        )

    def test_deductible_interest_needs_a_taxpayer(self):
        loan = Loan(amount=40_000.0, interest_rate=0.06, deductible=True)
        with pytest.raises(ValueError, match="GermanHousehold"):
            FinancialModel([Salary(monthly_amount=5_000.0), loan, Etf()], years=1)


class TestOneOffSpending:
    def test_one_month_one_payment(self):
        plain = run(Salary(monthly_amount=5_000.0), Etf(), years=3)
        frame = run(Salary(monthly_amount=5_000.0), OneOffSpending(amount=1_200.0, month=14), Etf(), years=3)
        assert frame.loc[1, "monthly_leftover"] == plain.loc[1, "monthly_leftover"]
        assert frame.loc[2, "monthly_leftover"] == pytest.approx(5_000.0 - 100.0)
        assert frame.loc[2, "monthly_spending"] == pytest.approx(100.0)
        assert frame.loc[3, "monthly_spending"] == 0.0
        assert frame.loc[3, "etf_capital"] == pytest.approx(plain.loc[3, "etf_capital"] - 1_200.0)

    def test_validation(self):
        with pytest.raises(ValueError):
            OneOffSpending(amount=1.0, month=0)


class TestTheFollowUpLoan:
    def mortgaged(self, **changes):
        terms = dict(interest_rate=0.04, down_payment_rate=0.2, fees_rate=0.1, yearly_repayment_rate=0.02,
                     refinancing_years=2)
        terms.update(changes)
        return flat(mortgage=Mortgage(**terms))

    def worlds(self, **changes):
        cash = Etf(initial_capital=200_000.0)
        plain = run(Salary(monthly_amount=5_000.0), self.mortgaged(refinancing_years=0), cash, years=4)
        again = run(Salary(monthly_amount=5_000.0), self.mortgaged(**changes), cash, years=4)
        return plain, again

    def test_another_rate_the_same_instalment(self):
        plain, dearer = self.worlds(refinancing_interest_rate=0.06)
        # Two years as before, then 6% on what is still owed.
        assert dearer.loc[2, "flat.total_loan"] == plain.loc[2, "flat.total_loan"]
        assert dearer.loc[3, "flat.monthly_mortgage_payment"] == pytest.approx(
            plain.loc[3, "flat.monthly_mortgage_payment"]
        )
        loan = dearer.loc[2, "flat.total_loan"]
        payment = 240_000.0 * 0.06 / 12.0
        interest = 0.0
        for _ in range(12):
            charge = loan * 0.06 / 12.0
            interest += charge
            loan -= payment - charge
        assert dearer.loc[3, "flat.total_loan"] == pytest.approx(loan)
        assert dearer.loc[3, "flat.monthly_interest_payment"] == pytest.approx(interest / 12.0)
        assert dearer.loc[3, "flat.total_loan"] > plain.loc[3, "flat.total_loan"]

    def test_a_cheaper_follow_up_repays_faster(self):
        plain, cheaper = self.worlds(refinancing_interest_rate=0.02)
        assert cheaper.loc[4, "flat.total_loan"] < plain.loc[4, "flat.total_loan"]

    def test_an_instalment_that_no_longer_pays_the_interest_is_set_anew(self):
        _, steep = self.worlds(refinancing_interest_rate=0.10)
        loan = steep.loc[2, "flat.total_loan"]
        assert steep.loc[3, "flat.monthly_mortgage_payment"] == pytest.approx(loan * 0.12 / 12.0)
        assert steep.loc[3, "flat.total_loan"] < loan

    def test_no_follow_up_rate_is_the_old_refinancing(self):
        cash = Etf(initial_capital=200_000.0)
        old = run(Salary(monthly_amount=5_000.0), self.mortgaged(), cash, years=4)
        same = run(Salary(monthly_amount=5_000.0), self.mortgaged(refinancing_interest_rate=None), cash, years=4)
        assert (old == same).all().all()

    def test_it_needs_a_refinancing_date(self):
        with pytest.raises(ValueError, match="refinancing_years"):
            Mortgage(interest_rate=0.04, refinancing_interest_rate=0.06)
