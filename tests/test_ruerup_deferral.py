"""A Basisrente that rests: a contribution-free stretch, and a later start.

The cost terms are the pinned tariff's (tests/test_ruerup.py). What the
adviser confirmed in writing for a one-off extra payment — "the costs are
always the same, 2.5% + 4.5%, there it makes no difference if monthly or
additional" (mail of 11.09.2024) — is how a Zuzahlung is booked here: a
contract of one contribution, whose acquisition cost falls due at once.
"""

import pytest

from src.model import Earner, Etf, FinancialModel, GermanHousehold, RuerupAnnuity, RuerupPension


def household():
    return GermanHousehold(earners=(Earner(monthly_gross=200_000 / 12.0),), joint=False)


def run(*components, years):
    return FinancialModel([household(), *components, Etf()], years=years).run().set_index("year")


def monthly(rate):
    return (1.0 + rate) ** (1.0 / 12.0) - 1.0


class TestAZuzahlung:
    def payment(self, **changes):
        params = dict(monthly_contribution=1_000.0, contribution_months=1, deferral_months=23,
                      yearly_return_rate=0.07)
        params.update(changes)
        return RuerupPension(**params)

    def test_seven_percent_goes_up_front(self):
        contract = self.payment()
        assert contract.acquisition_total == pytest.approx(25.0)
        assert contract.contract_values() == [pytest.approx(1_000.0 - 45.0 - 25.0)]

    def test_then_only_the_charge_on_the_capital(self):
        contract = self.payment()
        step = (1.0 + monthly(0.07)) * (1.0 - 0.004 / 12.0)
        assert contract.capital_at_pension_start() == pytest.approx(
            930.0 * step**23 * (1.0 + monthly(0.07))
        )

    def test_the_engine_walks_the_same_path(self):
        contract = self.payment()
        frame = run(contract, years=3)
        assert frame.loc[1, "ruerup.yearly_contributions"] == 1_000.0
        assert frame.loc[2, "ruerup.yearly_contributions"] == 0.0
        assert frame.loc[2, "ruerup.monthly_pension"] == 0.0
        # Rentenbeginn is month 25, the first of year 3.
        assert frame.loc[3, "ruerup.pension_capital"] == pytest.approx(
            contract.capital_at_pension_start()
        )
        assert frame.loc[3, "ruerup.yearly_pension"] == pytest.approx(
            12 * RuerupAnnuity().monthly_pension(contract.capital_at_pension_start())
        )

    def test_only_the_year_it_is_paid_is_deducted(self):
        frame = run(self.payment(), years=2)
        assert frame.loc[1, "household.yearly_basisrente_deduction"] == 1_000.0
        assert frame.loc[2, "household.yearly_basisrente_deduction"] == 0.0

    def test_a_later_year(self):
        late = self.payment(start_delay_months=14, deferral_months=9)
        frame = run(late, years=3)
        assert frame.loc[1, "ruerup.yearly_contributions"] == 0.0
        assert frame.loc[2, "ruerup.yearly_contributions"] == 1_000.0
        assert frame.loc[2, "household.yearly_basisrente_deduction"] == 1_000.0
        step = (1.0 + monthly(0.07)) * (1.0 - 0.004 / 12.0)
        # Paid in month 15, nine months of rest, converted in month 25.
        assert frame.loc[3, "ruerup.pension_capital"] == pytest.approx(
            930.0 * step**9 * (1.0 + monthly(0.07))
        )


class TestAPaidUpContract:
    def test_the_value_keeps_growing_and_paying_the_capital_charge(self):
        contract = RuerupPension(monthly_contribution=500.0, contribution_months=24,
                                 deferral_months=12, yearly_return_rate=0.05)
        frame = run(contract, years=4)
        paid_up = contract.contract_values()[-1]
        assert frame.loc[2, "ruerup.contract_value"] == paid_up
        step = (1.0 + monthly(0.05)) * (1.0 - 0.004 / 12.0)
        assert frame.loc[3, "ruerup.contract_value"] == pytest.approx(paid_up * step**12)
        assert frame.loc[3, "ruerup.yearly_contributions"] == 0.0
        assert frame.loc[3, "ruerup.yearly_costs"] > 0.0
        assert frame.loc[4, "ruerup.pension_capital"] == pytest.approx(
            contract.capital_at_pension_start()
        )

    def test_a_contract_already_resting_at_the_model_start(self):
        whole = RuerupPension(monthly_contribution=500.0, contribution_months=24,
                              deferral_months=24, yearly_return_rate=0.05)
        later = RuerupPension(monthly_contribution=500.0, contribution_months=24,
                              deferral_months=24, yearly_return_rate=0.05, elapsed_months=36)
        assert run(later, years=1).loc[0, "ruerup.contract_value"] == pytest.approx(
            run(whole, years=3).loc[3, "ruerup.contract_value"]
        )

    def test_no_deferral_is_the_old_contract(self):
        plain = RuerupPension(monthly_contribution=500.0, contribution_months=24, yearly_return_rate=0.05)
        explicit = RuerupPension(monthly_contribution=500.0, contribution_months=24,
                                 yearly_return_rate=0.05, deferral_months=0, start_delay_months=0)
        assert (run(plain, years=3) == run(explicit, years=3)).all().all()


class TestValidation:
    def test_a_delayed_contract_has_no_history(self):
        with pytest.raises(ValueError, match="history"):
            RuerupPension(monthly_contribution=1.0, contribution_months=12, start_delay_months=3,
                          elapsed_months=1)
        with pytest.raises(ValueError, match="history"):
            RuerupPension(monthly_contribution=1.0, contribution_months=12, start_delay_months=3,
                          initial_value=10.0)

    def test_the_history_ends_before_rentenbeginn(self):
        RuerupPension(monthly_contribution=1.0, contribution_months=12, deferral_months=6, elapsed_months=18)
        with pytest.raises(ValueError):
            RuerupPension(monthly_contribution=1.0, contribution_months=12, deferral_months=6,
                          elapsed_months=19)

    @pytest.mark.parametrize("field", ["deferral_months", "start_delay_months"])
    def test_counts_are_non_negative(self, field):
        with pytest.raises(ValueError):
            RuerupPension(monthly_contribution=1.0, contribution_months=12, **{field: -1})
