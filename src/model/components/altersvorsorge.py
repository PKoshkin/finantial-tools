"""The Altersvorsorgedepot: the subsidised securities account that follows Riester.

The Altersvorsorgereformgesetz (BGBl. 2026 I Nr. 156, in force for
contribution years from 2027) replaces the Riester contract with an account
that may hold plain funds without any guarantee. What it keeps is the
subsidy: a Zulage paid into the account, the §10a deduction with its
Günstigerprüfung, no tax on anything inside the account — neither
Abgeltungsteuer nor Vorabpauschale — and payouts taxed in full at the
personal rate (§22 Nr. 5 S. 1 EStG).

The account takes a monthly contribution for `contribution_months`, may
rest for `deferral_months`, and then pays itself out over `payout_months`:
the Auszahlungsplan of the law, which has to run to the age of 85 at least
and leaves nothing to annuitise. Each month the plan pays the remaining
capital divided by the remaining months, so the payments rise with the
return and the last one empties the account. The capital stays invested
throughout.

The year's Zulage is credited the following May — the Zulagenstelle pays
on four dates a year, after the provider applied for it — and the household
settles the rest at assessment (see `GermanHousehold`): where deducting the
contributions and the Zulage saves more tax than the Zulage is worth, the
difference comes back with the July refund.

Deliberately out of scope: contributions above the subsidised ceiling
(unsubsidised capital, taxed differently on the way out), the Kinderzulage
and the Berufseinsteigerbonus, the lifelong annuity and the 30% lump sum as
payout forms, a schädliche Verwendung, and health contributions on the
payouts (owed only by voluntarily insured members of the statutory scheme).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..component import (
    Cardinality,
    CashFlow,
    CashPhase,
    Compounding,
    FinancialComponent,
    MonthContext,
    SetupContext,
    YearContext,
    check_amount,
    check_compounding,
    check_growth_rate,
)


def _check_count(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int")


@dataclass(frozen=True)
class Altersvorsorgezulage:
    """The Grundzulage of §84 EStG as enacted for 2027.

    50 cents on each of the first 360 EUR of own contributions in a year
    and 25 cents on each euro from there to 1,800 EUR — 540 EUR at most —
    for anyone who pays in at least 120 EUR. The ceiling is also what
    §10a lets the saver deduct, with the Zulage on top.

    The law fixes these figures in euros and the model keeps them so in
    every year: unlike the tariff they do not drift with
    `TaxSystem.for_year`, so in today's euros the Zulage and the ceiling
    shrink with inflation.
    """

    first_tier: float = 360.0
    first_rate: float = 0.50
    ceiling: float = 1_800.0
    second_rate: float = 0.25
    minimum_contribution: float = 120.0

    def __post_init__(self) -> None:
        for name in ("first_tier", "first_rate", "ceiling", "second_rate", "minimum_contribution"):
            check_amount(getattr(self, name), name)
        if self.ceiling < self.first_tier:
            raise ValueError("ceiling must be >= first_tier")

    def amount(self, own_contributions: float) -> float:
        """The Zulage a year's own contributions earn."""
        if own_contributions < self.minimum_contribution:
            return 0.0
        first = min(own_contributions, self.first_tier)
        second = max(min(own_contributions, self.ceiling) - self.first_tier, 0.0)
        return self.first_rate * first + self.second_rate * second

    def deductible(self, own_contributions: float) -> float:
        """What §10a lets the saver deduct: contributions to the ceiling plus the Zulage."""
        return min(own_contributions, self.ceiling) + self.amount(own_contributions)


@dataclass(slots=True)
class DepotState:
    value: float
    month: int  # contract months begun so far; <= 0 before the first one
    monthly_rate: float
    payout: float = 0.0
    capital_at_payout_start: float = 0.0
    pending_allowance: float = 0.0  # last year's Zulage, not yet credited
    year_contributions: float = 0.0
    year_allowance: float = 0.0
    year_payout: float = 0.0
    cumulative_contributions: float = 0.0
    cumulative_allowances: float = 0.0


@dataclass(frozen=True)
class AltersvorsorgeDepot(FinancialComponent):
    """One person's Altersvorsorgedepot. Any number per model.

    The contribution is taken out of the month's leftover before the sink
    sees it, like a fixed `Etf` contribution; the account never joins
    `etf_capital`, because it cannot be sold. `yearly_return_rate` is the
    funds' return after their own costs, `yearly_cost_rate` whatever the
    provider charges on the capital on top. The contract runs on its own
    clock, starting `start_delay_months` after the model does.

    Requires a `GermanHousehold`: the Zulage, the deduction and the tax on
    the payouts are all settled at its assessment.
    """

    default_name = "altersvorsorge"
    cardinality = Cardinality.MULTI
    report_kind = "pension"
    absorbs_cash = True

    monthly_contribution: float = 0.0
    contribution_months: int = 0
    yearly_return_rate: float = 0.0
    yearly_cost_rate: float = 0.0
    deferral_months: int = 0
    start_delay_months: int = 0
    payout_months: int = 216  # 18 years: from 67 to 85
    zulage: Altersvorsorgezulage = Altersvorsorgezulage()
    allowance_month: int = 5
    compounding: Compounding = Compounding.EFFECTIVE
    name: str | None = None

    def __post_init__(self) -> None:
        check_amount(self.monthly_contribution, "monthly_contribution")
        _check_count(self.contribution_months, "contribution_months")
        if self.contribution_months < 1:
            raise ValueError("contribution_months must be >= 1")
        for name in ("deferral_months", "start_delay_months"):
            _check_count(getattr(self, name), name)
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        _check_count(self.payout_months, "payout_months")
        if self.payout_months < 1:
            raise ValueError("payout_months must be >= 1")
        check_growth_rate(self.yearly_return_rate, "yearly_return_rate")
        check_amount(self.yearly_cost_rate, "yearly_cost_rate")
        if self.yearly_cost_rate >= 1.0:
            raise ValueError("yearly_cost_rate must be within [0, 1)")
        if not isinstance(self.zulage, Altersvorsorgezulage):
            raise TypeError("zulage must be an Altersvorsorgezulage")
        _check_count(self.allowance_month, "allowance_month")
        if not 1 <= self.allowance_month <= 12:
            raise ValueError("allowance_month must be within [1, 12]")
        check_compounding(self.compounding)
        if self.monthly_contribution * min(self.contribution_months, 12) > self.zulage.ceiling:
            raise ValueError(
                "a year's contributions exceed the subsidised ceiling of "
                f"{self.zulage.ceiling:,.0f}; unsubsidised capital is not modelled"
            )

    @property
    def produces_taxable_income(self) -> bool:
        return True

    @property
    def _last_saving_month(self) -> int:
        return self.contribution_months + self.deferral_months

    @property
    def _last_payout_month(self) -> int:
        return self._last_saving_month + self.payout_months

    def _grown(self, value: float, rate: float) -> float:
        """One month's return, less the provider's charge on the capital."""
        grown = value * (1.0 + rate)
        return grown - grown * self.yearly_cost_rate / 12.0

    # --- t = 0 ---
    def open(self, ctx: SetupContext) -> DepotState:
        return DepotState(
            value=0.0,
            month=-self.start_delay_months,
            monthly_rate=self.compounding.monthly_rate(self.yearly_return_rate),
        )

    # --- the month ---
    def month_begin(self, state: DepotState, ctx: MonthContext) -> None:
        state.month += 1
        state.payout = 0.0
        if state.month > self._last_payout_month:
            # A Zulage that arrives once the plan has ended is paid straight out.
            if ctx.month == self.allowance_month and state.pending_allowance > 0.0:
                state.payout = state.pending_allowance
                state.cumulative_allowances += state.pending_allowance
                state.pending_allowance = 0.0
                state.year_payout += state.payout
            return
        if state.month <= self._last_saving_month:
            return
        # A payout month: growth, a late Zulage, then the plan's instalment.
        state.value = self._grown(state.value, state.monthly_rate)
        self._credit_allowance(state, ctx)
        if state.month == self._last_saving_month + 1:
            state.capital_at_payout_start = state.value
        remaining = self._last_payout_month - state.month + 1
        state.payout = state.value / remaining
        state.value -= state.payout
        if remaining == 1:
            state.value = 0.0
        state.year_payout += state.payout

    def _credit_allowance(self, state: DepotState, ctx: MonthContext) -> None:
        if ctx.month == self.allowance_month and state.pending_allowance > 0.0:
            state.value += state.pending_allowance
            state.cumulative_allowances += state.pending_allowance
            state.pending_allowance = 0.0

    def cash_flows(self, state: DepotState, ctx: MonthContext) -> Sequence[CashFlow]:
        if state.payout > 0.0:
            return (CashFlow(CashPhase.PENSION, state.payout),)
        return ()

    def claim(self, state: DepotState, ctx: MonthContext) -> float:
        if 1 <= state.month <= self.contribution_months:
            return self.monthly_contribution
        return 0.0

    def absorb(self, state: DepotState, ctx: MonthContext, amount: float) -> None:
        if state.month < 1 or state.month > self._last_saving_month:
            return
        # Growth first, then the contribution and a Zulage, as in `Etf.absorb`.
        state.value = self._grown(state.value, state.monthly_rate) + amount
        self._credit_allowance(state, ctx)
        state.year_contributions += amount
        state.cumulative_contributions += amount

    # --- year end ---
    def year_begin(self, state: DepotState, ctx: YearContext) -> None:
        state.year_contributions = 0.0
        state.year_allowance = 0.0
        state.year_payout = 0.0

    def year_settle(self, state: DepotState, ctx: YearContext) -> None:
        if state.year_contributions > 0.0:
            state.year_allowance = self.zulage.amount(state.year_contributions)
            state.pending_allowance += state.year_allowance
            ctx.add_altersvorsorge(
                self.zulage.deductible(state.year_contributions), state.year_allowance
            )
        if state.year_payout > 0.0:
            ctx.add_pension_income(state.year_payout)

    # --- reporting ---
    def report(self, state: DepotState, ctx: YearContext) -> dict[str, float]:
        return self._report(state)

    def report_initial(self, state: DepotState) -> dict[str, float]:
        return self._report(state)

    def _report(self, state: DepotState) -> dict[str, float]:
        return {
            "capital": state.value,
            "capital_at_payout_start": state.capital_at_payout_start,
            "monthly_payout": state.payout,
            "yearly_contributions": state.year_contributions,
            "yearly_allowance": state.year_allowance,
            "yearly_payout": state.year_payout,
            "cumulative_contributions": state.cumulative_contributions,
            "cumulative_allowances": state.cumulative_allowances,
        }
