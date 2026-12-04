"""Consumption components: household spending and rent for your own housing."""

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


@dataclass(slots=True)
class SpendingState:
    monthly_amount: float
    monthly_rate: float
    year_amount: float = 0.0


@dataclass(frozen=True)
class Spending(FinancialComponent):
    """Household consumption, compounded *monthly*.

    Unlike income and rent this grows every month rather than once a year,
    which is why the reported `monthly_spending` is the 12-month average.
    `yearly_increase_rate=None` means "follow the model's inflation".

    `compounding` says how that yearly figure becomes a monthly one. An
    inflation figure is an effective annual one, so the default is
    `EFFECTIVE`: twelve monthly steps reproduce it exactly.
    """

    default_name = "spending"
    cardinality = Cardinality.MULTI
    report_kind = "spending"

    monthly_amount: float = 0.0
    yearly_increase_rate: float | None = None
    compounding: Compounding = Compounding.EFFECTIVE
    name: str | None = None

    def __post_init__(self) -> None:
        check_amount(self.monthly_amount, "monthly_amount")
        if self.yearly_increase_rate is not None:
            check_growth_rate(self.yearly_increase_rate, "yearly_increase_rate")
        check_compounding(self.compounding)

    def open(self, ctx: SetupContext) -> SpendingState:
        yearly = (
            ctx.params.yearly_inflation_rate
            if self.yearly_increase_rate is None
            else self.yearly_increase_rate
        )
        return SpendingState(
            monthly_amount=self.monthly_amount,
            monthly_rate=self.compounding.monthly_rate(yearly),
        )

    def year_begin(self, state: SpendingState, ctx: YearContext) -> None:
        state.year_amount = 0.0

    def cash_flows(self, state: SpendingState, ctx: MonthContext) -> Sequence[CashFlow]:
        return (CashFlow(CashPhase.SPENDING, -state.monthly_amount),)

    def month_end(self, state: SpendingState, ctx: MonthContext) -> None:
        state.year_amount += state.monthly_amount
        state.monthly_amount *= 1.0 + state.monthly_rate

    def report(self, state: SpendingState, ctx: YearContext) -> dict[str, float]:
        return {"monthly_amount": state.year_amount / 12.0}

    def report_initial(self, state: SpendingState) -> dict[str, float]:
        return {"monthly_amount": state.monthly_amount}


@dataclass(slots=True)
class OneOffSpendingState:
    year_amount: float = 0.0


@dataclass(frozen=True)
class OneOffSpending(FinancialComponent):
    """A single payment out of the household's cash, in one model month.

    `month` counts model months, 1 being January of year 1. The amount is
    in the euros of that month — nothing inflates it. Reported like
    `Spending`, as the year's monthly average, so the year it falls in
    shows a twelfth of it in `monthly_spending`.
    """

    default_name = "one_off"
    cardinality = Cardinality.MULTI
    report_kind = "spending"

    amount: float = 0.0
    month: int = 1
    name: str | None = None

    def __post_init__(self) -> None:
        check_amount(self.amount, "amount")
        if not isinstance(self.month, int) or isinstance(self.month, bool):
            raise TypeError("month must be an int")
        if self.month < 1:
            raise ValueError("month must be >= 1")

    def open(self, ctx: SetupContext) -> OneOffSpendingState:
        return OneOffSpendingState()

    def year_begin(self, state: OneOffSpendingState, ctx: YearContext) -> None:
        state.year_amount = 0.0

    def cash_flows(self, state: OneOffSpendingState, ctx: MonthContext) -> Sequence[CashFlow]:
        if 12 * (ctx.year - 1) + ctx.month == self.month:
            state.year_amount = self.amount
            return (CashFlow(CashPhase.SPENDING, -self.amount),)
        return ()

    def report(self, state: OneOffSpendingState, ctx: YearContext) -> dict[str, float]:
        return {"monthly_amount": state.year_amount / 12.0}

    def report_initial(self, state: OneOffSpendingState) -> dict[str, float]:
        return {"monthly_amount": 0.0}


@dataclass(slots=True)
class RentState:
    monthly_amount: float


@dataclass(frozen=True)
class Rent(FinancialComponent):
    """Cold rent you pay for your own housing.

    At most one per model, and it can coexist with a `Home` purchase.
    """

    default_name = "rent"
    cardinality = Cardinality.SINGLETON
    report_kind = "rent"

    monthly_amount: float = 0.0
    yearly_increase_rate: float = 0.0
    name: str | None = None

    def __post_init__(self) -> None:
        check_amount(self.monthly_amount, "monthly_amount")
        check_growth_rate(self.yearly_increase_rate, "yearly_increase_rate")

    def open(self, ctx: SetupContext) -> RentState:
        return RentState(monthly_amount=self.monthly_amount)

    def cash_flows(self, state: RentState, ctx: MonthContext) -> Sequence[CashFlow]:
        return (CashFlow(CashPhase.RENT, -state.monthly_amount),)

    def year_grow(self, state: RentState, ctx: YearContext) -> None:
        state.monthly_amount *= 1.0 + self.yearly_increase_rate

    def report(self, state: RentState, ctx: YearContext) -> dict[str, float]:
        return {"monthly_amount": state.monthly_amount}

    def report_initial(self, state: RentState) -> dict[str, float]:
        return {"monthly_amount": state.monthly_amount}
