"""A loan that is not a mortgage: money borrowed at t=0 and repaid as an annuity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..component import (
    Cardinality,
    CashDraw,
    CashFlow,
    CashPhase,
    Compounding,
    FinancialComponent,
    MonthContext,
    SetupContext,
    YearContext,
    check_amount,
    check_compounding,
)


@dataclass(slots=True)
class LoanState:
    balance: float
    payment: float
    month_payment: float = 0.0
    year_interest: float = 0.0
    year_principal: float = 0.0
    year_paid: float = 0.0
    cumulative_interest: float = 0.0


@dataclass(frozen=True)
class Loan(FinancialComponent):
    """An annuity loan paid out into the sink at t=0. Any number per model.

    The second loan next to a mortgage — a bank's unsecured top-up that
    covers the purchase fees, say. The payout arrives before the t=0
    purchases are paid for, so it funds them like own money would; from
    the first month on the loan costs `amount * (interest_rate +
    yearly_repayment_rate) / 12` until it is repaid, with the same
    interest/Tilgung split and the same `Compounding` convention as a
    `Mortgage`.

    `deductible=True` publishes the year's interest as a negative taxable
    result — Schuldzinsen as Werbungskosten of a rental the loan financed —
    which the model's `GermanHousehold` deducts at assessment like a
    flat's own loss. The outstanding balance is reported as
    `<name>.balance` and taken off `estimated_total_capital`; it is not
    part of `total_loan`, which stays the mortgages' column.
    """

    default_name = "loan"
    cardinality = Cardinality.MULTI
    report_kind = "loan"

    amount: float = 0.0
    interest_rate: float = 0.0
    yearly_repayment_rate: float = 0.0
    deductible: bool = False
    compounding: Compounding = Compounding.NOMINAL
    name: str | None = None

    def __post_init__(self) -> None:
        check_amount(self.amount, "amount")
        check_amount(self.interest_rate, "interest_rate")
        check_amount(self.yearly_repayment_rate, "yearly_repayment_rate")
        if not isinstance(self.deductible, bool):
            raise TypeError("deductible must be a bool")
        check_compounding(self.compounding)

    @property
    def produces_taxable_income(self) -> bool:
        return self.deductible

    @property
    def monthly_payment(self) -> float:
        """The annuity: the first month's interest plus the initial Tilgung."""
        if self.amount <= 0:
            return 0.0
        if self.compounding is Compounding.NOMINAL:
            return self.amount * (self.interest_rate + self.yearly_repayment_rate) / 12.0
        return (
            self.compounding.monthly_charge(self.amount, self.interest_rate)
            + self.amount * self.yearly_repayment_rate / 12.0
        )

    # --- t = 0 ---
    def open(self, ctx: SetupContext) -> LoanState:
        return LoanState(balance=self.amount, payment=self.monthly_payment)

    def initial_draws(self, state: LoanState) -> Sequence[CashDraw]:
        # A negative draw: the payout lands in the sink.
        return (CashDraw(-self.amount, "loan_payout"),)

    # --- the month ---
    def year_begin(self, state: LoanState, ctx: YearContext) -> None:
        state.year_interest = 0.0
        state.year_principal = 0.0
        state.year_paid = 0.0

    def month_begin(self, state: LoanState, ctx: MonthContext) -> None:
        if state.balance > 0:
            interest = self.compounding.monthly_charge(state.balance, self.interest_rate)
            principal = min(state.payment - interest, state.balance)
            payment = interest + principal
            state.balance -= principal
            if state.balance <= 0:
                state.balance = 0.0
                state.payment = 0.0
        else:
            interest = 0.0
            principal = 0.0
            payment = 0.0
        state.month_payment = payment
        state.year_interest += interest
        state.year_principal += principal
        state.year_paid += payment

    def cash_flows(self, state: LoanState, ctx: MonthContext) -> Sequence[CashFlow]:
        return (CashFlow(CashPhase.DEBT_SERVICE, -state.month_payment),)

    # --- year end ---
    def year_settle(self, state: LoanState, ctx: YearContext) -> None:
        state.cumulative_interest += state.year_interest
        if self.deductible and state.year_interest > 0.0:
            ctx.add_taxable_income(-state.year_interest)

    # --- reporting ---
    def report(self, state: LoanState, ctx: YearContext) -> dict[str, float]:
        return {
            "balance": state.balance,
            "monthly_payment": state.year_paid / 12.0,
            "yearly_interest": state.year_interest,
            "yearly_repayment": state.year_principal,
            "cumulative_interest_paid": state.cumulative_interest,
        }

    def report_initial(self, state: LoanState) -> dict[str, float]:
        return {
            "balance": state.balance,
            "monthly_payment": state.payment,
            "yearly_interest": 0.0,
            "yearly_repayment": 0.0,
            "cumulative_interest_paid": 0.0,
        }
