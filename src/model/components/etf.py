"""The ETF portfolio — the component that holds cash and absorbs the leftover."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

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


class _Remainder:
    """Sentinel: this portfolio takes whatever cash the month has left."""

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return "REMAINDER"


REMAINDER = _Remainder()


def sell(capital: float, cost_basis: float, amount: float) -> float:
    """Cost basis after selling `amount` out of a portfolio worth `capital`.

    Average-cost method: the basis shrinks by the sold *share* of the
    portfolio, not by the sold amount. If the portfolio is empty or negative
    the basis is left alone (a degenerate case — the model is in uncovered
    debt).
    """
    if capital <= 0 or amount <= 0:
        return cost_basis
    sold_fraction = min(amount / capital, 1.0)
    return cost_basis * (1.0 - sold_fraction)


@dataclass(slots=True)
class EtfState:
    capital: float
    cost_basis: float
    monthly_rate: float
    withdrawal_gross: float = 0.0
    withdrawal_net: float = 0.0
    year_sale_tax: float = 0.0
    year_start_capital: float = 0.0  # what the year opened with
    year_prorated_purchases: float = 0.0  # each purchase times its twelfths of the year
    year_purchase_growth: float = 0.0  # what the year's purchases gained by its end
    year_vorabpauschale: float = 0.0  # the deemed income the year ended on
    vorabpauschale_tax_due: float = 0.0  # its tax, debited next January
    year_realized_gain: float = 0.0  # gains realized by the year's sales
    carried_gain: float = 0.0  # the year-end withdrawal's, assessed a year on
    carried_tax: float = 0.0


@dataclass(frozen=True)
class Etf(FinancialComponent):
    """A portfolio that compounds monthly and is taxed on its gains when sold.

    `monthly_investment=REMAINDER` (the default) makes this the model's cash
    sink: every month's surplus flows in and every deficit is covered by
    selling. A sale realizes the gain share of what it sells, and the sink
    sells enough to pay the deficit *and* the `tax_rate` on that gain, the way
    a broker withholds the Abgeltungsteuer at sale (`yearly_sale_tax`).
    Exactly one portfolio must be the sink. The capital may go negative when
    the cash flow cannot fund the plan — that deficit keeps compounding at the
    portfolio's rate, i.e. an implicit loan, and borrowing realizes nothing.

    Give `monthly_investment` a number instead to contribute a fixed amount;
    such a portfolio is funded out of the leftover before the sink sees it.

    `compounding` says how the yearly return becomes a monthly one. A quoted
    annual return is an effective annual figure, so the default is `EFFECTIVE`:
    "7% a year" compounds to exactly 7% over twelve months.

    `vorabpauschale_rate` switches on the Vorabpauschale of §18 InvStG, the
    yearly advance on the tax an accumulating fund would otherwise only owe
    at sale. It is the deemed yield on the value a year opens with: 70% of
    the Basiszins the Bundesbank publishes each January (3.20% for 2026, so
    0.0224). The deemed income is that rate on the opening value — a
    twelfth less for every full month before a purchase made during the
    year — never more than what the portfolio actually gained in the year
    and nothing in a year without a gain. It is taxed at `tax_rate` like a
    realized gain (which is where the Teilfreistellung sits), the broker
    debits the tax the following January (`PORTFOLIO_TAX`, so the sink sees
    a smaller surplus that month rather than a forced sale), and the deemed
    income joins the cost basis, so the same gain is not taxed again at
    sale. `capital_after_tax` already counts the tax still to be debited.

    `taxable_share` hands the portfolio's capital income to the model's
    `GermanHousehold`: set it to the share of a gain that is taxable after
    the Teilfreistellung (0.7 for an equity fund, with `tax_rate` then
    0.26375 * 0.7). The portfolio keeps withholding `tax_rate` at source,
    as a broker does; the household grants the Sparer-Pauschbetrag and
    taxes the income at the personal rate where that is lower (the
    Günstigerprüfung of §32d Abs. 6), and the difference comes back with
    the July settlement. Left at None nothing is reported and the flat
    rate is final, which is right for anyone taxed above 25%. One timing
    wrinkle: the yearly withdrawal is taken after the year's assessment, so
    its gain is assessed with the following year's income, and the last
    year's not at all.
    """

    default_name = "etf"
    cardinality = Cardinality.MULTI
    report_kind = "etf"
    absorbs_cash = True

    initial_capital: float = 0.0
    yearly_return_rate: float = 0.0
    tax_rate: float = 0.0  # capital gains tax, e.g. Abgeltungssteuer
    monthly_investment: Any = REMAINDER
    yearly_withdrawal_rate: float = 0.0
    compounding: Compounding = Compounding.EFFECTIVE
    vorabpauschale_rate: float = 0.0  # 70% of the Basiszins; 0.0 leaves it out
    taxable_share: float | None = None  # 1 - Teilfreistellung; None keeps the flat rate final
    name: str | None = None

    def __post_init__(self) -> None:
        check_amount(self.initial_capital, "initial_capital")
        check_growth_rate(self.yearly_return_rate, "yearly_return_rate")
        check_amount(self.tax_rate, "tax_rate")
        if not 0.0 <= self.tax_rate < 1.0:
            raise ValueError("tax_rate must be within [0, 1)")
        check_amount(self.vorabpauschale_rate, "vorabpauschale_rate")
        if self.vorabpauschale_rate >= 1.0:
            raise ValueError("vorabpauschale_rate must be within [0, 1)")
        if self.taxable_share is not None:
            check_amount(self.taxable_share, "taxable_share")
            if not 0.0 < self.taxable_share <= 1.0:
                raise ValueError("taxable_share must be within (0, 1]")
        if not 0.0 <= self.yearly_withdrawal_rate <= 1.0:
            raise ValueError("yearly_withdrawal_rate must be within [0, 1]")
        if self.monthly_investment is not REMAINDER:
            check_amount(self.monthly_investment, "monthly_investment")
        check_compounding(self.compounding)

    @classmethod
    def cash(cls, initial_capital: float = 0.0, **kwargs: Any) -> "Etf":
        """A zero-return, untaxed portfolio — plain cash sitting in an account."""
        return cls(initial_capital=initial_capital, **kwargs)

    @property
    def is_sink(self) -> bool:
        return self.monthly_investment is REMAINDER

    @property
    def produces_taxable_income(self) -> bool:
        return self.taxable_share is not None

    # --- t = 0 ---
    def open(self, ctx: SetupContext) -> EtfState:
        return EtfState(
            capital=self.initial_capital,
            cost_basis=max(self.initial_capital, 0.0),
            monthly_rate=self.compounding.monthly_rate(self.yearly_return_rate),
        )

    def initial_cash(self, state: EtfState) -> float:
        return self.initial_capital

    def draw(self, state: EtfState, amount: float) -> None:
        """Pay for a one-off purchase out of this portfolio."""
        state.capital -= amount

    def seal_basis(self, state: EtfState) -> None:
        """Fix the cost basis once every t=0 draw has been applied."""
        state.cost_basis = max(state.capital, 0.0)

    # --- the month ---
    def claim(self, state: EtfState, ctx: MonthContext) -> float:
        return 0.0 if self.is_sink else self.monthly_investment

    def cash_flows(self, state: EtfState, ctx: MonthContext) -> Sequence[CashFlow]:
        if ctx.month == 1 and state.vorabpauschale_tax_due > 0.0:
            return (CashFlow(CashPhase.PORTFOLIO_TAX, -state.vorabpauschale_tax_due),)
        return ()

    def absorb(self, state: EtfState, ctx: MonthContext, amount: float) -> None:
        if self.vorabpauschale_rate > 0.0 and amount > 0.0:
            state.year_prorated_purchases += amount * (13 - ctx.month) / 12.0
            state.year_purchase_growth += amount * (
                (1.0 + state.monthly_rate) ** (12 - ctx.month) - 1.0
            )
        # Growth first, then the contribution: a euro paid in this month does
        # not earn this month's return.
        grown = state.capital * (1.0 + state.monthly_rate)
        if amount < 0 and self.tax_rate > 0.0 and grown > 0.0 and grown > state.cost_basis:
            self._sell_taxed(state, grown, -amount)
            return
        state.capital = grown + amount
        if amount >= 0:
            state.cost_basis += amount
        else:
            state.cost_basis = sell(state.capital + (-amount), state.cost_basis, -amount)

    def _sell_taxed(self, state: EtfState, grown: float, needed: float) -> None:
        """Cover `needed` in cash by selling at a gain, the tax included.

        Every euro sold carries the same gain share (average cost), so it
        nets `1 - gain_share * tax_rate` and the sale is grossed up by that.
        When even selling everything cannot pay, everything is sold and
        taxed, and what is still missing becomes the implicit loan.
        """
        tax_per_euro = (1.0 - state.cost_basis / grown) * self.tax_rate
        gross = needed / (1.0 - tax_per_euro)
        if gross <= grown:
            if self.taxable_share is not None:
                state.year_realized_gain += gross * (1.0 - state.cost_basis / grown)
            state.capital = grown - gross
            state.cost_basis = sell(grown, state.cost_basis, gross)
            state.year_sale_tax += gross - needed
        else:
            tax = (grown - state.cost_basis) * self.tax_rate
            if self.taxable_share is not None:
                state.year_realized_gain += grown - state.cost_basis
            state.capital = grown - tax - needed
            state.cost_basis = 0.0
            state.year_sale_tax += tax

    # --- year end ---
    def year_begin(self, state: EtfState, ctx: YearContext) -> None:
        state.year_sale_tax = 0.0
        state.year_start_capital = state.capital
        state.year_prorated_purchases = 0.0
        state.year_purchase_growth = 0.0
        state.year_realized_gain = 0.0

    def credit_untaxed(self, state: EtfState, amount: float) -> None:
        state.capital += amount
        state.cost_basis += amount

    def year_settle(self, state: EtfState, ctx: YearContext) -> None:
        if self.taxable_share is None:
            return
        # The year's sales, last year-end's withdrawal, and the
        # Vorabpauschale debited this January (still in the state: the new
        # one is only assessed at stage B).
        gain = state.year_realized_gain + state.carried_gain + state.year_vorabpauschale
        withheld = state.year_sale_tax + state.carried_tax + state.vorabpauschale_tax_due
        state.carried_gain = 0.0
        state.carried_tax = 0.0
        if gain > 0.0 or withheld > 0.0:
            ctx.add_capital_income(gain * self.taxable_share, withheld)

    def year_withdraw(self, state: EtfState, ctx: YearContext) -> None:
        state.withdrawal_gross = 0.0
        state.withdrawal_net = 0.0
        if self.yearly_withdrawal_rate > 0 and state.capital > 0:
            gross = state.capital * self.yearly_withdrawal_rate
            gain_fraction = max(0.0, 1.0 - state.cost_basis / state.capital)
            state.withdrawal_gross = gross
            state.withdrawal_net = gross * (1.0 - gain_fraction * self.tax_rate)
            if self.taxable_share is not None:
                state.carried_gain = gross * gain_fraction
                state.carried_tax = gross * gain_fraction * self.tax_rate
            state.cost_basis = sell(state.capital, state.cost_basis, gross)
            state.capital -= gross
        if self.vorabpauschale_rate > 0.0:
            self._assess_vorabpauschale(state)

    def _assess_vorabpauschale(self, state: EtfState) -> None:
        """The year's Vorabpauschale, on what is still held at its end.

        Runs after the yearly withdrawal, so sold units owe none. The
        opening value counts as far as it survived the year's sales: what
        is left at the end, discounted back by the year's return, when that
        is less than what the year opened with. The cap is what those
        surviving units and the year's purchases gained in value during the
        year — not the gains the year's sales already realized and paid
        tax on.
        """
        state.year_vorabpauschale = 0.0
        state.vorabpauschale_tax_due = 0.0
        if state.capital <= 0.0:
            return
        yearly_factor = (1.0 + state.monthly_rate) ** 12
        opening = min(max(state.year_start_capital, 0.0), state.capital / yearly_factor)
        deemed = self.vorabpauschale_rate * (opening + state.year_prorated_purchases)
        gained = opening * (yearly_factor - 1.0) + state.year_purchase_growth
        deemed = min(deemed, gained)
        if deemed <= 0.0:
            return
        state.year_vorabpauschale = deemed
        state.vorabpauschale_tax_due = deemed * self.tax_rate
        state.cost_basis += deemed

    # --- reporting ---
    def _after_tax(self, state: EtfState) -> float:
        gain = max(0.0, state.capital - state.cost_basis)
        return state.capital - gain * self.tax_rate - state.vorabpauschale_tax_due

    def report(self, state: EtfState, ctx: YearContext) -> dict[str, float]:
        return {
            "capital": state.capital,
            "cost_basis": state.cost_basis,
            "capital_after_tax": self._after_tax(state),
            "yearly_withdrawal_gross": state.withdrawal_gross,
            "yearly_withdrawal_net": state.withdrawal_net,
            "yearly_sale_tax": state.year_sale_tax,
            "yearly_vorabpauschale": state.year_vorabpauschale,
            "vorabpauschale_tax_due": state.vorabpauschale_tax_due,
        }

    def report_initial(self, state: EtfState) -> dict[str, float]:
        return {
            "capital": state.capital,
            "cost_basis": state.cost_basis,
            "capital_after_tax": self._after_tax(state),
            "yearly_withdrawal_gross": 0.0,
            "yearly_withdrawal_net": 0.0,
            "yearly_sale_tax": 0.0,
            "yearly_vorabpauschale": 0.0,
            "vorabpauschale_tax_due": 0.0,
        }
