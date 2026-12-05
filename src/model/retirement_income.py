"""What a pot or a pension is worth as money to live on in old age.

Pure functions over plain numbers, like `german_tax` — nothing in here knows
about the simulation engine. The engine answers "what is there at 67"; these
turn the answer into a monthly income, so that a fund portfolio, a lifelong
pension and a subsidised account can be put side by side.

Three tools:

- `withdrawal_plan` draws a fixed share of a taxable fund portfolio's
  starting value every year, raised with inflation — the "3.5% rule" — and
  taxes it the way a broker does: the gain share of each sale, plus the
  Vorabpauschale on what is still held.
- `capital_gains_rate` is the rate a retiree actually pays on fund gains:
  the flat Abgeltungsteuer, or the personal rate where that is lower (the
  Günstigerprüfung of §32d Abs. 6 EStG), on the 70% the Teilfreistellung
  leaves taxable.
- `indexed_equivalent` restates a pension that stays the same in euros as
  the smaller one that would rise with prices instead, for the same money
  over an expected lifetime. An insurer's declared pension is level; a
  withdrawal rule is indexed; comparing the two first-year figures flatters
  the level one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

ABGELTUNGSTEUER = 0.25 * 1.055  # 25% plus the 5.5% Soli on it, no Freigrenze
TEILFREISTELLUNG = 0.30  # the tax-free share of an equity fund's gains (§20 InvStG)


def capital_gains_rate(
    marginal_rate: float,
    *,
    flat_rate: float = ABGELTUNGSTEUER,
    teilfreistellung: float = TEILFREISTELLUNG,
) -> float:
    """The tax on a euro of equity-fund gain for someone at `marginal_rate`.

    The flat rate applies unless the personal rate is lower, in which case
    the gains are taxed with the rest of the income (§32d Abs. 6). Either
    way only the part the Teilfreistellung leaves is taxed. `marginal_rate`
    is taken as it comes — pass it with the Soli where one is owed.
    """
    if not 0.0 <= marginal_rate < 1.0:
        raise ValueError("marginal_rate must be within [0, 1)")
    return min(flat_rate, marginal_rate) * (1.0 - teilfreistellung)


@dataclass(frozen=True, slots=True)
class WithdrawalYear:
    """One year of a withdrawal plan."""

    year: int  # 1 is the first year of drawing
    gross: float  # sold during the year to live on
    sale_tax: float  # on the gain share of those sales
    advance_tax: float  # last year's Vorabpauschale, paid by a sale of its own
    net: float  # what is left to spend: gross less its sale tax
    real_net: float  # the same in the euros of the first year
    capital: float  # at the end of the year
    cost_basis: float
    advance_tax_due: float = 0.0  # this year's Vorabpauschale tax, owed next January


def withdrawal_plan(
    capital: float,
    cost_basis: float,
    *,
    withdrawal_rate: float,
    yearly_return_rate: float,
    yearly_inflation_rate: float = 0.0,
    tax_rate: float = 0.0,
    vorabpauschale_rate: float = 0.0,
    years: int = 30,
) -> list[WithdrawalYear]:
    """Draw `withdrawal_rate` of the starting capital a year, raised with inflation.

    The year's amount is sold in twelve equal parts, each after that month's
    growth — the convention of `Etf.absorb`. Every sale realizes the gain
    share of what it sells (average cost) and is taxed at `tax_rate`. The
    Vorabpauschale is assessed on what is held at the end of each year, as
    `Etf` does; it is a tax on the portfolio's growth rather than on the
    income drawn, so the next January the portfolio pays it itself, by
    selling enough to cover it and the tax on that sale, and the income is
    not reduced. When the capital runs out the plan pays what is left and
    then nothing.
    """
    if capital < 0.0 or cost_basis < 0.0:
        raise ValueError("capital and cost_basis must be >= 0")
    if not 0.0 <= withdrawal_rate <= 1.0:
        raise ValueError("withdrawal_rate must be within [0, 1]")
    monthly_rate = (1.0 + yearly_return_rate) ** (1.0 / 12.0) - 1.0
    yearly_factor = 1.0 + yearly_return_rate
    target = withdrawal_rate * capital
    advance_due = 0.0
    plan = []
    for year in range(1, years + 1):
        opening = capital
        sold = 0.0
        sale_tax = 0.0
        advance_tax = advance_due
        advance_due = 0.0
        for month in range(12):
            capital *= 1.0 + monthly_rate
            if month == 0 and advance_tax > 0.0 and capital > 0.0:
                gain_share = max(0.0, 1.0 - cost_basis / capital)
                bill = min(advance_tax / (1.0 - gain_share * tax_rate), capital)
                cost_basis *= 1.0 - bill / capital
                capital -= bill
            amount = min(target / 12.0, capital)
            if amount > 0.0:
                gain_share = max(0.0, 1.0 - cost_basis / capital)
                sale_tax += amount * gain_share * tax_rate
                cost_basis *= 1.0 - amount / capital
                capital -= amount
                sold += amount
        if vorabpauschale_rate > 0.0 and capital > 0.0:
            # On what is still held, and never more than it gained in the year.
            surviving = min(opening, capital / yearly_factor)
            deemed = min(vorabpauschale_rate * surviving, surviving * (yearly_factor - 1.0))
            if deemed > 0.0:
                advance_due = deemed * tax_rate
                cost_basis += deemed
        net = sold - sale_tax
        plan.append(
            WithdrawalYear(
                year=year,
                gross=sold,
                sale_tax=sale_tax,
                advance_tax=advance_tax,
                net=net,
                real_net=net / (1.0 + yearly_inflation_rate) ** (year - 1),
                capital=capital,
                cost_basis=cost_basis,
                advance_tax_due=advance_due,
            )
        )
        target *= 1.0 + yearly_inflation_rate
    return plan


def average_real_income(plan: Sequence[WithdrawalYear], *, years: int | None = None) -> float:
    """The plan's yearly net income in first-year euros, averaged over `years`."""
    span = list(plan if years is None else plan[:years])
    if not span:
        raise ValueError("the plan is empty")
    total = 0.0
    for entry in span:
        total += entry.real_net
    return total / len(span)


def gompertz_survival(modal_age: float = 91.0, spread: float = 9.0) -> Callable[[float, float], float]:
    """A survival curve: the chance that someone aged `age` lives `years` more.

    Gompertz's law — the death rate grows exponentially with age — with the
    age at which most adults die (`modal_age`) and how tightly deaths gather
    around it (`spread`). The defaults give a 67-year-old about 21 more
    years: today's German period tables (about 16 for men and 19 for women
    at 67) plus the improvement to be expected by the 2060s. An insurer
    prices with a longer life than that; this is meant to be a person's own
    expectation.
    """
    if spread <= 0.0:
        raise ValueError("spread must be > 0")

    def survival(age: float, years: float) -> float:
        hazard = math.exp((age - modal_age) / spread)
        return math.exp(-hazard * (math.exp(years / spread) - 1.0))

    return survival


def life_expectancy(age: float, survival: Callable[[float, float], float]) -> float:
    """Expected further years of life under `survival`, by monthly summation."""
    total = 0.0
    for month in range(1, 12 * 60 + 1):
        total += survival(age, month / 12.0) / 12.0
    return total


def annuity_factor(
    age: float,
    *,
    yearly_discount_rate: float,
    yearly_increase_rate: float = 0.0,
    survival: Callable[[float, float], float] | None = None,
) -> float:
    """The present value of 1 a year for life, paid monthly, from `age`.

    The payment rises by `yearly_increase_rate` on every anniversary, is
    discounted at `yearly_discount_rate` and weighted with the chance of
    being alive to receive it.
    """
    if survival is None:
        survival = gompertz_survival()
    total = 0.0
    for month in range(12 * 60):
        years = month / 12.0
        payment = (1.0 + yearly_increase_rate) ** (month // 12) / 12.0
        total += payment * survival(age, years) / (1.0 + yearly_discount_rate) ** years
    return total


def indexed_equivalent(
    level_payment: float,
    *,
    age: float,
    yearly_inflation_rate: float,
    yearly_discount_rate: float,
    yearly_increase_rate: float = 0.0,
    survival: Callable[[float, float], float] | None = None,
) -> float:
    """The inflation-linked first payment worth as much as a nominal pension.

    `level_payment` is the first payment of a pension that rises by
    `yearly_increase_rate` a year (zero: it never rises). The result is the
    first payment of one that rises with `yearly_inflation_rate` instead and
    has the same present value at `yearly_discount_rate` over the lifetime
    `survival` describes. For a pension that never rises, 2% inflation and
    a 3% discount rate it is about a fifth less.

    All of it is nominal: both payments are euros of the year they are paid
    in, and the discount rate is a nominal one (an insurer's
    Gesamtverzinsung, not a real rate). The result is in the euros of the
    first payment's year, like `level_payment`; deflate it from that year,
    not from a later one.
    """
    nominal = annuity_factor(
        age,
        yearly_discount_rate=yearly_discount_rate,
        yearly_increase_rate=yearly_increase_rate,
        survival=survival,
    )
    indexed = annuity_factor(
        age,
        yearly_discount_rate=yearly_discount_rate,
        yearly_increase_rate=yearly_inflation_rate,
        survival=survival,
    )
    return level_payment * nominal / indexed
