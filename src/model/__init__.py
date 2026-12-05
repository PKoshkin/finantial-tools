"""A component-based personal financial model.

A forecast is a `FinancialModel` plus the components it is made of. Every
component type influences the simulation in its own way; some can appear at
most once (the home you live in, the rent you pay), others any number of times
(buy-to-let flats, salaries, portfolios).

    from src.model import FinancialModel, Salary, Spending, Home, Mortgage, Etf

    model = FinancialModel(
        components=[
            Salary(monthly_amount=5_000, yearly_increase_rate=0.02),
            Spending(monthly_amount=2_000),               # follows the model's inflation
            Home(
                price=450_000,
                yearly_price_increase_rate=0.03,
                mortgage=Mortgage(
                    interest_rate=0.038,
                    down_payment_rate=0.10,
                    fees_rate=0.10,
                    yearly_repayment_rate=0.015,
                    refinancing_years=10,
                    sondertilgung_yearly_rate=0.05,
                ),
            ),
            Etf(initial_capital=100_000, yearly_return_rate=0.07, tax_rate=0.26375),
        ],
        years=30,
        yearly_inflation_rate=0.02,
    )
    df = model.run()

    # sweeps return new models, never mutate this one
    without_extra_repayments = model.replaced("home.mortgage", sondertilgung_yearly_rate=0.0)

Model semantics — the details that decide what the numbers mean:

- Monthly simulation, yearly reporting. Portfolios compound monthly:
  `capital = capital * (1 + r_m) + contribution`, i.e. growth comes first.
- Every yearly rate names how it becomes a monthly one, via `Compounding`.
  A mortgage's Sollzins is `NOMINAL` (`rate / 12` a month, so 3.8% a year
  accrues to 3.867% effective — the loan the bank actually sells); a quoted
  market return or inflation figure is `EFFECTIVE` (`(1 + rate) ** (1/12) - 1`,
  so twelve months reproduce it exactly). Both are overridable per component;
  the defaults are the conventions every pinned figure was computed with.
- Yearly escalations — salary raises, rent increases, property appreciation —
  are applied once a year and never converted to a monthly rate, so no
  compounding convention applies to them.
- Row 0 is the state immediately after the t=0 purchases: the loan is
  outstanding, the down payment has become property equity, the purchase fees
  are already sunk.
- A mortgage is an annuity: the payment is `loan * (interest + repayment) / 12`,
  recomputed from the outstanding principal every `refinancing_years`, and it
  stops as soon as the loan is repaid — the freed cash flows into the sink.
- Sondertilgung: a fraction of the ORIGINAL loan is withheld from the leftover
  every month and applied to the principal at year end. Whatever the loan can
  no longer use goes into the sink instead.
- Portfolio taxation: capital gains tax on `capital - cost basis`, reported in
  the `*_after_tax` columns; the gross capital keeps compounding untaxed until
  sale. Selling reduces the cost basis proportionally to the sold share of the
  portfolio (average-cost method). When the sink sells to cover a deficit it
  pays that tax on the spot: it sells enough to cover the deficit and the tax
  on the gain share of what it sold (`yearly_sale_tax`).
- A yearly withdrawal is taken at year end, after the Sondertilgung, taxed on
  its gain part, and considered consumed rather than reinvested.
- Spending grows monthly with inflation; salaries, rent, rental income and a
  flat's operating costs grow once a year, after the row for that year has
  been emitted.
- Rental taxation: a flat with `RentalTaxation` publishes its yearly
  Einkünfte aus Vermietung und Verpachtung (rent − deductible operating costs
  − loan interest − AfA on `(price + fees) * building_share`, at a schedule
  that may start with a special rate and stops at the write-off) to the
  `GermanHousehold`, which re-assesses the year's income tax with it — the
  cash effect rides the July settlement of the following year, and a
  profit's tax is asked for in advance from then on. Losses offset wage
  income within their year only (no Verlustvortrag).
- Basisrente: a `RuerupPension` takes its contribution out of the leftover
  like a fixed `Etf` contribution (so `monthly_invested` counts it), but its
  value never joins `etf_capital` — it can only ever become a pension. Once
  a contract exists, a year's growth of `etf_capital` therefore falls short
  of `12 * monthly_invested` by the contributions. The household deducts
  the contributions within the §10 Abs. 3 cap at assessment, so the saving
  arrives with the next July refund; from Rentenbeginn the pension is paid
  in its own `PENSION` cash phase and taxed in full the same way.
- Retirement: an `Earner` with a `Retirement` draws its salary for
  `working_months` and a Regelaltersrente from the next month, given as
  model year 1's figure (Entgeltpunkte at `model_rentenwert`, which squares
  the January raises with the real July ones) and raised with the
  Rentenwert every year. Only a
  Rentenbeginn from 2058, taxed in full, is accepted. Nothing is withheld
  from a pension: the first retired year's tax is a back-payment with the
  next July settlement, the years after pay theirs in advance. In retirement
  the KVdR share comes out of a statutory earner's pension, while a private
  contract continues with the pension fund's subsidy (half the premium at
  most); both are deducted at assessment.
- Vorauszahlungen (§37 EStG): what an assessment leaves unpaid after the tax
  withheld at source is also asked for in advance, a quarter on each of 10
  March, June, September and December (`yearly_prepaid_tax`), none under
  400 € a year and a raise only by 100 € a date. The Bescheid comes with the
  July settlement, so the year's first two dates pay the rate in force
  before it and the last two the rest of the new amount; the next settlement
  credits what was paid.
- Insurance deductions: the unemployment contribution counts toward payroll
  and assessment only as far as it fits the 1,900 € bucket (§10 Abs. 4) next
  to the health-and-care deduction — irrelevant on a statutory wage, decisive
  for a privately insured earner with a small Basisabsicherung. A private
  contract's `monthly_rebate` (Beitragsstundung) reduces cash only, never the
  tax figures.
- Fund taxes: with `vorabpauschale_rate` an `Etf` owes the yearly advance of
  §18 InvStG — the deemed yield on the value a year opened with, capped at
  the year's gain, taxed at `tax_rate`, debited the next January and added
  to the cost basis. With `taxable_share` it reports its income to the
  `GermanHousehold`, which grants the Sparer-Pauschbetrag and taxes the rest
  at the personal rate where that is lower; the difference
  (`yearly_capital_tax_refund`) comes back with the July settlement.
- Altersvorsorgedepot: contributions leave the leftover like a Basisrente's,
  the Zulage is credited the following May, the household runs the §10a
  Günstigerprüfung at assessment, nothing inside is taxed, and the payout
  plan pays the remaining capital over the remaining months, taxed in full.
- A career may pause (`Earner.unpaid_leave`) or end long before the pension
  (`Retirement.gap_months`): such months pay no wage, and a privately
  insured earner owes the whole premium in them.
- A `Loan` is paid out into the sink at t=0, before the purchases are paid
  for, and repaid as an annuity; its balance is taken off
  `estimated_total_capital` but is no part of `total_loan`.
- Monthly flow columns (interest, repayment, leftover, spending, ...) are
  averages over the 12 months of that year.
- Every column is in nominal euros of its own year. Today's euros are those
  of model year 1: a flow of year k is divided by `(1 + inflation) ** (k - 1)`
  (`flow_in_todays_euros`), a balance at the end of year k by
  `(1 + inflation) ** k` (`balance_in_todays_euros`). The balance's deflator
  on a flow makes the flow look one year's inflation too small. `Spending`
  alone rises monthly, from `monthly_amount` in January, so its flows show
  0.92% above that figure in today's euros (at 2%). Cumulative columns add
  up euros of many years and have no single deflator.
- `monthly_leftover` is the household surplus before anything is withheld from
  it; `monthly_invested` is the part that reached the portfolios. The gap is
  exactly `yearly_sondertilgung / 12`, the money the principal took — so a plan
  can show a healthy leftover while the portfolio shrinks. A reserve the loan
  could not absorb comes back to the sink at year end and counts as invested.
  At year 0 no month has run yet and the two are equal.
- The sink may go NEGATIVE when the cash flow cannot fund the plan: the
  uncovered deficit keeps compounding at the portfolio's rate, i.e. an implicit
  loan. Check feasibility (e.g. `(df.etf_capital < 0).any()`) before trusting a
  comparison.
"""

from .component import (
    Cardinality,
    CashDraw,
    CashFlow,
    CashPhase,
    Compounding,
    FinancialComponent,
    ModelParams,
    MonthContext,
    SetupContext,
    YearContext,
)
from .components import (
    REMAINDER,
    AltersvorsorgeDepot,
    Altersvorsorgezulage,
    Earner,
    Etf,
    GermanHousehold,
    Home,
    InvestmentProperty,
    Loan,
    Mortgage,
    OneOffCost,
    OneOffSpending,
    OperatingCosts,
    PrivateHealthInsurance,
    Rent,
    RentalTaxation,
    Retirement,
    RuerupAnnuity,
    RuerupCosts,
    RuerupPension,
    Salary,
    Spending,
)
from .german_tax import TaxSystem
from .model import FinancialModel
from .reporting import (
    FLAT_COLUMNS,
    balance_in_todays_euros,
    calculate_early_repayment_penalty,
    flat,
    flow_in_todays_euros,
    payoff_year,
)

__all__ = [
    "FLAT_COLUMNS",
    "REMAINDER",
    "AltersvorsorgeDepot",
    "Altersvorsorgezulage",
    "Cardinality",
    "CashDraw",
    "CashFlow",
    "CashPhase",
    "Compounding",
    "Earner",
    "Etf",
    "FinancialComponent",
    "FinancialModel",
    "GermanHousehold",
    "Home",
    "InvestmentProperty",
    "Loan",
    "ModelParams",
    "MonthContext",
    "Mortgage",
    "OneOffCost",
    "OneOffSpending",
    "OperatingCosts",
    "PrivateHealthInsurance",
    "Rent",
    "RentalTaxation",
    "Retirement",
    "RuerupAnnuity",
    "RuerupCosts",
    "RuerupPension",
    "Salary",
    "SetupContext",
    "Spending",
    "TaxSystem",
    "YearContext",
    "balance_in_todays_euros",
    "calculate_early_repayment_penalty",
    "flat",
    "flow_in_todays_euros",
    "payoff_year",
]
