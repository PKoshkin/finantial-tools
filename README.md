# finantial-tools

Personal financial planning tools built around **one model made of components**.

## Structure

```
src/model/                  # the model: FinancialModel + the component types
src/model/german_tax.py     # the German rules as pure functions
src/model/retirement_income.py  # from a pot or a pension to a monthly income
tests/                      # test suite (pytest)
tests/golden/               # pinned forecasts the model must reproduce
scripts/                    # notebook execution and output diffing
notebook/                   # analyses; each notebook = the same model, different components
artifacts/baseline/         # reference notebook run
pages/                      # self-contained interactive HTML pages
```

## The model

A forecast is a `FinancialModel` and the components it is built from. The model
holds only what every component shares — the horizon, the starting age,
inflation. Everything else (income, spending, rent, property, portfolios) is a
component, and each component type influences the simulation in its own way.

```python
from src.model import Etf, FinancialModel, Home, Mortgage, Salary, Spending

model = FinancialModel(
    components=[
        Salary(monthly_amount=5_000, yearly_increase_rate=0.02),
        Spending(monthly_amount=2_000),              # follows the model's inflation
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
    start_age=35,
    yearly_inflation_rate=0.02,
)
df = model.run()
```

### Model parameters

| Parameter | Meaning |
|---|---|
| `years` | horizon; the forecast has `years + 1` rows |
| `start_age` | optional; adds an `age` column, changes nothing else |
| `yearly_inflation_rate` | default growth for `Spending` |
| `safe_withdrawal_rate` | reporting only, feeds `monthly_costs_not_covered_by_safe_withdrawal` |

### Components

| Component | How many | Parameters |
|---|---|---|
| `Salary` | any | `monthly_amount`, `yearly_increase_rate` |
| `GermanHousehold` — gross salaries under German taxation | 0 or 1 | `earners` (1-2 × `Earner`), `joint`, `tax_classes`, `n_children`, `tax` (a `TaxSystem`) |
| `Spending` | any | `monthly_amount`, `yearly_increase_rate` (`None` → the model's inflation), `compounding` |
| `Rent` — your own housing | 0 or 1 | `monthly_amount`, `yearly_increase_rate` |
| `Home` — the place you live in | 0 or 1 | `price`, `yearly_price_increase_rate`, `mortgage` |
| `OneOffSpending` — a single payment in one month | any | `amount`, `month` |
| `InvestmentProperty` — bought to rent out | any | the above plus `monthly_rental_income`, `yearly_rental_income_increase_rate`, `rental_increase_steps`, `operating_costs`, `one_off_costs`, `vacancy_rate`, `taxation` |
| `Loan` — borrowed at the start, repaid as an annuity | any | `amount`, `interest_rate`, `yearly_repayment_rate`, `deductible`, `compounding` |
| `Etf` — a portfolio | any | `initial_capital`, `yearly_return_rate`, `tax_rate`, `monthly_investment`, `yearly_withdrawal_rate`, `vorabpauschale_rate`, `taxable_share`, `compounding` |
| `RuerupPension` — a Basisrente | any | `monthly_contribution`, `contribution_months`, `yearly_return_rate`, `elapsed_months`, `initial_value`, `deferral_months`, `start_delay_months`, `costs` (`RuerupCosts`), `annuity` (`RuerupAnnuity`), `compounding` |
| `AltersvorsorgeDepot` — the subsidised account of 2027 | any | `monthly_contribution`, `contribution_months`, `yearly_return_rate`, `yearly_cost_rate`, `deferral_months`, `start_delay_months`, `payout_months`, `zulage` (`Altersvorsorgezulage`), `compounding` |

Every component also takes a `name`, which prefixes its own result columns.

`Mortgage` is not a component but a value object nested in a property
(`interest_rate`, `down_payment_rate`, `fees_rate`, `yearly_repayment_rate`,
`refinancing_years`, `sondertilgung_yearly_rate`, `compounding`), because a loan
here always belongs to one property and is derived from its price. A rental
flat nests two more value objects the same way: `OperatingCosts` and
`RentalTaxation` (see below). An `Earner` may nest a `Retirement` (see
below) and a `PrivateHealthInsurance`
(`monthly_premium`, `monthly_care_premium`, `deductible_share`,
`yearly_increase_rate`, `monthly_rebate` — a Pauschalerstattung netted against
the debit, cash-only: payroll and assessment keep using the full contract
figures). The payroll chain is pinned against a real 2026 DATEV payslip in
`tests/test_real_payslips.py`.

### The July settlement and the Vorauszahlungen

`GermanHousehold` withholds wage tax month by month and assesses the year at
its end; the difference, a refund or a back-payment, joins the next July's
cash (`yearly_refund_received`). What an assessment leaves unpaid after the
tax withheld at source the Finanzamt also asks for in advance, from its
Bescheid on: Vorauszahlungen under §37 EStG, a quarter of that shortfall on
10 March, June, September and December (`yearly_prepaid_tax`). None are set
under 400 € a year, a rate in force is raised only by at least 100 € a date
and lowered whenever the assessment says so (`quarterly_prepayment`). The
Bescheid is taken to come with the July settlement, so March and June still
pay the old rate and the rest of the year's new amount falls on September
and December. A new income — a rental profit, a pension nothing is withheld
from — is therefore paid for as next July's back-payment in its first year
and in advance after that, and each settlement credits what was prepaid. A
Finanzamt may also set Vorauszahlungen from an income it expects; the model
only reads the last assessment. Neither the settlement nor the
Vorauszahlungen are part of `monthly_amount`.

Rates of return are per component: two portfolios can grow at different rates
and be taxed differently.

### Rental taxation

A bare `InvestmentProperty` treats its rent as tax-free cash. Three optional
parameters model a German buy-to-let properly:

```python
InvestmentProperty(
    price=510_000,
    monthly_rental_income=2_820,            # Nettokaltmiete incl. Stellplatz
    yearly_rental_income_increase_rate=0.02,
    yearly_price_increase_rate=0.02,
    mortgage=Mortgage(interest_rate=0.045, down_payment_rate=0.0,
                      fees_rate=0.12, yearly_repayment_rate=0.015),
    operating_costs=OperatingCosts(
        monthly_deductible=150.0,           # non-recoverable Hausgeld, Grundsteuer, ...
        monthly_own_reserve=206.0,          # own maintenance reserve: cash, not deductible
        yearly_increase_rate=0.02,
    ),
    vacancy_rate=0.0,                       # share of rent lost to vacancy
    taxation=RentalTaxation(afa_rate=0.03, building_share=0.96),
)
```

With `taxation` set the flat publishes its yearly Einkünfte aus Vermietung und
Verpachtung — rent minus deductible costs, loan interest and AfA — to the
model's `GermanHousehold` (required then; the model refuses to build without
one). The household re-assesses its income tax with that result in the zvE, so
a rental loss becomes a refund and a profit a back-payment, arriving with the
July settlement of the *following* year like any other — and a profit's tax is
asked for in advance from then on. The AfA base is
`(price + purchase fees) * building_share`, depreciating at `afa_rate` a year
plus, in the first `special_afa_years` years, `special_afa_rate` on top — the
shape of a §7b Sonder-AfA, `RentalTaxation(afa_rate=0.0385, building_share=0.8,
special_afa_rate=0.05, special_afa_years=4)` — until the base is written off:
the last year takes what is left, the years after deduct nothing. The schedule
is pinned against a broker's two-sheet calculation in
`tests/test_afa_schedule.py`. `OperatingCosts(monthly_relief=200.0,
relief_years=1)` takes that much off the deductible costs in the first model
years — a seller who lets the rooms himself for a year at no manager's fee:
what is not paid is not deducted either.

Three more things a real flat brings. `rental_increase_steps=((6, 0.025),)`
raises the rent by 2.5% at the end of each of the first six years and by the
plain rate afterwards — a Staffelmiete that runs out.
`one_off_costs=(OneOffCost(year=10, amount=36_000),)` is a single large bill
in January of that year, Erhaltungsaufwand deducted in full unless
`deductible=False`. And a second loan next to the mortgage is a component of
its own:

```python
Loan(amount=40_000, interest_rate=0.0565, yearly_repayment_rate=0.037, deductible=True)
```

It is paid out into the sink before the purchase is paid for, so it funds the
down payment and the fees like own money; `deductible=True` publishes its
interest as a negative rental result (Schuldzinsen). Its balance is reported
as `loan.balance` and taken off `estimated_total_capital`, but stays out of
`total_loan`.

Whether upkeep is deductible is a choice of where you put it:
`monthly_deductible` for what is actually spent on the flat,
`monthly_own_reserve` only for money that is set aside and never deducted.
Over a horizon in which the reserve is spent, the first is the right place.

Deliberate simplifications: umlagefähige Kosten are not modelled (they cancel
between the Warmmiete and the expenses — the rent here is a Nettokaltmiete);
a vacancy reduces the collected rent *and* the taxable result, unlike planning
calculators that book a kalkulatorischer Mietausfall on top of full rent;
losses only offset income within their year (no Verlustvortrag); and the final
year's tax settlement falls beyond the horizon and is dropped — conservative
for a refund, but for a profitable flat it means the part of the last year's
rental tax its Vorauszahlungen did not cover is never charged.

### Basisrente (Rürup)

A `RuerupPension` is a fondsgebundene Basisrente: a monthly contribution goes
in, the insurer's costs come out, the rest follows the funds, and at
Rentenbeginn the value becomes a lifelong pension — never cash, so it stays
out of `etf_capital` and reports only its own `ruerup.*` columns.

```python
RuerupPension(
    monthly_contribution=500,
    contribution_months=468,                # the last contribution; the pension starts next month
    yearly_return_rate=0.06,                # the funds' own growth, after their TER
    elapsed_months=14,                      # contract months before the model start
    initial_value=None,                     # Vertragswert at the start; None rebuilds it
    costs=RuerupCosts(acquisition_rate=0.025, acquisition_months=60,
                      contribution_rate=0.045, capital_rate=0.004),
    annuity=RuerupAnnuity(factor=24.256667, bonus_rate=0.0187),  # the insurer's since 12.2024, not guaranteed
)
```

Each month the value grows, loses `capital_rate / 12`, and takes the
contribution minus `contribution_rate` and, during the first
`acquisition_months`, an equal slice of the acquisition cost
(`acquisition_rate` of the agreed contribution sum). That recursion
reproduces a real NÜRNBERGER contract's tabulated values to within 20 € in
the early years and 0.015% after 39 (`tests/test_ruerup.py`). The pension is `capital * (factor / 10_000
+ bonus_rate / 12)` a month; the default `factor` is the tariff's guaranteed
21.246830. The documents of 2024 illustrate 24.996271 plus a 1.87% Zusatzrente,
40.58 € per 10,000 €; every § 7a certificate since 12.2024 converts at 39.84 €,
which the notebooks split into a base of 24.256667 and the same 1.87%.

The model needs a `GermanHousehold`, which deducts the contributions within
the §10 Abs. 3 cap (`basisrente_cap`: 30,826 € per person in 2026, shared
with both halves of the statutory pension contribution). A Basisrente is not
part of payroll, so the saving arrives as next July's refund. The pension is
taxed in full: the Besteuerungsanteil is 100% from a 2058 Rentenbeginn on.
A rise in the contribution is a second `RuerupPension` for the extra amount,
ending in the same month, which is how the insurer books it.

Deliberate simplifications: no Beitragsfreistellung, no early or late
Rentenbeginn, no survivors' pension, no health contributions on the pension
(a KVdR member owes none on a Basisrente), deterministic returns (so no
kursorientiertes Ablaufmanagement). The pension is taxed as the first
earner's, its first year's tax as next July's back-payment and the years
after in advance, like every pension here; give the
household a `Retirement` to have it paid next to the statutory pension
rather than on top of a running salary.

### Retirement

An `Earner` with a `Retirement` stops drawing a salary after
`working_months` from the model start and draws a Regelaltersrente from the
next month on, so one run covers working life and old age:

```python
Earner(
    monthly_gross=100_000 / 12,
    yearly_increase_rate=0.033,
    retirement=Retirement.from_entgeltpunkte(
        79.35,                              # the Entgeltpunkte at Rentenbeginn
        working_months=454,                 # January 2026 – October 2063
        yearly_increase_rate=None,          # None: the TaxSystem's pension growth
    ),
)
Retirement(working_months=454, monthly_pension=3_341)   # or model year 1's figure, taken as it is
```

`german_tax.entgeltpunkte(yearly_gross, system)` gives the points a year's
wage earns — the wage, capped at the pension ceiling, over the
Durchschnittsentgelt (`TaxSystem.average_pay`) — for building a pension from
a Versicherungsverlauf and a salary instead of a ready-made estimate.

The pension follows the Rentenwert every year from the model start, before
and after Rentenbeginn, applied at the year boundary like every other
escalation (the real one comes in July). So that the January steps pay what
the July ones do, `from_entgeltpunkte` values the points at
`german_tax.model_rentenwert(g)` = 42.52 × (1 + g/2) / (1 + g), 42.10 € at
2%: every calendar year from 2027 then pays the average of its two halves.
The 40.79 € in force in January 2026 would pay about 3% too little in every
later year, and the 42.52 € a Renteninformation states from July 2026 about
1% too much. The Rentenwert grows at `TaxSystem.yearly_pension_growth`, 2% a
year by default — with prices, so at the model's 2% inflation the pension
keeps its value in today's euros. That is the cautious reading: the Rentenversicherungsbericht 2026 has pensions
+46.2% to 2040, about 2.8% a year, the Sicherungsniveau held at 48% to 2031
and down to 46.4% in 2040, and `yearly_pension_growth=0.028` reproduces it;
wages grow 3.3%. The pension is taxed in full, which is why the
household refuses a Rentenbeginn before 2058 — the first cohort with a
Besteuerungsanteil of 100% (`besteuerungsanteil`); an earlier one keeps a
Rentenfreibetrag frozen in euros, which is not modelled. Nothing is withheld:
the first retired year's tax is a back-payment with next July's settlement,
the years after pay theirs as Vorauszahlungen, and when a month's cash falls
short the sink sells shares, at the gain tax those sales cost. In the year of
retirement the salary months are
withheld and capped month by month, the pension months follow, and one
assessment covers both.

Health and care in retirement: a statutorily insured earner joins the
Krankenversicherung der Rentner and pays half of 14.6% plus half the
Zusatzbeitrag, and the whole care contribution, out of the pension, up to the
health ceiling (`retiree_contributions`); a privately insured one keeps the
contract, and the pension fund pays half the general rate plus half the
average Zusatzbeitrag on the pension, at most half the health premium and
nothing toward care (`pension_subsidy`, §106 SGB VI). Both are deductible:
the KVdR contributions in full, since a pension carries no Krankengeld; the
private premium's basic share less that subsidy. `monthly_pension` reports
the statutory pensions paid, `yearly_social_contributions` includes the KVdR
contributions, and `monthly_amount` is the year's average net cash.

The figures are pinned against the retirement month the NÜRNBERGER documents
illustrate and the HanseMerkur contract (`tests/test_retirement.py`). Out of
scope: early or deferred retirement, a pension that began before the model
start, Hinzuverdienst, survivors' pensions, a private premium that falls at
65, and children who grow up — `n_children` keeps its Kindergeld for the
whole horizon. A horizon beyond 69 years needs
`TaxSystem(rich_threshold_frozen=False)`: by then the drifting 42% border
would pass the 45% border frozen at 277,826 €.

### A career with holes

Two things a working life does besides ending at 67:

```python
Earner(
    monthly_gross=103_000 / 12,
    unpaid_leave=((17, 20),),               # May 2027 to December 2028, in model months
    retirement=Retirement(
        working_months=252,                 # the last salary is December 2046
        gap_months=202,                     # the pension still starts in November 2063
        monthly_pension=1_800,              # what the shorter career earns: yours to state
    ),
)
```

An unpaid month pays no wage and owes no wage tax or contribution; the
salary keeps its raises and resumes at the raised figure. A privately insured
earner pays the whole premium alone in such a month — no employer subsidy, so
more of it is deductible, and a year spent entirely like that has the 2,800 €
bucket of §10 Abs. 4 instead of 1,900 €. A statutorily insured one is taken
to stay covered free of charge. Elterngeld and its Progressionsvorbehalt are
not modelled. The months between the last salary and the pension are the
same kind of month.

Jointly assessed spouses share one §10 Abs. 4 bucket, the sum of their two:
with two alike earners that changes nothing, but a spouse who pays a whole
premium alone uses up the room the other would have had for the unemployment
contribution.

### Fund taxes: the Vorabpauschale and the assessment

By default an `Etf` is taxed once, at `tax_rate` on the gain share of what it
sells. Two switches bring it closer to a German broker account:

```python
Etf(
    yearly_return_rate=0.07,
    tax_rate=0.26375 * 0.7,                 # Abgeltungsteuer with Soli, after the Teilfreistellung
    vorabpauschale_rate=0.7 * 0.032,        # 70% of the Basiszins (3.20% for 2026)
    taxable_share=0.7,                      # report the income to the household
)
```

`vorabpauschale_rate` charges the yearly advance of §18 InvStG: the deemed
yield on the value a year opened with — a twelfth less for every full month
before a purchase, never more than the year's gain — taxed at `tax_rate`,
debited the following January and added to the cost basis. Over a decade it
costs under 1% of the after-tax wealth, over 37 years at 7% about 9%, which
is what a tax-free wrapper (a Basisrente, an Altersvorsorgedepot) is spared.

`taxable_share` hands the fund income to the `GermanHousehold`, which grants
the Sparer-Pauschbetrag (1,000 € a person) and taxes the rest at the personal
rate where that is lower than the flat one (§32d Abs. 6); the difference
(`yearly_capital_tax_refund`) comes back with the July settlement. For
anyone taxed above 25% that is only the allowance; for a household living
off its portfolio without a wage it is most of the tax.

### Altersvorsorgedepot

The account that replaces Riester for contribution years from 2027
(Altersvorsorgereformgesetz, BGBl. 2026 I Nr. 156):

```python
AltersvorsorgeDepot(
    monthly_contribution=150.0,             # 1,800 € a year: the subsidised ceiling
    contribution_months=442,
    start_delay_months=12,                  # from January 2027
    yearly_return_rate=0.0692,
    payout_months=216,                      # an Auszahlungsplan from 67 to 85
)
```

The Zulage — 50% of the first 360 € a year and 25% from there to 1,800 €,
540 € at most (`Altersvorsorgezulage`) — is credited to the account the
following May. At assessment the household runs the Günstigerprüfung of §10a:
where deducting the contributions and the Zulage saves more tax than the
Zulage is worth, the deduction stands and the Zulage is added back to the
tax, so only the excess arrives with the July refund
(`yearly_altersvorsorge_deduction`). Nothing inside the account is taxed.
From the first payout month it pays the remaining capital divided by the
remaining months, taxed in full as pension income. The statute's own worked
figures (467.15 € of refund at 42% with Soli, 162 € at 30%) are pinned in
`tests/test_altersvorsorge.py`. Out of scope: contributions above the
ceiling, the Kinderzulage, a lifelong annuity or lump sum as payout.

A `RuerupPension` can be put on the same footing: `deferral_months` lets a
contract rest without contributions before Rentenbeginn, and
`start_delay_months` starts it after the model does — which together make a
one-off Zuzahlung in any year a contract of one contribution.

### From a pot to an income

`src/model/retirement_income.py` turns what is there at 67 into money to live
on, so that a fund, a pension and an account can be compared:
`withdrawal_plan` draws a fixed share of a portfolio's starting value a year,
raised with inflation, and taxes each sale on its gain share (the
Vorabpauschale is paid by the portfolio, not out of the income);
`capital_gains_rate` is the flat rate or the personal one, whichever is
lower, on the 70% that is taxable; `indexed_equivalent` restates a pension
that never rises as the smaller one that would follow prices, for the same
money over an expected lifetime (`annuity_factor`, `gompertz_survival`).

### One year, without a forecast

Not every question needs a simulation. `src/model/german_tax.py` holds the
German rules as pure functions over plain numbers, and `employee_year` runs the
whole chain for a single calendar year — from what an employee costs the
employer down to what the year is finally worth:

```python
from src.model.german_tax import TaxSystem, employee_year

year = employee_year(100_000, TaxSystem())     # single, childless, statutory
year.employer_cost                             # 117,958.63
year.net                                       #  58,014.36
year.take_home_share                           #       0.4918
```

Married, with children, privately insured or on another Steuerklasse are
keyword arguments; `GermanHousehold` runs the same arithmetic inside the engine
and the two are pinned against each other in the tests. Two cautions. The
employer cost covers the four social insurance branches only — the Umlagen
U1/U2, the Insolvenzgeldumlage and the accident insurance are not modelled, so
a real employer pays another one to two percent of the gross. And `net` is what
the year is worth once the tax return has settled, while `net_paid_out` is the
twelve payslips; `refund` is the difference between them.

### How a yearly rate becomes a monthly one

Every yearly rate that the simulation needs monthly says which convention it is
quoted in, via `Compounding` — the two coexist because that is how the real
figures are quoted:

| | monthly | 3.8% a year works out to | default for |
|---|---|---|---|
| `NOMINAL` | `rate / 12` | 3.867% effective | `Mortgage` — a Sollzins accrues monthly, which is the loan the bank sells |
| `EFFECTIVE` | `(1 + rate) ** (1/12) - 1` | 3.800% effective | `Etf`, `Spending` — a quoted return or inflation figure already is the annual figure |

```python
Mortgage(interest_rate=0.038, compounding=Compounding.NOMINAL)    # default
Etf(yearly_return_rate=0.07, compounding=Compounding.EFFECTIVE)   # default
```

A mortgage's convention also splits the annuity, so that `yearly_repayment_rate`
always means the share of the loan repaid in the first year: the payment is the
month's interest plus `loan * yearly_repayment_rate / 12`, which for the nominal
default is the familiar `loan * (interest_rate + yearly_repayment_rate) / 12`.

The defaults are the conventions every pinned figure was computed with, so
overriding one deliberately moves the numbers. On the 30-year model above:
switching the mortgage to `EFFECTIVE` cuts total interest from €110.1k to
€108.5k and leaves more principal outstanding (the annuity shrinks with the
interest); switching the portfolio to `NOMINAL` turns "7% a year" into 7.229%
and lifts final wealth, in nominal euros of year 30, from €2.616m to €2.642m.

Yearly escalations — salary raises, rent increases, property appreciation — are
applied once a year and never converted to a monthly rate, so no convention
applies to them.

### Where the money goes

Every month the components produce signed cash flows in a fixed order — income,
rental income, spending, rent, debt service — and what is left over lands in the
**cash sink**: the `Etf` whose `monthly_investment` is `REMAINDER` (the
default). Exactly one portfolio must be the sink; give the others a fixed
`monthly_investment` amount. `Etf.cash(initial_capital=...)` is a zero-return,
untaxed portfolio, i.e. money in an account.

The sink also pays for the purchases at t=0 (down payment and fees) and covers
deficits by selling — enough to pay the deficit and the `tax_rate` on the gain
share of what it sells, reported as `<sink>.yearly_sale_tax`, the way a broker
withholds the Abgeltungsteuer. Its capital may go **negative** when the cash flow cannot
fund the plan — that is an implicit loan at the portfolio's own rate, so check
`(df.etf_capital < 0).any()` before trusting a comparison.

### Sweeps

Models are immutable; `replaced()` returns a new one, so a sweep never disturbs
the baseline:

```python
model.replaced("home.mortgage", sondertilgung_yearly_rate=0.0)   # a component, or a nested object
model.replaced("etf", yearly_return_rate=0.05)
model.replaced(years=20)                                          # the model's own parameters
model.sweep("home.mortgage", "sondertilgung_yearly_rate", [0.0, 0.03, 0.05])
```

### The forecast

`run()` returns a DataFrame with one row per year (row 0 is the state right
after the t=0 purchases) and two kinds of columns:

- the model-wide totals — `total_loan`, `property_value`, `etf_capital`,
  `estimated_total_capital`, `monthly_leftover`, ... — each the sum over the
  components that feed it;
- a `<component>.<key>` block per component, e.g. `berlin.total_loan`,
  `pension.capital_after_tax`.

`flat(df)` drops the per-component block when you only want to look at the
totals.

Two of those totals are easy to confuse. `monthly_leftover` is the household
surplus **before** anything is withheld from it; `monthly_invested` is the part
that reached the portfolios. The gap is exactly `yearly_sondertilgung / 12` —
the money the principal took — so a plan can report a comfortable leftover
while the portfolio is being drained:

```
year  monthly_leftover  monthly_invested   # 5% Sondertilgung
   1           1192.98           -494.52
   2           1252.62           -434.88
```

Every figure is in **nominal** euros of its own year. To read one in today's
euros — those of model year 1 — use the deflator that matches what it is:

```python
from src.model import balance_in_todays_euros, flow_in_todays_euros

flow_in_todays_euros(df.loc[30, "monthly_spending"], 30, 0.02)   # paid during year 30: ÷ 1.02**29
balance_in_todays_euros(df.loc[30, "etf_capital"], 30, 0.02)     # held at the end of year 30: ÷ 1.02**30
```

A flow divided by the balance's deflator comes out one year's inflation too
small. Salaries, pensions, rents and the tax borders step once a year;
`Spending` rises every month from January's `monthly_amount`, so its yearly
average shows 0.92% above that figure in today's euros (at 2%).
`cumulative_interest_paid` adds up euros of many years: deflate the yearly
amounts instead.

Model semantics — year-0 row, tax and cost-basis treatment, the Sondertilgung
reserve, withdrawal ordering — are documented in the module docstring of
[src/model/\_\_init\_\_.py](src/model/__init__.py); the exact order in which the
engine calls the component hooks is in
[src/model/model.py](src/model/model.py).

## Notebooks

All notebooks build the same kind of model and differ only in components:

- `buy_vs_rent.ipynb` — buy your home with a mortgage vs rent + invest in ETF
- `sondertilgung_vs_etf.ipynb` — extra mortgage repayments vs ETF, breakeven ETF rate, early-repayment penalty, MSCI World stats
- `buy_as_investment_vs_etf.ipynb` — buy-to-let vs ETF-only
- `etf_withdrawal.ipynb` — ETF accumulation with a yearly percentage withdrawal
- `take_home_share.ipynb` — net pay as a share of total employer cost, across the German salary range
- `ruerup_vs_etf.ipynb` — a real Basisrente contract: what it yields, the same money in an ETF through retirement to 100, the break-even age, how much to contribute
- `viernheim_flat_vs_etf_vs_ruerup.ipynb` — a real buy-to-let offer at 100% and 90% financing against an ETF and a Rürup top-up: the same household in four worlds to 100, each world's lead over the ETF, and what flips it
- `pension_per_euro.ipynb` — 1,000 € put in now, and what it buys as a monthly income for life from 67, after tax and in today's money: a world ETF, a one-off payment into the Basisrente, the Viernheim flat (three depreciation outcomes, with and without a second loan, sold or kept) and the Altersvorsorgedepot, for three careers, three market returns, three withdrawal rates and four tax rates in old age
- `ruerup_top_up_vs_etf.ipynb` — exactly 750 € a month and nothing else, into the ETF or into a Basisrente at the real contract's tariff (the refund spent, or invested), for a single earner at real market returns, in today's euros: what each world holds at 67, the first retired year's income side by side, how long the ETF lasts if it pays out the contract's pension, and a 150 € Altersvorsorgedepot (deducted like a Basisrente, no costs, paid out and taxed as income) against the ETF and the contract

## Pages

Self-contained HTML pages, built outside the repository and checked in as they were published:

- `pages/etf_vs_nuernberger.html` — for each year, a euro of regular contribution and a euro of one-off top-up into the Nürnberger Basisrente against the same euro in a world ETF, measured as income a month from 67 under a 3 / 3.5 / 4 % withdrawal rate; the year you can stop working, and the ETF's path to 100. The page carries its own JavaScript port of the model, checked bit for bit against the Python engine on 300 random plans.
- `pages/pension_compare.html` — the same own money a month in a world ETF and in the Nürnberger Basisrente (top-ups and regular contributions), as a monthly pension after tax in today's euros: the German tax scale, the state pension, the contract's costs, A+V dates and payout form. Its Python reference `pages/pension_compare_reference.py` and `tests/test_pension_compare_page.py` check the page's JavaScript bit for bit.
- `pages/pension_simple.html` — the same comparison kept simple, in English, Russian and German (a switch at the top; the page opens in English, and a language picked is remembered with the numbers): every number typed by hand in today's money (returns above inflation), any number of instruments. What all instruments share is typed once: the plan, the state pension (years × Entgeltpunkte × Rentenwert) and health insurance in retirement, statutory or private. Each instrument has its own contributions, tax refund, fees and withdrawal rate (the fee on contributions may be another one for the first years, as with the Nürnberger's acquisition costs: the page then writes the capital out as two sums and names the one fee that would give the same capital), and its own tax: as a pension by the tariff on top of the state pension (§32a 2026 and the Soli, health and care deducted), on the gain at the flat rate or by the tariff where that is lower (the gain share worked out from the plan: units sold first in, first out, averaged over 30 years of withdrawals), or a rate typed in. Each instrument's «How it's calculated» writes the arithmetic out, with the tax as the area under the rate on the next euro where the tariff applies. `tests/test_pension_simple_page.py` checks the page's JavaScript against a Python mirror and every text branch in all three languages.

## Tests

```bash
.venv/bin/python -m pytest tests/ -q
```

Three layers:

1. **Baseline equivalence** — `tests/golden/baseline_*.csv` pins the forecast of
   the pre-component model for every notebook configuration plus four edge
   cases. The component model must reproduce them **exactly**
   (`check_exact=True`), which is what keeps floating-point reassociation from
   silently moving the numbers. Two were re-pinned on purpose, in their
   portfolio columns only, when the sink began to tax its deficit sales; the
   deviation is documented in
   [tests/test_baseline_equivalence.py](tests/test_baseline_equivalence.py).
2. **Legacy equivalence** — before that, the repo held three separate models;
   their outputs are pinned in `tests/golden/legacy_*.csv` and still reproduced
   wherever the semantics intentionally coincide. The deliberate deviations,
   including two money-leak bugs that were fixed, are documented in
   [tests/test_legacy_equivalence.py](tests/test_legacy_equivalence.py).
3. **Invariants** — cash conservation, closed-form annuity amortization and
   portfolio compounding, tax-on-gains-only, Sondertilgung caps, refinancing,
   validation, and that every total really is the sum of its components.

## Checking a change against the notebooks

```bash
.venv/bin/python scripts/run_notebooks.py --out artifacts/after
```

```bash
.venv/bin/python scripts/diff_notebook_outputs.py artifacts/baseline artifacts/after
```

The diff covers every number the notebooks print or render as a table; images
are excluded because they are not stable at the byte level.
