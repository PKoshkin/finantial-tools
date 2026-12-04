"""A German household: gross salaries in, net cash and a July refund out.

Unlike `Salary`, which takes the net figure as given, `GermanHousehold`
starts from one or two gross salaries and runs the German payroll and
assessment rules of `german_tax`: social contributions, wage-tax withholding
under a Steuerklasse choice, private or statutory health insurance, and the
joint yearly assessment whose over-withholding comes back as a refund.

The settlement for a year — a refund, or a back-payment when negative — is
paid out on July 1 of the *following* year and simply joins that month's
income: the engine sweeps it into the sink like any other leftover cash, so
a refund starts compounding mid-year. Two consequences: the very first
simulated year contains no settlement (there is no prior year), and the
final year's settlement arrives beyond the horizon and is dropped. For wage
over-withholding that cut is conservative — money owed to the household
disappears. A dropped back-payment, from a rental profit or a pension,
overstates the final wealth instead, by what of the last year's tax the
Vorauszahlungen did not cover; keep that in mind when comparing short
horizons.

What an assessment leaves unpaid after the tax withheld at source, the
Finanzamt also asks for in advance from its Bescheid on: the
Vorauszahlungen of §37 EStG, a quarter of that shortfall on each of 10
March, June, September and December, within the statutory minimums of
`quarterly_prepayment`. The Bescheid comes with the July settlement, so 10
March and 10 June still pay the rate in force before it; the rest of the
year's new amount falls on 10 September and 10 December, and the years
after pay the new rate on all four dates. The next settlement credits what
was paid. So the Vorauszahlungen trail an income by a year: the year it
first appears its tax is next July's back-payment, and after that only its
growth is. They are reported as `yearly_prepaid_tax` and, like the
settlement, left out of `monthly_amount`. A Finanzamt may also set them
from an income it expects (§37 Abs. 3 S. 3); this one only reads the last
assessment.

The Steuerklasse combination never changes the assessed yearly tax, only how
much cash arrives monthly versus as the July refund. "III/V" gives the first
earner class III; "IV/IV" withholds as if both were single, which for a
single-earner couple front-loads the tax and produces a large refund.

Rental components with a `RentalTaxation` publish their yearly Einkünfte aus
Vermietung und Verpachtung, and this household picks them up in `year_assess`:
the year's assessed tax is recomputed with the rental result in the zvE, so
the effect — a refund for a rental loss, a back-payment for a profit — rides
the same July channel as the wage over-withholding, and a profit's tax is
then asked for in advance like any other. Losses only offset income within
their year; whatever pushes the zvE below zero is forfeited (no
Verlustvortrag).

A `RuerupPension` publishes two things the same way. Its contributions are
deducted within the §10 Abs. 3 cap — at assessment only, since a
Basisrente is not part of the payroll Vorsorgepauschale and cannot be put
on the ELStAM as a Freibetrag — so the tax they save arrives as next July's
refund, exactly as it does in real life. Its pension joins the zvE as
taxable Leibrente; nothing is withheld at source, so the tax on it is
settled through the same channel, a year late, and asked for in advance
from then on.

An `Earner` may retire, so that one run covers working life and old age:
after `Retirement.working_months` the salary stops and a Regelaltersrente
starts the next month. The pension is given as its figure in model year 1
(Entgeltpunkte at `model_rentenwert`) and follows the Rentenwert every
January from the model start, before Rentenbeginn as after it. It is taxed
in full, which is why the household only takes a
Rentenbeginn from 2058 on, when the Besteuerungsanteil reaches 100%: an
earlier cohort keeps a Rentenfreibetrag frozen in euros, which is not
modelled. Nothing is withheld from a pension: the first retired year's tax
is a back-payment with next July's settlement, and the years after pay
theirs in advance. A statutorily insured earner joins the
Krankenversicherung der Rentner: half the health contribution and the whole
care contribution come out of the pension and are deducted in full. A
privately insured one keeps the contract, and the pension fund pays half the
health premium, up to what it would carry in the KVdR (§106 SGB VI) — offset
against the deduction, as the employer's subsidy was. The year of retirement
holds both: its salary months are withheld and capped month by month, its
pension months follow, and one assessment covers the year. A Basisrente is
taxed as the first earner's: once that earner draws the statutory pension,
the two share one 102 EUR allowance, and neither the Basisrente nor any
other private pension owes KVdR contributions.

Deliberately out of scope in retirement: an early or deferred start (with
its Abschläge or Zuschläge), a pension that began before the model start,
Hinzuverdienst, survivors' pensions, a PKV premium falling when its
statutory surcharge stops at 65, and children growing up — `n_children`
keeps its Kindergeld and its care-rate effect for the whole horizon.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Sequence

from ..component import (
    Cardinality,
    CashFlow,
    CashPhase,
    FinancialComponent,
    MonthContext,
    SetupContext,
    YearContext,
    check_amount,
    check_growth_rate,
)
from ..german_tax import (
    BASE_YEAR,
    EarnerFigures,
    SocialContributions,
    TaxSystem,
    assessed_tax,
    basisrente_deduction,
    besteuerungsanteil,
    model_rentenwert,
    pension_subsidy,
    private_deductible,
    private_subsidy,
    quarterly_prepayment,
    retiree_contributions,
    social_contributions,
    taxable_income,
    withholding,
)


@dataclass(frozen=True)
class PrivateHealthInsurance:
    """A private health contract, as payroll and assessment see it.

    The health premium and the mandatory care premium are separate because
    their employer subsidies are capped separately. `deductible_share` is
    the insurer-certified Basisabsicherung part of the health premium;
    `yearly_increase_rate` is the contract's own premium drift, applied on
    top of nothing else — private premiums move with claims inflation, not
    with the salary.

    `monthly_rebate` is a Pauschalerstattung the insurer nets against the
    debit (a Beitragsstundung): it reduces only the monthly cash outflow.
    Payroll and assessment keep using the full contract figures, exactly as
    they do in reality — and the rebate is contingent, lost for any year in
    which claims are filed, so modelling it is an optimistic choice. It
    escalates with the premiums.
    """

    monthly_premium: float = 0.0
    monthly_care_premium: float = 60.0
    deductible_share: float = 0.9
    yearly_increase_rate: float = 0.035
    monthly_rebate: float = 0.0

    def __post_init__(self) -> None:
        check_amount(self.monthly_premium, "monthly_premium")
        check_amount(self.monthly_care_premium, "monthly_care_premium")
        if not 0.0 <= self.deductible_share <= 1.0:
            raise ValueError("deductible_share must be within [0, 1]")
        check_growth_rate(self.yearly_increase_rate, "yearly_increase_rate")
        check_amount(self.monthly_rebate, "monthly_rebate")
        if self.monthly_rebate > self.monthly_premium + self.monthly_care_premium:
            raise ValueError("monthly_rebate must not exceed the premiums it discounts")


@dataclass(frozen=True)
class Retirement:
    """When one earner's salary stops, and the Regelaltersrente that follows.

    The salary is paid for `working_months` months from the model start and
    the pension from the next month on — the way a Regelaltersrente begins:
    the last salary for the month of the 67th birthday, the first pension on
    the first of the month after.

    `monthly_pension` is the gross pension of model year 1, in its nominal
    euros, before any raise. It follows the Rentenwert every year from the
    model start, before Rentenbeginn as after it, at `yearly_increase_rate`:
    None means the tax system's `yearly_pension_growth`, the Rentenwert's own
    rate — the Rentenanpassung follows wages, damped after the Haltelinie of
    2031 by the Nachhaltigkeitsfaktor. The real adjustment comes each July;
    like every yearly escalation in this model it is applied at the year
    boundary instead. The figure a Renteninformation states (at 40.79 or
    42.52 EUR) therefore pays the wrong pension in the years that matter;
    Entgeltpunkte valued at `model_rentenwert` pay the right one in every
    year from 2027, and `from_entgeltpunkte` values them so by default.

    `gap_months` puts time between the last salary and the first pension:
    someone who stops working at 50 still draws the Regelaltersrente only
    from 67. Those months pay nothing and owe a private premium in full
    (see `Earner`); `monthly_pension` has to be the smaller pension such a
    career earns — the model does not shrink it.
    """

    working_months: int = 0
    monthly_pension: float = 0.0
    yearly_increase_rate: float | None = None
    gap_months: int = 0
    # Instead of `monthly_pension`: valued at `model_rentenwert` for the rate
    # the pension follows, once the household knows its tax system.
    entgeltpunkte: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.working_months, int) or isinstance(self.working_months, bool):
            raise TypeError("working_months must be an int")
        if self.working_months < 0:
            raise ValueError("working_months must be >= 0")
        if not isinstance(self.gap_months, int) or isinstance(self.gap_months, bool):
            raise TypeError("gap_months must be an int")
        if self.gap_months < 0:
            raise ValueError("gap_months must be >= 0")
        check_amount(self.monthly_pension, "monthly_pension")
        if self.yearly_increase_rate is not None:
            check_growth_rate(self.yearly_increase_rate, "yearly_increase_rate")
        if self.entgeltpunkte is not None:
            check_amount(self.entgeltpunkte, "entgeltpunkte")
            if self.monthly_pension != 0.0:
                raise ValueError("give monthly_pension or entgeltpunkte, not both")

    @classmethod
    def from_entgeltpunkte(
        cls,
        entgeltpunkte: float,
        *,
        working_months: int,
        rentenwert: float | None = None,
        yearly_increase_rate: float | None = None,
        gap_months: int = 0,
    ) -> "Retirement":
        """The pension as Entgeltpunkte times a Rentenwert.

        None values them at `model_rentenwert` for the rate the pension will
        follow — `yearly_increase_rate`, or the household's
        `yearly_pension_growth` — which pays what the July
        Rentenanpassungen pay on average in every year from 2027. A given
        `rentenwert` is taken as the figure for model year 1.
        """
        check_amount(entgeltpunkte, "entgeltpunkte")
        if rentenwert is None:
            return cls(
                working_months=working_months,
                yearly_increase_rate=yearly_increase_rate,
                gap_months=gap_months,
                entgeltpunkte=entgeltpunkte,
            )
        check_amount(rentenwert, "rentenwert")
        return cls(
            working_months=working_months,
            monthly_pension=entgeltpunkte * rentenwert,
            yearly_increase_rate=yearly_increase_rate,
            gap_months=gap_months,
        )

    def first_monthly_pension(self, default_growth: float) -> float:
        """The gross pension of model year 1; `default_growth` stands in for a rate of None."""
        if self.entgeltpunkte is None:
            return self.monthly_pension
        rate = default_growth if self.yearly_increase_rate is None else self.yearly_increase_rate
        return self.entgeltpunkte * model_rentenwert(rate)

    @property
    def start_year(self) -> int:
        """The calendar year of the first pension, model year 1 being `BASE_YEAR`."""
        return BASE_YEAR + (self.working_months + self.gap_months) // 12


@dataclass(frozen=True)
class Earner:
    """One person's employment: a gross salary, how they are insured, when it ends.

    `unpaid_leave` lists stretches without a salary inside the working
    life — parental leave, a sabbatical — as `(first_month, months)` pairs
    counted in model months, month 1 being January of year 1. Such a month
    pays no wage and owes no wage tax or social contribution; the salary
    keeps its yearly raises meanwhile and resumes at the raised figure. A
    privately insured earner pays the whole premium alone in it: there is
    no employer to subsidise it, so more of it is deductible, and a year
    spent entirely like that has the 2,800 EUR bucket of §10 Abs. 4. A
    statutorily insured one is taken to stay covered free of charge, as on
    parental leave or under a spouse's family insurance. Wage replacements
    — Elterngeld, Mutterschaftsgeld — and their Progressionsvorbehalt are
    not modelled. The months between a `Retirement`'s last salary and its
    first pension (`gap_months`) are treated the same way.
    """

    monthly_gross: float = 0.0
    yearly_increase_rate: float = 0.0
    private_health: PrivateHealthInsurance | None = None
    retirement: Retirement | None = None
    unpaid_leave: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        check_amount(self.monthly_gross, "monthly_gross")
        check_growth_rate(self.yearly_increase_rate, "yearly_increase_rate")
        object.__setattr__(self, "unpaid_leave", tuple(tuple(span) for span in self.unpaid_leave))
        for span in self.unpaid_leave:
            if len(span) != 2 or not all(
                isinstance(value, int) and not isinstance(value, bool) for value in span
            ):
                raise TypeError("unpaid_leave must hold (first_month, months) pairs of ints")
            if span[0] < 1 or span[1] < 1:
                raise ValueError("unpaid_leave needs first_month >= 1 and months >= 1")
        if self.private_health is not None and not isinstance(
            self.private_health, PrivateHealthInsurance
        ):
            raise TypeError("private_health must be a PrivateHealthInsurance or None")
        if self.retirement is not None and not isinstance(self.retirement, Retirement):
            raise TypeError("retirement must be a Retirement or None")


@dataclass(slots=True)
class HouseholdState:
    monthly_gross: list[float]
    monthly_premiums: list[float]
    monthly_care_premiums: list[float]
    monthly_rebates: list[float]
    monthly_pensions: list[float]  # each earner's, at this year's Rentenwert
    year_index: int = 0
    refund_due: float = 0.0  # last year's settlement, paid out in July; negative to pay
    prepayment: float = 0.0  # the Vorauszahlung per date the last Bescheid set
    monthly_prepayments: list[float] = field(default_factory=lambda: [0.0] * 12)
    yearly_prepaid: float = 0.0  # this year's Vorauszahlungen, which its settlement credits
    monthly_net: float = 0.0  # the year's average; equal to every month's until a retirement
    monthly_nets: list[float] = field(default_factory=list)
    monthly_gross_total: float = 0.0
    monthly_pension_total: float = 0.0
    yearly_withheld: float = 0.0
    yearly_assessed: float = 0.0
    yearly_social: float = 0.0
    yearly_rental_result: float = 0.0
    yearly_basisrente_deduction: float = 0.0
    yearly_pension_income: float = 0.0
    yearly_altersvorsorge_deduction: float = 0.0
    yearly_capital_tax_refund: float = 0.0
    figures: list[EarnerFigures] = field(default_factory=list)


@dataclass(frozen=True)
class GermanHousehold(FinancialComponent):
    """One or two gross salaries taxed together under German rules.

    A household is a single tax unit, which is why this is one SINGLETON
    component rather than two salary components: with the splitting tariff,
    the tax on two salaries is not the sum of two individually taxed ones.
    Reports the same `monthly_amount` key as `Salary`, so the flat
    `monthly_income` column keeps meaning "net cash per month" (the July
    settlement and the Vorauszahlungen are reported separately and excluded
    from it); in a year someone retires it is the average of the year's
    salary and pension months. `monthly_gross` and `monthly_pension` are the
    salaries and statutory pensions paid, averaged over the year the same
    way.

    `tax` holds the whole 2026 parameter set and its inertia; being a nested
    value object it is sweepable: `model.replaced("household.tax",
    kv_extra_rate=0.035)`.
    """

    default_name = "household"
    cardinality = Cardinality.SINGLETON
    report_kind = "salary"
    absorbs_taxable_income = True

    earners: tuple[Earner, ...] = ()
    joint: bool = True
    tax_classes: str = "III/V"
    n_children: int = 0
    tax: TaxSystem = TaxSystem()
    name: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "earners", tuple(self.earners))
        if not 1 <= len(self.earners) <= 2:
            raise ValueError("earners must hold one or two Earner objects")
        for earner in self.earners:
            if not isinstance(earner, Earner):
                raise TypeError("earners must contain Earner objects")
        if not isinstance(self.joint, bool):
            raise TypeError("joint must be a bool")
        if len(self.earners) == 2 and not self.joint:
            raise ValueError("two earners are assessed jointly; set joint=True")
        if self.tax_classes not in ("III/V", "IV/IV"):
            raise ValueError('tax_classes must be "III/V" or "IV/IV"')
        if not isinstance(self.n_children, int) or isinstance(self.n_children, bool):
            raise TypeError("n_children must be an int")
        if self.n_children < 0:
            raise ValueError("n_children must be >= 0")
        if not isinstance(self.tax, TaxSystem):
            raise TypeError("tax must be a TaxSystem")
        for number, earner in enumerate(self.earners, start=1):
            if earner.retirement is None:
                continue
            start = earner.retirement.start_year
            share = besteuerungsanteil(start)
            if share < 1.0:
                raise ValueError(
                    f"earner {number}'s pension would start in {start}, taxable at "
                    f"{share:.1%} with a Rentenfreibetrag frozen in euros, which is not "
                    "modelled; the Rentenbeginn must be in 2058 or later "
                    f"(working_months >= {12 * (2058 - BASE_YEAR)})"
                )

    def _classes(self) -> tuple[str, ...]:
        """The Steuerklasse of each earner, first earner first."""
        if not self.joint:
            return ("I",)
        first, second = self.tax_classes.split("/")
        return (first, second)[: len(self.earners)]

    def open(self, ctx: SetupContext) -> HouseholdState:
        state = HouseholdState(
            monthly_gross=[earner.monthly_gross for earner in self.earners],
            monthly_premiums=[
                0.0 if earner.private_health is None else earner.private_health.monthly_premium
                for earner in self.earners
            ],
            monthly_care_premiums=[
                0.0
                if earner.private_health is None
                else earner.private_health.monthly_care_premium
                for earner in self.earners
            ],
            monthly_rebates=[
                0.0 if earner.private_health is None else earner.private_health.monthly_rebate
                for earner in self.earners
            ],
            monthly_pensions=[
                0.0
                if earner.retirement is None
                else earner.retirement.first_monthly_pension(self.tax.yearly_pension_growth)
                for earner in self.earners
            ],
        )
        self._refresh(state)
        return state

    @staticmethod
    def _months_worked(earner: Earner, year_index: int) -> int:
        """How many months of the year `year_index` the earner draws a salary."""
        return GermanHousehold._month_kinds(earner, year_index).count("salary")

    @staticmethod
    def _month_kinds(earner: Earner, year_index: int) -> list[str]:
        """What each month of the year `year_index` is: "salary", "unpaid" or "pension"."""
        retirement = earner.retirement
        kinds = []
        for month in range(12 * year_index + 1, 12 * year_index + 13):
            if retirement is not None and month > retirement.working_months + retirement.gap_months:
                kinds.append("pension")
            elif retirement is not None and month > retirement.working_months:
                kinds.append("unpaid")
            elif any(first <= month < first + months for first, months in earner.unpaid_leave):
                kinds.append("unpaid")
            else:
                kinds.append("salary")
        return kinds

    def _refresh(self, state: HouseholdState) -> None:
        """Recompute the year's payroll, pensions and assessment.

        Everything a year pays is decided at its start — raises, premium and
        pension increases only happen at year boundaries, and a retirement
        falls on a month boundary known in advance — so one computation per
        year is exact. Each month's cash is summed earner by earner in one
        fixed order: a salary month as the payroll chain, a pension month as
        the pension less what is paid out of it. Until someone retires every
        month is the same chain, to the bit. Deliberately does not touch
        `refund_due`: that is last year's business.
        """
        system = self.tax.for_year(state.year_index)
        classes = self._classes()
        figures = []
        month_kinds = []
        salary_terms = []
        unpaid_terms = []
        pension_terms = []
        gross_total = 0.0
        pension_total = 0.0
        withheld = 0.0
        social_total = 0.0
        for index, earner in enumerate(self.earners):
            kinds = self._month_kinds(earner, state.year_index)
            months = kinds.count("salary")
            unpaid = kinds.count("unpaid")
            yearly_gross = state.monthly_gross[index] * 12.0
            private = earner.private_health is not None
            social = social_contributions(
                yearly_gross, system, n_children=self.n_children, private_health=private
            )
            if private:
                deductible = private_deductible(
                    state.monthly_premiums[index],
                    state.monthly_care_premiums[index],
                    earner.private_health.deductible_share,
                    system,
                    monthly_gross=state.monthly_gross[index],
                )
                subsidy = private_subsidy(
                    state.monthly_premiums[index],
                    state.monthly_care_premiums[index],
                    system,
                    monthly_gross=state.monthly_gross[index],
                )
            else:
                deductible = None
                subsidy = 0.0
            withheld_earner = withholding(
                yearly_gross,
                system,
                tax_class=classes[index],
                n_children=self.n_children,
                private_deductible=deductible,
            )
            # A salary month, as signed terms in the order they are summed.
            salary = [
                state.monthly_gross[index],
                -(social.pension / 12.0),
                -(social.unemployment / 12.0),
                -(social.health / 12.0),
                -(social.care / 12.0),
                -(withheld_earner.income_tax / 12.0),
                -(withheld_earner.solidarity / 12.0),
            ]
            if private:
                salary += [
                    -state.monthly_premiums[index],
                    -state.monthly_care_premiums[index],
                    subsidy,
                    state.monthly_rebates[index],
                ]
            month_kinds.append(kinds)
            salary_terms.append(salary)
            # A month without a salary or a pension: only the private premium.
            if private:
                unpaid_terms.append(
                    [
                        -state.monthly_premiums[index],
                        -state.monthly_care_premiums[index],
                        state.monthly_rebates[index],
                    ]
                )
            else:
                unpaid_terms.append([])
            if months == 12:
                pension_terms.append([])
                figures.append(
                    EarnerFigures(
                        yearly_gross=yearly_gross,
                        social=social,
                        private_deductible=0.0 if deductible is None else deductible,
                        vorsorge_cap=(
                            system.other_vorsorge_cap_unsubsidised
                            if private and subsidy == 0.0
                            else None
                        ),
                    )
                )
                gross_total += state.monthly_gross[index]
                withheld += withheld_earner.income_tax
                withheld += withheld_earner.solidarity
                social_total += social.total
                continue

            # The pension months, and what the year's salary months add up to.
            retired = kinds.count("pension")
            pension = state.monthly_pensions[index]
            if private:
                fund_subsidy = pension_subsidy(pension, state.monthly_premiums[index], system)
                retired_deductible = private_deductible(
                    state.monthly_premiums[index],
                    state.monthly_care_premiums[index],
                    earner.private_health.deductible_share,
                    system,
                    subsidy=fund_subsidy,
                )
                retiree = SocialContributions(0.0, 0.0, 0.0, 0.0)
                pension_terms.append(
                    [
                        pension,
                        -state.monthly_premiums[index],
                        -state.monthly_care_premiums[index],
                        fund_subsidy,
                        state.monthly_rebates[index],
                    ]
                )
            else:
                retired_deductible = 0.0
                retiree = retiree_contributions(pension, system, n_children=self.n_children)
                pension_terms.append([pension, -retiree.health, -retiree.care])
            working_deductible = 0.0 if deductible is None else deductible
            year_deductible = (
                working_deductible / 12.0 * months + retired_deductible / 12.0 * retired
            )
            vorsorge_cap = None
            if unpaid > 0 and private:
                # No one pays toward the premium in an unpaid month.
                year_deductible += (
                    private_deductible(
                        state.monthly_premiums[index],
                        state.monthly_care_premiums[index],
                        earner.private_health.deductible_share,
                        system,
                        subsidy=0.0,
                    )
                    / 12.0
                    * unpaid
                )
                if unpaid == 12:
                    vorsorge_cap = system.other_vorsorge_cap_unsubsidised
            figures.append(
                EarnerFigures(
                    yearly_gross=state.monthly_gross[index] * months,
                    social=SocialContributions(
                        pension=social.pension / 12.0 * months,
                        unemployment=social.unemployment / 12.0 * months,
                        health=social.health / 12.0 * months,
                        care=social.care / 12.0 * months,
                    ),
                    private_deductible=year_deductible,
                    pension=pension * retired,
                    retiree_health=retiree.health * retired,
                    retiree_care=retiree.care * retired,
                    vorsorge_cap=vorsorge_cap,
                )
            )
            gross_total += state.monthly_gross[index] / 12.0 * months
            pension_total += pension / 12.0 * retired
            withheld += withheld_earner.income_tax / 12.0 * months
            withheld += withheld_earner.solidarity / 12.0 * months
            social_total += social.total / 12.0 * months
            social_total += (retiree.health + retiree.care) * retired
        nets = []
        terms_of = {"salary": salary_terms, "unpaid": unpaid_terms, "pension": pension_terms}
        for month in range(12):
            net = 0.0
            for index, kinds in enumerate(month_kinds):
                for term in terms_of[kinds[month]][index]:
                    net += term
            net += self.n_children * system.child_benefit_monthly
            nets.append(net)
        if all(net == nets[0] for net in nets):
            average = nets[0]
        else:
            average = 0.0
            for net in nets:
                average += net
            average /= 12.0
        assessment = assessed_tax(
            taxable_income(figures, system, joint=self.joint),
            system,
            joint=self.joint,
            n_children=self.n_children,
        )
        state.monthly_gross_total = gross_total
        state.monthly_pension_total = pension_total
        state.monthly_nets = nets
        state.monthly_net = average
        state.yearly_withheld = withheld
        state.yearly_assessed = assessment.total
        state.yearly_social = social_total
        state.yearly_rental_result = 0.0
        state.yearly_basisrente_deduction = 0.0
        state.yearly_pension_income = 0.0
        state.yearly_altersvorsorge_deduction = 0.0
        state.yearly_capital_tax_refund = 0.0
        state.figures = figures

    def year_begin(self, state: HouseholdState, ctx: YearContext) -> None:
        self._refresh(state)

    def cash_flows(self, state: HouseholdState, ctx: MonthContext) -> Sequence[CashFlow]:
        net = state.monthly_nets[ctx.month - 1]
        if ctx.month == 7:
            return (
                CashFlow(CashPhase.INCOME, net),
                CashFlow(CashPhase.INCOME, state.refund_due),
            )
        prepaid = state.monthly_prepayments[ctx.month - 1]
        if prepaid != 0.0:
            return (CashFlow(CashPhase.INCOME, net), CashFlow(CashPhase.INCOME, -prepaid))
        return (CashFlow(CashPhase.INCOME, net),)

    def year_assess(self, state: HouseholdState, ctx: YearContext) -> None:
        """Fold the year's published results into the assessed tax.

        Runs at stage A2, after every component published in `year_settle`
        and before the row is reported — so the reported
        `yearly_assessed_tax` and the `refund_due` computed in `year_grow`
        both include the rental result, the Basisrente deduction and the
        pension income. `_refresh` next January resets the assessment to
        wages and statutory pensions only before the next round. When nothing
        was published that assessment stands untouched, bit for bit.

        A Basisrente is taxed as the first earner's pension: in a year that
        earner also draws the statutory one, the two are one person's
        pensions and share one 102 EUR allowance.
        """
        if not (
            ctx.taxable_incomes
            or ctx.basisrente_contributions
            or ctx.pension_incomes
            or ctx.altersvorsorge
            or ctx.capital_incomes
        ):
            return
        rental = 0.0
        for amount in ctx.taxable_incomes:
            rental += amount
        pension = 0.0
        for amount in ctx.pension_incomes:
            pension += amount
        contributions = 0.0
        for amount in ctx.basisrente_contributions:
            contributions += amount
        state.yearly_rental_result = rental
        state.yearly_pension_income = pension
        figures = state.figures
        leibrente = pension
        if pension > 0.0 and figures[0].pension > 0.0:
            figures = [replace(figures[0], pension=figures[0].pension + pension), *figures[1:]]
            leibrente = 0.0
        system = self.tax.for_year(state.year_index)
        if contributions > 0.0:
            state.yearly_basisrente_deduction = basisrente_deduction(
                figures, system, joint=self.joint, contributions=contributions
            )
        # Unclipped: deductions the income could not absorb still count
        # against whatever joins it below.
        raw = taxable_income(
            figures,
            system,
            joint=self.joint,
            other_income=rental,
            pension_income=leibrente,
            basisrente_contributions=contributions,
            clipped=False,
        )
        zve = max(raw, 0.0)
        assessment = assessed_tax(zve, system, joint=self.joint, n_children=self.n_children)
        addback = 0.0
        if ctx.altersvorsorge:
            # §10a: the deduction counts only where it beats the Zulage, and
            # then the Zulage — paid into the contract — is added to the tax.
            deduction = 0.0
            allowance = 0.0
            for deductible, zulage in ctx.altersvorsorge:
                deduction += deductible
                allowance += zulage
            favoured = assessed_tax(
                max(raw - deduction, 0.0),
                system,
                joint=self.joint,
                n_children=self.n_children,
                addback=allowance,
            )
            if favoured.income_tax < assessment.income_tax:
                assessment = favoured
                state.yearly_altersvorsorge_deduction = deduction
                raw -= deduction
                addback = allowance
        state.yearly_assessed = assessment.total
        if ctx.capital_incomes:
            # Capital income was taxed at source. The Sparer-Pauschbetrag
            # frees the first of it, and the rest is taxed with the other
            # income where that costs less than the flat rate (§32d Abs. 6);
            # the excess withholding lowers what the assessment asks for.
            taxable = 0.0
            withheld = 0.0
            for amount, tax in ctx.capital_incomes:
                taxable += amount
                withheld += tax
            charged = max(taxable - system.saver_allowance * (2.0 if self.joint else 1.0), 0.0)
            flat = withheld * charged / taxable if taxable > 0.0 else 0.0
            with_capital = assessed_tax(
                max(raw + charged, 0.0),
                system,
                joint=self.joint,
                n_children=self.n_children,
                addback=addback,
            )
            owed = min(flat, with_capital.total - assessment.total)
            state.yearly_capital_tax_refund = withheld - owed
            state.yearly_assessed = assessment.total - state.yearly_capital_tax_refund

    def _schedule_prepayments(self, state: HouseholdState) -> None:
        """Next year's Vorauszahlungen, as the Bescheid on this year sets them.

        The Bescheid comes with next July's settlement. On 10 March and 10
        June before it the rate in force is paid; after it the year's new
        amount less those two is spread over 10 September and 10 December —
        how the Finanzverwaltung NRW describes a change before the last date,
        so a cut below what was paid comes back on them — and the years after
        pay the new rate on all four dates. Runs after the row, so it
        replaces this year's schedule only once that has been reported.
        """
        rate = quarterly_prepayment(
            state.yearly_assessed - state.yearly_withheld, self.tax, in_force=state.prepayment
        )
        early = state.prepayment
        late = 2.0 * rate - early
        schedule = [0.0, 0.0, early, 0.0, 0.0, early, 0.0, 0.0, late, 0.0, 0.0, late]
        prepaid = 0.0
        for amount in schedule:
            prepaid += amount
        state.monthly_prepayments = schedule
        state.yearly_prepaid = prepaid
        state.prepayment = rate

    def year_grow(self, state: HouseholdState, ctx: YearContext) -> None:
        state.refund_due = state.yearly_withheld + state.yearly_prepaid - state.yearly_assessed
        self._schedule_prepayments(state)
        for index, earner in enumerate(self.earners):
            state.monthly_gross[index] *= 1.0 + earner.yearly_increase_rate
            if earner.private_health is not None:
                rate = earner.private_health.yearly_increase_rate
                state.monthly_premiums[index] *= 1.0 + rate
                state.monthly_care_premiums[index] *= 1.0 + rate
                state.monthly_rebates[index] *= 1.0 + rate
            if earner.retirement is not None:
                rate = earner.retirement.yearly_increase_rate
                if rate is None:
                    rate = self.tax.yearly_pension_growth
                state.monthly_pensions[index] *= 1.0 + rate
        state.year_index += 1

    def report(self, state: HouseholdState, ctx: YearContext) -> dict[str, float]:
        return self._report(state)

    def report_initial(self, state: HouseholdState) -> dict[str, float]:
        return self._report(state)

    def _report(self, state: HouseholdState) -> dict[str, float]:
        return {
            "monthly_amount": state.monthly_net,
            "monthly_gross": state.monthly_gross_total,
            "monthly_pension": state.monthly_pension_total,
            "yearly_assessed_tax": state.yearly_assessed,
            "yearly_withheld_tax": state.yearly_withheld,
            "yearly_prepaid_tax": state.yearly_prepaid,
            "yearly_refund_received": state.refund_due,
            "yearly_social_contributions": state.yearly_social,
            "yearly_rental_result": state.yearly_rental_result,
            "yearly_basisrente_deduction": state.yearly_basisrente_deduction,
            "yearly_pension_income": state.yearly_pension_income,
            "yearly_altersvorsorge_deduction": state.yearly_altersvorsorge_deduction,
            "yearly_capital_tax_refund": state.yearly_capital_tax_refund,
        }
