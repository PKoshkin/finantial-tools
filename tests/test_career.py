"""A working life with holes in it: unpaid leave, and stopping long before the pension.

Also here, because parental leave is where it starts to matter: the §10
Abs. 4 bucket jointly assessed spouses share, and the employer's subsidy to
a private premium on a wage below the health ceiling.
"""

import pytest

from src.model import (
    Earner,
    Etf,
    FinancialModel,
    GermanHousehold,
    PrivateHealthInsurance,
    Retirement,
    TaxSystem,
)
from src.model.german_tax import (
    EarnerFigures,
    SocialContributions,
    assessed_tax,
    private_deductible,
    private_subsidy,
    social_contributions,
    taxable_income,
    withholding,
)

SYSTEM = TaxSystem()
STILL = TaxSystem(yearly_threshold_growth=0.0, yearly_wage_growth=0.0, yearly_pension_growth=0.0)
CONTRACT = PrivateHealthInsurance(
    monthly_premium=600.0, monthly_care_premium=50.0, deductible_share=0.5, yearly_increase_rate=0.0
)


def run(household, years):
    return FinancialModel([household, Etf()], years=years).run().set_index("year")


class TestUnpaidLeave:
    def test_the_months_of_a_leave(self):
        earner = Earner(monthly_gross=5_000.0, unpaid_leave=((5, 20),))
        kinds = [GermanHousehold._month_kinds(earner, year) for year in range(3)]
        assert kinds[0] == ["salary"] * 4 + ["unpaid"] * 8
        assert kinds[1] == ["unpaid"] * 12
        assert kinds[2] == ["salary"] * 12

    def test_a_leave_in_the_middle_of_a_year(self):
        earner = Earner(monthly_gross=5_000.0, unpaid_leave=((3, 2), (9, 1)))
        kinds = GermanHousehold._month_kinds(earner, 0)
        assert [index + 1 for index, kind in enumerate(kinds) if kind == "unpaid"] == [3, 4, 9]

    def test_the_year_is_assessed_on_what_was_paid(self):
        household = GermanHousehold(
            earners=(Earner(monthly_gross=5_000.0, unpaid_leave=((5, 8),)),), joint=False, tax=STILL
        )
        frame = run(household, 2)
        assert frame.loc[1, "household.monthly_gross"] == pytest.approx(5_000.0 * 4 / 12)
        # Withheld month by month as if the wage ran all year; assessed on four months.
        full = withholding(60_000.0, STILL, tax_class="I", n_children=0)
        assert frame.loc[1, "household.yearly_withheld_tax"] == pytest.approx(full.total * 4 / 12)
        social = social_contributions(60_000.0, STILL, n_children=0, private_health=False)
        part = SocialContributions(
            pension=social.pension / 3, unemployment=social.unemployment / 3,
            health=social.health / 3, care=social.care / 3,
        )
        zve = taxable_income([EarnerFigures(yearly_gross=20_000.0, social=part)], STILL, joint=False)
        expected = assessed_tax(zve, STILL, joint=False, n_children=0).total
        assert frame.loc[1, "household.yearly_assessed_tax"] == pytest.approx(expected)
        # The over-withholding comes back next July; the next year is whole again.
        assert frame.loc[2, "household.yearly_refund_received"] == pytest.approx(
            full.total * 4 / 12 - expected
        )
        assert frame.loc[2, "household.monthly_gross"] == pytest.approx(5_000.0)

    def test_an_unpaid_month_pays_nothing_to_a_statutory_earner(self):
        household = GermanHousehold(
            earners=(Earner(monthly_gross=5_000.0, unpaid_leave=((1, 12),)),), joint=False, tax=STILL
        )
        frame = run(household, 1)
        assert frame.loc[1, "household.monthly_amount"] == 0.0
        assert frame.loc[1, "household.yearly_social_contributions"] == 0.0
        assert frame.loc[1, "household.yearly_assessed_tax"] == 0.0

    def test_a_private_premium_is_owed_in_full(self):
        household = GermanHousehold(
            earners=(Earner(monthly_gross=8_000.0, private_health=CONTRACT, unpaid_leave=((1, 12),)),),
            joint=False,
            tax=STILL,
        )
        frame = run(household, 1)
        assert frame.loc[1, "household.monthly_amount"] == pytest.approx(-650.0)

    def test_the_whole_basisabsicherung_is_deductible_without_a_subsidy(self):
        # Six months on the wage, six on leave: the deductible premium is the
        # subsidised half-year plus the unsubsidised one.
        earner = Earner(monthly_gross=8_000.0, private_health=CONTRACT, unpaid_leave=((7, 6),))
        household = GermanHousehold(earners=(earner,), joint=False, tax=STILL)
        frame = run(household, 1)
        subsidised = private_deductible(600.0, 50.0, 0.5, STILL, monthly_gross=8_000.0)
        alone = private_deductible(600.0, 50.0, 0.5, STILL, subsidy=0.0)
        assert alone == pytest.approx((300.0 + 50.0) * 12)
        social = social_contributions(96_000.0, STILL, n_children=0, private_health=True)
        figures = EarnerFigures(
            yearly_gross=48_000.0,
            social=SocialContributions(social.pension / 2, social.unemployment / 2, 0.0, 0.0),
            private_deductible=subsidised / 2 + alone / 2,
        )
        zve = taxable_income([figures], STILL, joint=False)
        expected = assessed_tax(zve, STILL, joint=False, n_children=0).total
        assert frame.loc[1, "household.yearly_assessed_tax"] == pytest.approx(expected)

    def test_an_earner_without_a_wage_is_an_unsubsidised_one(self):
        # Zero gross and a private contract, all year: nobody pays toward it,
        # which is the 2,800 EUR bucket — the same as a year of unpaid leave.
        idle = Earner(monthly_gross=0.0, private_health=CONTRACT)
        on_leave = Earner(monthly_gross=6_000.0, private_health=CONTRACT, unpaid_leave=((1, 12),))
        working = Earner(monthly_gross=9_000.0, private_health=CONTRACT)
        left = run(GermanHousehold(earners=(working, idle), tax_classes="IV/IV", tax=STILL), 1)
        right = run(GermanHousehold(earners=(working, on_leave), tax_classes="IV/IV", tax=STILL), 1)
        assert left.loc[1, "household.yearly_assessed_tax"] == right.loc[1, "household.yearly_assessed_tax"]

    def test_a_plain_career_is_untouched(self):
        plain = GermanHousehold(earners=(Earner(monthly_gross=5_000.0),), joint=False)
        with_empty = GermanHousehold(earners=(Earner(monthly_gross=5_000.0, unpaid_leave=()),), joint=False)
        left, right = run(plain, 3), run(with_empty, 3)
        assert (left == right).all().all()

    @pytest.mark.parametrize("leave", [((0, 3),), ((1, 0),), ((1,),), ((1.0, 2),)])
    def test_a_malformed_leave_is_refused(self, leave):
        with pytest.raises((TypeError, ValueError)):
            Earner(monthly_gross=5_000.0, unpaid_leave=leave)


class TestStoppingBeforeThePension:
    def retirement(self):
        # One year of salary, then nothing until the pension in 2058.
        return Retirement(working_months=12, gap_months=372, monthly_pension=1_000.0,
                          yearly_increase_rate=0.0)

    def test_the_pension_starts_after_the_gap(self):
        assert self.retirement().start_year == 2058
        earner = Earner(monthly_gross=5_000.0, retirement=self.retirement())
        assert GermanHousehold._month_kinds(earner, 0) == ["salary"] * 12
        assert GermanHousehold._month_kinds(earner, 1) == ["unpaid"] * 12
        assert GermanHousehold._month_kinds(earner, 31) == ["unpaid"] * 12
        assert GermanHousehold._month_kinds(earner, 32) == ["pension"] * 12

    def test_a_gap_that_ends_too_early_is_refused(self):
        early = Retirement(working_months=12, gap_months=120, monthly_pension=1_000.0)
        with pytest.raises(ValueError, match="2058"):
            GermanHousehold(earners=(Earner(monthly_gross=5_000.0, retirement=early),), joint=False)

    def test_the_years_in_between_pay_nothing(self):
        household = GermanHousehold(
            earners=(Earner(monthly_gross=5_000.0, retirement=self.retirement()),),
            joint=False,
            tax=TaxSystem(rich_threshold_frozen=False),
        )
        frame = run(household, 34)
        assert frame.loc[1, "household.monthly_gross"] == pytest.approx(5_000.0)
        for year in (2, 20, 32):
            assert frame.loc[year, "household.monthly_gross"] == 0.0
            assert frame.loc[year, "household.monthly_pension"] == 0.0
            assert frame.loc[year, "household.monthly_amount"] == 0.0
        assert frame.loc[33, "household.monthly_pension"] == pytest.approx(1_000.0)
        assert frame.loc[33, "household.monthly_gross"] == 0.0

    def test_a_negative_gap_is_refused(self):
        with pytest.raises(ValueError):
            Retirement(working_months=12, gap_months=-1)


class TestTheSharedBucket:
    def figures(self, *, basis, unemployment, cap=None):
        return EarnerFigures(
            yearly_gross=80_000.0,
            social=SocialContributions(pension=0.0, unemployment=unemployment, health=0.0, care=0.0),
            private_deductible=basis,
            vorsorge_cap=cap,
        )

    def zve(self, *earners):
        return taxable_income(list(earners), SYSTEM, joint=True)

    def test_two_alike_earners_keep_their_two_buckets(self):
        one = self.figures(basis=702.0, unemployment=1_318.2)
        without_other = self.zve(self.figures(basis=702.0, unemployment=0.0),
                                 self.figures(basis=702.0, unemployment=0.0))
        # 1,198 EUR of room each.
        assert without_other - self.zve(one, one) == pytest.approx(2 * 1_198.0)

    def test_a_premium_above_one_bucket_uses_up_the_others_room(self):
        # 702 + 6,000 of health cover against 3,800: nothing else fits,
        # although the first spouse alone would have 1,198 EUR of room.
        small = self.figures(basis=702.0, unemployment=1_318.2)
        large = self.figures(basis=6_000.0, unemployment=780.0)
        bare = self.zve(self.figures(basis=702.0, unemployment=0.0),
                        self.figures(basis=6_000.0, unemployment=0.0))
        assert self.zve(small, large) == bare

    def test_unused_room_passes_to_the_spouse(self):
        # One has no contribution of their own and 1,700 of room; the other
        # needs more than their own 400.
        idle = self.figures(basis=200.0, unemployment=0.0)
        busy = self.figures(basis=1_500.0, unemployment=1_318.2)
        bare = self.zve(idle, self.figures(basis=1_500.0, unemployment=0.0))
        assert bare - self.zve(idle, busy) == pytest.approx(1_318.2)

    def test_a_year_without_any_subsidy_has_the_larger_bucket(self):
        idle = self.figures(basis=200.0, unemployment=0.0, cap=SYSTEM.other_vorsorge_cap_unsubsidised)
        busy = self.figures(basis=3_000.0, unemployment=1_318.2)
        bare = self.zve(idle, self.figures(basis=3_000.0, unemployment=0.0))
        # 1,900 + 2,800 less 3,200 of health cover leaves 1,500 EUR.
        assert bare - self.zve(idle, busy) == pytest.approx(1_318.2)
        tight = self.figures(basis=3_600.0, unemployment=1_318.2)
        bare = self.zve(idle, self.figures(basis=3_600.0, unemployment=0.0))
        assert bare - self.zve(idle, tight) == pytest.approx(900.0)

    def test_a_spouse_who_is_not_listed_still_brings_a_bucket(self):
        # Married, one earner: the same figure whether the spouse is left
        # out or listed without a wage.
        alone = self.figures(basis=702.0, unemployment=1_318.2)
        idle = EarnerFigures(yearly_gross=0.0, social=SocialContributions(0.0, 0.0, 0.0, 0.0))
        assert taxable_income([alone], SYSTEM, joint=True) == pytest.approx(
            taxable_income([alone, idle], SYSTEM, joint=True)
        )
        bare = self.figures(basis=702.0, unemployment=0.0)
        assert taxable_income([bare], SYSTEM, joint=True) - taxable_income(
            [alone], SYSTEM, joint=True
        ) == pytest.approx(1_318.2)

    def test_a_single_earner_is_untouched(self):
        alone = self.figures(basis=702.0, unemployment=1_318.2)
        bare = self.figures(basis=702.0, unemployment=0.0)
        assert taxable_income([bare], SYSTEM, joint=False) - taxable_income(
            [alone], SYSTEM, joint=False
        ) == pytest.approx(1_198.0)


class TestTheSubsidyOnASmallWage:
    def test_at_the_ceiling_nothing_changes(self):
        assert private_subsidy(840, 60, SYSTEM, monthly_gross=10_000.0) == private_subsidy(840, 60, SYSTEM)

    def test_below_it_the_wage_caps_the_subsidy(self):
        # 48,000 EUR a year: the employer would pay 8.75% of 4,000 EUR for a
        # statutory employee, 350 EUR, and that caps half of the 840 EUR
        # premium; half the care premium is under its cap of 72 EUR.
        assert private_subsidy(840, 60, SYSTEM, monthly_gross=4_000.0) == pytest.approx(350.0 + 30.0)
