# dtda_ml, house rules

## Proportions

Three ceilings, measured, not felt:

- **Lines: at most 100 characters**, in every `.gd` file, a tab counting for one.
- **Comments: at most 25%** of the non-empty lines of every `.gd` file.
- **Tests: at most 75%** of the non-empty lines of the modules a suite covers.
  The ceiling is per test file, computed on the modules that file exercises.

Measure with:

```
godot --headless --path . --script res://tools/check_proportions.gd
```

It prints a line per file and exits 1 as soon as a ceiling is crossed.
It is not part of the test suite and declares no `PLAN`.

Read the budget before the first assertion, not after. Measuring last means
rewriting, and picking under pressure what gets deleted, which is the decision
that deserves the most care. On a module that does not exist yet the ruler has
nothing to measure, so the order is: write the module, list it under its suite
in `COVERAGE`, read the budget, then write the first assertion. What the tests
see does not change, the budget still comes first.

The line limit is what gives the other two a meaning, since both count lines.
They once stood at 10% and 25% without it, and were met in part by joining
lines: at `f0fcac1`, 352 ran past 100 characters, one of them 1042 long. Since
`d87586f`, before the rule, the commented lines of `addons/` had dropped by 63%
and the characters in those comments by only 38%. Wrapped again, the same files
set the ceilings above. When a ceiling bites, write less; do not
write wider.

How the figures are built, so nobody argues with them:

- "lines" means non-empty lines, on both sides of both ratios. Blank lines can
  neither inflate a budget nor dilute a percentage.
- a line counts as commented when it carries a `#` **outside a string**. A full
  line comment and a comment trailing code both count as one. `Color("#14161c")`
  and a maze row made of `#` are code; a counter blind to that credits the demos
  with comments they never had, and a repository that looks clean because the
  counter answers zero everywhere is the failure mode to fear.
- which modules each suite pays for is declared in the script, in `COVERAGE`.
  `tests/run_tests.gd` is the runner, not a test file: the comment ceiling
  applies to it, the test ceiling does not. The same holds for
  `tools/check_proportions.gd`: it is a ruler, not a suite, so the test ceiling
  passes it by, but it is listed and measured like every other file under the
  comment ceiling. A ruler that exempts itself from what it measures weakens the
  rule it carries.
- `COVERAGE` is self-declared, which makes it a lever: adding a module to a
  suite's list widens that suite's budget without proving a thing. So a suite
  lists the modules it **actually exercises**, and "exercises" is shown the way
  everything else here is shown, by mutation: a mutation in that module must
  bring down at least one assertion of that suite. A listed module no mutation
  ties to the suite has no business in its list.

### One named exception

`tests/test_forest.gd` stands at 221 non-empty lines against a budget of 181,
and stays there. The ruler grants it by name, in the `EXCEPTIONS` table.

The measure behind it: 40 mutations of `dtda_ml_forest.gd`, each applied alone
against the whole suite. 26 of them are seen by one assertion and no other, and
the 13 assertions that see them take 130 lines. The setup and comments of the
file take 63 more, and 193 is already over the budget. Each of the 13 is the
only witness of something: the feature count a split may look at and its floor
of one, the vote and its ties, the mean of a regressor, bagging, what a tree is
handed by its forest, a fit refused for no tree or for labels that are not
numbers, and on loading the name, the version, the mode, the growth limits and
the trees.

5 of the 40 are seen by nothing. Without its guard each of the five crashes, and
a crash in a function typed `-> bool`, `-> Array` or `-> Dictionary` answers
`false`, `[]` or `{}`, the very values of a refusal. The suite makes three of
these calls and reads the same value either way: predicting before any fit, and
loading a mode that is not a number or a tree that is not a dictionary. It never
makes the other two, saving before any fit and loading a list of trees that is
not a list; asserting their value would prove no more.

The doctrine, because it is what serves next time:

- an exception is **asked for when the unique witnesses exceed the budget**, not
  when the file is merely awkward to shrink. Which witnesses are unique is
  settled by mutation, one guard at a time, never by reading.
- it is **justified by the measure**: the figures go in the request, and the
  number granted is the file's count as measured, not a round number above it.
- it is **not granted by the hand it would serve**. Whoever is hitting the
  ceiling writes the request and does not touch `EXCEPTIONS`, or the ruler moves
  instead of the wall. The request carries that measured count and what each
  block over budget is the only witness of. The human who decides writes the
  entry, in a lot of its own: neither the implementer nor an agent adds a line
  to that table.
- it **caps**. 221 means 221: at 222 lines the suite is over again and the script
  exits 1. Every other suite over its budget still exits 1 too. The ceiling is
  not negotiable against comfort; it is negotiable against a guard that would
  otherwise lose its only witness.

## What the rule costs

It is a **volume ceiling, not a quality target**. Nothing gets better by
deleting lines. A test removed is a guarantee removed, and the percentage will
drop just the same whether what left was dead weight or the only thing holding a
regression out.

So the choice of what goes is made **by mutation, not by reading**: break the
code the test claims to protect, one guard at a time, and keep what fails. What
nothing notices when you delete it is what leaves first. Comments follow the
same test: a comment that repeats the line below it goes, a comment that records
why a guard exists stays, because that one is the only copy of a reason.

One hole stays open, and naming it beats a formula that would pretend to close
it: a new suite's budget is a share of a module the same hand just wrote, so
padding the module widens the budget. Two things make that bearable, neither of
them a fix. The comment ceiling applies to that module too, so the padding
cannot be prose. And lines that earn nothing are what review is for.

## Two writing rules already in force

- Every suite declares `const PLAN = N`, the number of assertions it runs, and
  the runner fails on any gap. Add a test, move the number.
- Write `check_equal("...", call(), false)`, never `check("...", not call())`.
  A GDScript runtime error answers `null`, so `not` turns a crash into a pass.
  That holds for an untyped function only: one typed `-> bool` answers `false`
  when it crashes, and an assertion expecting `false` cannot tell.

Also: `int / int` is an integer division in GDScript. A test written with float
literals proves nothing about that, so assert it with integer arguments.

## The suite

```
godot --headless --path . --script res://tests/run_tests.gd
```
