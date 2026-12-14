<!--
SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: CC-BY-4.0
-->

# Data sources

The sub-package `energy_technology_catalogs.sources` loads cost functions
from energy technology catalogs. The available catalog is the
**KWW-Technikkatalog Wärmeplanung, version 1.1**, published on the Open Energy
Platform (OEP) as the table `kww_technikkatalog_waermeplanung`.
`load_cost_functions()` reads the table, converts its rows into
`CostFunction` objects and returns them in a `CostFunctionRegistry`.

## Loading the cost functions

```python
from energy_technology_catalogs.costs import CostFunctionRegistry
from energy_technology_catalogs.sources import load_cost_functions

# OEP first; the snapshot in the package if the OEP is unavailable
registry = load_cost_functions()

# only the OEP (raises OEPUnavailable if it cannot be reached)
registry = load_cost_functions(source="oep")

# only the snapshot in the package, no network access
registry = load_cost_functions(source="snapshot")

# raise ConversionError instead of skipping technologies with errors
registry = load_cost_functions(source="snapshot", strict=True)

# add the functions to an existing registry (the same object is returned)
own = CostFunctionRegistry()
load_cost_functions(registry=own)
```

| Argument | Meaning |
|---|---|
| `catalog` | Catalog name; `"kww_technikkatalog"` (default) is the only one so far. |
| `source` | `"auto"` (default): the OEP, the snapshot with one logged warning if the OEP cannot be read; `"oep"`: the OEP only; `"snapshot"`: the snapshot only. |
| `registry` | Registry the functions are added to; a new one if omitted. A key that is already registered raises `ValueError`. |
| `strict` | If `True`, any error issue raises `ConversionError` and nothing is added. |

A loaded function is used like any other cost function:

```python
functions = registry.filter(
    technology="Pelletkessel (dezentral)", investment_year=2030
)
boiler = functions[0]

boiler.size_unit                                  # "kW"
boiler.calculate_cost(50.0)                       # EUR/kW, net
boiler.calculate_cost(50.0, specific=False)       # EUR for a 50 kW unit
boiler.calculate_cost(50.0, include_installation=False)
if boiler.fixed_om is not None:
    boiler.calculate_fixed_om(50.0, specific=False)   # EUR/a
```

Every function has the source

> Deutsche Energie-Agentur (dena, 2026): KWW-Technikkatalog Wärmeplanung.
> Version 1.1. Berlin.

so its key is `(technology, source, investment_year)` with this text as
`source`.

## From catalog rows to cost functions

The OEP table is in long format: one row per value, all values as German text
(decimal comma). The catalog lists, per technology, the cost curve parameters
`a` and `b` for each investment year and, for 2026 only, a set of support
points. A support point is a group of rows that share the same text in the
column `dimensionierung`; that text is only the label of the group and not
necessarily its size. The rows of a support point are its size, the total
investment (`Investitionskosten gesamt`), the share of installation
(`davon Installationskosten`), the annual fixed operation and maintenance cost
(`Jährliche Fixkosten O&M`) and the lifetime (`Lebensdauer`).

| Field of the cost function | Rule |
|---|---|
| `technology`, `technology_type` | From the mapping file `data/kww_technikkatalog_mapping.csv` of the package, e.g. `Pelletkessel_dezentral` → `Pelletkessel (dezentral)`. Catalog names that are not in the mapping file are skipped with a warning issue; names marked as not included are skipped silently. |
| Size of a support point | The value of the support point's size row (thermal power, rated power, flow rate, storage volume or collector aperture area) whose unit equals the unit in `dimensionierungseinheit`, converted to the normalised unit. Without such a row the label `dimensionierung` is read as the size (info issue). |
| `size_unit` | Normalised unit of the support points: `kWth`, `kWel` → `kW` (factor 1); `MWth`, `MWel` → `kW` (factor 1000); `m³` → `m3`; `m²` → `m2`; `l` and `l/min` unchanged. Any other unit is an error. |
| `form`, `cost_basis` | Absolute power law `C(P) = a · P^b` in EUR with the size `P` in the normalised unit (`PowerLaw(offset=0, coefficient=a, exponent=b)`, `CostBasis.ABSOLUTE`). The catalog's `a` and `b` refer to the size in kW also where the catalog lists the sizes of the support points in MWth, so they are used unchanged; only sizes are converted. |
| `investment_year` | One function per year with both `a` and `b`: 2026, 2030, 2035, 2040 and 2045. |
| `size_min`, `size_max` | Smallest and largest size of the support points. |
| `uncertainty_lower`, `uncertainty_upper` | `−u` and `+u`, where `u` is the relative uncertainty (column `unsicherheit`) of the first support point's total investment; 0 if none is given. |
| `installation_included`, `installation_share` | The totals include installation (`True`). The share is given in % of the total and divided by 100. Where the catalog gives one share for all support points, the share is a constant; otherwise it is piecewise linear (`PiecewiseLinear`) through the catalog's support points. A share outside the interval [0, 1) at a support point or at a limit of the size range is not used (warning issue). |
| `fixed_om` | Piecewise linear (`PiecewiseLinear`) through the catalog's annual O&M cost (EUR/a) at the support points, on the absolute basis like the investment cost. Fewer than two support points with distinct sizes, or a unit other than `€/a` or `€`, give no O&M form (info issue). |
| `lifetime_a` | Lifetime of the first support point, in years. |
| `price_year`, `tax_rate`, `currency` | 2026, 0 (net costs), `"EUR"`. |

The installation share and the fixed O&M cost reproduce the catalog's values
at the support points and interpolate linearly between them. Outside the size
range they behave like the investment cost: by default the size is clamped
to the range and the value at the range limit is used (the specific O&M cost
of the limit applies to the requested size), with a `UserWarning`;
`extrapolate=True` extends the end segments linearly instead.

The catalog gives support points for 2026 only. The installation share, the
fixed O&M cost, the lifetime, the size range and the uncertainty therefore are
the same for all investment years of a technology; only the investment cost
form changes from year to year.

## Special cases

- **Parabolic trough** (`Solarthermie_CST_zentral`, technology
  `Solarthermie_Parabolrinne (zentral)`): the catalog gives support points but
  no cost curve parameters and no change over the years. A power law through
  the origin is fitted to the 2026 support points (info issue), so this
  technology has a function for 2026 only.
- **Electrode and resistance boilers**: their cost curve parameters are listed
  under `tbl_PTH_Elektrode_zentral` and `tbl_PTH_Widerst_zentral`, their
  support points under `PTH_Elektrode_zentral` and `PTH_Widerst_zentral`. The
  mapping file assigns both names to one technology, `PTH_Elektrode (zentral)`
  and `PTH_Widerst (zentral)`, so the rows are merged.
- **Waste boiler** (`Abfallkessel_zentral`): not included, because the catalog
  gives a single support point and thus no size range.

## Issues

Problems in the data do not stop the loading. The conversion collects them as
issues with a technology, a parameter, the `uid` of the catalog row concerned
and a message.

| Severity | Meaning | Logged as |
|---|---|---|
| `info` | A documented fallback was used, e.g. a size read from the label, a fitted investment cost form, or no O&M form. | `DEBUG` |
| `warning` | The function is built but deserves a look, e.g. a support point that deviates from it, values that differ between support points, two support points of equal size with different share or O&M values (that form is not used), a year without parameters, or a catalog name missing from the mapping file. | `WARNING` |
| `error` | No function is built for that technology; the other technologies are loaded. | `ERROR` |

The function of 2026 is compared with the total investment of every support
point; a relative deviation above 10 % gives a warning issue naming the row.
Error issues arise from values that are not numbers, from an unknown size
unit, from fewer than two support points, and from numbers that lost their
decimal point in the table (digits in groups of three without a decimal
comma). Such a number cannot be told apart from a very large value, so it is
reported, not guessed.

The issues are logged by the logger `energy_technology_catalogs.sources`; the
fallback from the OEP to the snapshot is logged as one warning. With
`strict=True` any error issue raises `ConversionError`, whose message names
the technologies concerned.

## Snapshot

The package contains a snapshot of the table: a copy of the rows the
conversion reads (mapped technologies, the parameters listed above), with the
values unchanged. It is used with `source="snapshot"` and, with
`source="auto"`, when the OEP cannot be reached or does not answer as
expected. Maintainers refresh it with

```bash
python tools/update_kww_snapshot.py
```

which downloads the table, prints the rows added, removed and changed since
the last snapshot, writes the file and summarises the conversion.

## Corrections of the OEP table

The first upload of the catalog to the Open Energy Platform had damaged
some values: numbers had lost their decimal separator (the digits were kept
but grouped in threes) and the characters `€`, `²`, `³` and `°` in unit
columns had been replaced. In December 2026 the following values of the
table were corrected with `tools/correct_oep_values.py`:

- the cost curve parameters `a` and `b`, the specific investment cost and
  two fixed O&M values: the decimal separator was put back, the digits are
  those of the table. The position of the separator was checked against the
  support points of the same technology (`a · P^b` against the total
  investment cost);
- the columns `einheit` and `dimensionierungseinheit`: the lost characters
  were restored (`m²` for the solar thermal collectors, `m³` for the
  seasonal storages).

Values of other parameters that lost their decimal separator (equivalent
annual cost, additional cost, electrical power, electricity mix) and
truncated parameter names are not corrected yet. They are not used for the
cost functions. Reading such a value with
`energy_technology_catalogs.sources.parsing.parse_german_number` raises
`MangledNumber` instead of returning a wrong number.

## Licence and attribution

The catalog data are licensed under
[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Attribution:

> Daten: KWW-Technikkatalog Wärmeplanung, Version 1.1 (08/2026), J. Bosse,
> A. Fahning, V. Fried, D. Jessen, K. Prewitz, R. Schmid, R. Schönnagel;
> Hrsg.: dena / KWW; Nutzungsrechteinhaber: BMWE; CC BY 4.0; Änderungen:
> Auszug der Zeilen, aus denen die Kostenfunktionen gebildet werden, Werte
> unverändert.

The same text is available in code as
`catalog_attribution("kww_technikkatalog")["attribution"]`; plots, the
explorer and exported workbooks show it.

The snapshot in the package is an extract of the table on the Open Energy
Platform; the cost functions built from it are derived data (unit
conversion of sizes, interpolation between support points, one fitted
function) and are to be attributed in the same way.

Citation:

> Deutsche Energie-Agentur (dena, 2026): KWW-Technikkatalog Wärmeplanung.
> Version 1.1. Berlin.
