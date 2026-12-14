<!--
SPDX-FileCopyrightText: 2026 energy-technology-catalogs contributors <https://github.com/OpenEnergyPlatform/energy-technology-catalogs>
SPDX-License-Identifier: CC-BY-4.0
-->

# Examples

Every public function of the cost function sub-packages is used in one of
the scripts in the folder
[`examples/`](https://github.com/OpenEnergyPlatform/energy-technology-catalogs/tree/develop/examples)
of the repository. The scripts are shown below as they are in the
repository; the test suite runs each of them, so they match the current
code.

The scripts are divided into cells by `# %%` comments. In VS Code or
Spyder a cell is run on its own in the interactive window and the result of
its last line is displayed; `python examples/<file>.py` runs a script as a
whole without output. All numbers in the examples are invented; only
"Data sources" reads the catalog data shipped with the package.

The examples of the plots, the explorer and the Excel export need the
optional dependencies: `pip install energy-technology-catalogs[viz]`.

## Cost functions and forms

```python
--8<-- "examples/01_cost_functions_and_forms.py"
```

## Price adjustment

```python
--8<-- "examples/02_price_adjustment.py"
```

## Uncertainty

```python
--8<-- "examples/03_uncertainty.py"
```

## Unit sizing

```python
--8<-- "examples/04_unit_sizing.py"
```

## Fitting and calibration

```python
--8<-- "examples/05_fitting_and_calibration.py"
```

## Files and registry

```python
--8<-- "examples/06_files_and_registry.py"
```

## Data sources

```python
--8<-- "examples/07_data_sources.py"
```

## Plots

```python
--8<-- "examples/08_plot_cost_curves.py"
```

## Excel export

```python
--8<-- "examples/09_excel_export.py"
```

## Static explorer page

```python
--8<-- "examples/10_static_explorer.py"
```

## Explorer

```python
--8<-- "examples/11_run_explorer.py"
```

## Comparing data origins

```python
--8<-- "examples/12_compare_origins.py"
```
