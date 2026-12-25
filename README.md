# Panelest.jl

`Panelest.jl` estimates panel models with high-dimensional fixed effects. I
mainly use it as a Julia analogue of the common `fixest` workflow: OLS,
Poisson, logit/probit, IV, clustering, and formulas with absorbed fixed effects.
For large tables it can also read from DuckDB.

## Models

| Function   | Model                        |
|------------|------------------------------|
| `feols`    | OLS                          |
| `feiv`     | Instrumental Variables / 2SLS|
| `fepois`   | Poisson                      |
| `felogit`  | Logit                        |
| `feprobit` | Probit                       |
| `clogit`   | Conditional Logit            |
| `cre`      | Correlated Random Effects    |
| `etwfe`    | Wooldridge extended TWFE for staggered DiD; `emfx` aggregates effects. Matches R `etwfe` 0.6, controls and Poisson included |

## Performance

On the benchmark below, `Panelest.jl` is in the same range as
[fixest](https://lrberge.github.io/fixest/) for OLS:

| Sample Size | Fixed Effects    | fixest (R) | Panelest.jl | Ratio        |
|-------------|------------------|------------|-------------|--------------|
| 100K        | 2 FE (simple)    | 0.031s     | 0.024s      | **0.76x** ✅ |
| 1M          | 2 FE (simple)    | 0.618s     | 0.45s       | **0.73x** ✅ |
| 1M          | 3 FE (simple)    | 0.527s     | 0.45s       | **0.85x** ✅ |
| 1M          | 2 FE (difficult) | 6.17s      | 4.97s       | **0.81x** ✅ |

OLS uses demeaning followed by a Cholesky solve, with an Irons-Tuck accelerated
demeaning step similar to the one used by `fixest`.

## Installation

```julia
using Pkg
Pkg.develop(path="Panelest.jl")
```

## Quick Start

```julia
using Panelest, DataFrames

df = DataFrame(y = rand(1:10, 1000), x = randn(1000),
               id = repeat(1:100, inner=10), year = repeat(1:10, outer=100))

# OLS with two-way fixed effects
feols(df, @formula(y ~ x + fe(id) + fe(year)))

# Poisson
fepois(df, @formula(y ~ x + fe(id) + fe(year)))

# Clustered standard errors
feols(df, @formula(y ~ x + fe(id) + fe(year)), vcov = Vcov.cluster(:id))
```

## Tutorials

Full documentation: **https://xiangao.github.io/Panelest.jl/dev/**

| Tutorial | Description |
|----------|-------------|
| [Getting Started](https://xiangao.github.io/Panelest.jl/dev/tutorials/01_getting_started/) | Installation, basic syntax, fixed effects |
| [Non-Linear Models](https://xiangao.github.io/Panelest.jl/dev/tutorials/02_nonlinear_models/) | Poisson, Logit, Probit, Conditional Logit |
| [fixest Examples](https://xiangao.github.io/Panelest.jl/dev/tutorials/03_fixest_examples/) | Side-by-side comparison with R's fixest |
| [Staggered DiD](https://xiangao.github.io/Panelest.jl/dev/tutorials/04_staggered_did/) | Difference-in-differences with staggered adoption |
| [DuckDB Integration](https://xiangao.github.io/Panelest.jl/dev/tutorials/05_duckdb_integration/) | Out-of-core estimation from database tables |
| [Benchmarking](https://xiangao.github.io/Panelest.jl/dev/tutorials/06_benchmarking/) | Performance comparison vs fixest (R/C++) |

## Instrumental Variables

```julia
# Single instrument
feiv(df, @formula(y ~ x_exo + fe(id)), endo=:x_endo, inst=:z)

# Diagnostics
model.diagnostics.first_stage_F   # first-stage F-statistic
model.diagnostics.wu_hausman      # Wu-Hausman endogeneity test
model.diagnostics.sargan          # Sargan overidentification test
```

## DuckDB (out-of-core)

```julia
using Panelest, DuckDB, DBInterface

con = DBInterface.connect(DuckDB.DB())
# DuckDB.execute(con, "CREATE TABLE data AS SELECT * FROM 'large.parquet'")

fepois(con, "data", @formula(y ~ x + fe(id) + fe(year)))
```


## Development note

I used Claude Code (Anthropic) to help develop this package. As the maintainer I reviewed and tested all the code it generated. I understand what the code does.
