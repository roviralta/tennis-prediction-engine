# Tennis Prediction Engine

An ATP tennis prediction and analytics engine built with Python and machine learning.

## Goals

The system aims to:

- Predict ATP match winners.
- Produce calibrated win probabilities.
- Predict match statistics.
- Analyze player form and performance.
- Model surface-specific performance.
- Incorporate Elo and player-strength metrics.
- Explain predictions using SHAP.
- Backtest predictions without data leakage.
- Simulate complete tennis tournaments using Monte Carlo methods.

## Project Status

The CLI supports match winner probabilities, final set score probabilities, and
under/push/over probabilities for total-games lines.

## Technology

- Python
- Pandas
- Polars
- NumPy
- DuckDB
- Scikit-learn
- XGBoost
- LightGBM
- CatBoost
- SciPy
- Statsmodels
- SHAP
- MLflow
- Typer
- Jupyter
- Pytest

## Development

Install dependencies:

```bash
uv sync
```

Train and save the production winner model from the local ATP archive:

```bash
uv run tennis train-winner --artifact-path models/winner.joblib
```

The command uses all dated, labeled matches in the archive and reports the training row count and
latest tournament date. It does not calculate evaluation metrics on those training rows. To replace
an existing artifact, add `--overwrite`. Pass `--data-dir PATH` to use a different archive location.

Predict a future match after creating the artifact:

```bash
uv run tennis predict-winner \
  --player-a "Carlos Alcaraz" \
  --player-b "Jannik Sinner" \
  --date 20261201 \
  --surface Hard \
  --artifact-path models/winner.joblib
```

Names must match the ATP player file (case-insensitive); numeric player IDs can be used when names
are ambiguous. `--surface` is optional. The command prints both probabilities and the player with
the higher estimated probability. The requested date must be later than the artifact's recorded
training cutoff, and the artifact and `--data-dir` should come from the same local archive. The
archive currently ends on 2026-05-25, so forecasts after that date do not include later results
until the deferred data-refresh step is implemented.

Inspect candidate statistics-market coverage:

```bash
uv run tennis audit-markets --by-year
```

This command also reports observed target ranges and counts of internal
match-stat inconsistencies. The audit is diagnostic: it preserves every row
and does not silently repair or discard questionable values. Market outcomes
can be partitioned with explicit chronological cutoffs through
`split_market_target_table`; rows without a tournament date remain separate.

The audit reports parseable source coverage overall and by tournament year, classifies score lines,
and displays target range and consistency checks. Only completed, structurally valid scores produce
set and game targets. Retirements and ambiguous scores remain visible in the status counts but do
not become ordinary completed-match outcomes. Matches decided by a bracketed match tiebreak retain
set targets while game totals remain missing.

## Final set score and total games

Fit the fixed local models and save the artifact:

```bash
uv run tennis train-score
```

The default artifact path is `models/score.joblib`. Use `--artifact-path PATH` to
choose a path and `--overwrite` when replacing an existing artifact. The models use
eligible results through 2018 and the selected adjustments fitted on 2019. Pre-match
form and rankings at prediction time come from the supplied local archive. Use the
same archive for training and prediction.

```bash
uv run tennis predict-score \
  --player-a "Carlos Alcaraz" --player-b "Jannik Sinner" \
  --date 20261201 --best-of 3 --surface Hard \
  --line 21.5 --line 22 --line 22.5
```

The score shown lists the first requested player's sets first. You can omit
`--line` to see the default lines for the match format or repeat it to select
custom integer and half-integer lines. An integer line includes a push probability
for an exact match. When known, `--round`, `--draw-size`, and `--tourney-level`
supply tournament context. Unspecified context uses the fitted missing-value handling.

Games forecasts apply to standard completed matches. Set-score forecasts use eligible
completed match scores, including records with a match tiebreak. Dates must be later
than 2019-12-31, the fitting and calibration cutoff. The archive coverage can limit
the recency of the pre-match features.

To reproduce the fixed comparison on reserved score-market outcomes from 2022 onward:

```bash
uv run tennis validate-score
```

### Player games and game handicap

Train the joint model once with `uv run tennis train-game-pairs`. The default artifact
is `models/game-pairs.joblib`. Reproduce the frozen holdout with
`uv run tennis validate-game-pairs`.

```bash
uv run tennis predict-score \
  --player-a "Carlos Alcaraz" --player-b "Jannik Sinner" \
  --date 20261201 --best-of 3 --surface Hard \
  --player-line 12.5 --handicap -3
```

Use `--game-pairs` for the default player-game and handicap lines. Repeat
`--player-line` or `--handicap` for custom integer or half-integer lines.
A handicap is added to the first requested player's game count. For example,
`--handicap -3` covers when that player wins by four games or more, pushes
at exactly three games, and loses below that. Player counts and handicap
probabilities share a joint distribution. The existing total-games output uses
its separately validated model.

### Aces, double faults, and breaks

`uv run tennis train-stats` evaluates the fixed models on chronological validation
and held-out outcomes, prints the metrics as CSV, and saves qualifying market/format
combinations to `models/statistics.joblib`.

```bash
uv run tennis predict-score \
  --player-a "Carlos Alcaraz" --player-b "Jannik Sinner" \
  --date 20261201 --best-of 3 --surface Hard
```

With the locally saved models, the command includes player games, handicaps, aces,
double faults, and breaks by default. For these counts, `2+` means at
least two, and the display extends through the predicted 95th percentile (with at
least four thresholds). Repeat `--aces-line`, `--double-faults-line`, or `--breaks-line` to
replace a market's automatic thresholds with custom lines. Use `--no-stats` or
`--no-game-pairs` to hide those sections. These statistics are shown per player. Integer lines show the exact-outcome probability as `push`. The forecasts
apply to completed, labeled matches comparable to the archive. The double-faults
gain is small, especially at best of three.

## Complete pre-match report

```bash
uv run tennis forecast \
  --player-a "Carlos Alcaraz" --player-b "Jannik Sinner" \
  --date 20261201 --best-of 3 --surface Hard
```

The report combines the dedicated winner forecast, ATP ranking, recent overall
and surface form, prior head-to-head meetings, and the latest eligible match and
ranking dates in the local archive. The remaining sections show the set score,
total games, player games, handicaps, aces, double faults, and breaks. Each
player count section chooses its lines automatically. The winner and set-score
models are fitted separately, so their implied win probabilities can differ.

Use the local artifacts created by `train-winner`, `train-score`,
`train-game-pairs`, and `train-stats`. The score artifact is required. The report
identifies unavailable optional models and missing historical data. It does not
refresh the archive.

## Planned remote data workflow

The current commands use local ATP data. The planned hobby deployment keeps the
historical archive in a private Neon database and uses TennisMyLife for daily
match updates. The historical import and opt-in Neon forecast are available.
The daily schedule is pending.

Keep the existing archive for the migration. The first milestone is to import
it and compare the same forecast against both data sources before changing
the CLI default. See [Data sources](DATA_SOURCES.md) for source details.

### Initial PostgreSQL import

Inspect the local archive with `uv run --locked tennis import-atp --preview`.
For the remote import, install the optional client with
`uv sync --locked --extra postgres` and set `TENNIS_DATABASE_URL` to the
private database connection string. Keep the credential out of source control.
Copy the connection string for the private database from the Neon console into
`TENNIS_DATABASE_URL` in the ignored `.env` file. Preserve the connection
parameters provided by Neon. Check connectivity, TLS, and schema creation
privileges before running the import:

```bash
uv run --locked --extra postgres --env-file .env tennis check-atp-db
uv run --locked --extra postgres --env-file .env tennis import-atp
```

The command creates the `atp_archive` schema, copies the initial snapshot in one
transaction, verifies row counts and date ranges, and reports storage in bytes
including indexes. Repeating the same import checks the existing snapshot
without duplicating rows. The command rejects a different snapshot.

### Forecast from Neon

```bash
uv run --locked --extra postgres --env-file .env tennis forecast \
  --source neon --player-a "Carlos Alcaraz" --player-b "Jannik Sinner" \
  --date 20261201 --best-of 3 --surface Hard
```

The database reader filters match and ranking data for the two players and
retains original archive order. Match history uses strictly earlier tournament
dates and rankings use dates on or before the request. The report uses the
same saved models as the CSV path. Omit `--source neon` to use the local archive,
or pass `--source csv` explicitly.

### Compare the daily data source

```bash
uv run --locked tennis audit-tennismylife --year 2026 --verify-players
```

The audit downloads the selected ATP singles season and compares it with the
local Sackmann import baseline. Pass `--csv PATH` to repeat the check with a
saved download. Use `--profiles-csv PATH` to supply saved ATP profiles.
Player verification matches source names and birthdays. Candidate counts are for review. This command does not write
to Neon.

Use `--observed-date YYYYMMDD --forecast-date YYYYMMDD` to preview the date
rule for a saved feed. The observation day is when the particular result
version was actually seen. Both dates must precede the forecast day.

### Sync recent TennisMyLife results

```bash
uv run --locked --extra postgres --env-file .env tennis sync-tennismylife --year 2026
uv run --locked --extra postgres --env-file .env tennis sync-tennismylife --year 2026 --apply
```

The first command previews eligible results. The second appends them to Neon
in a separate source-version table. The job reads the historical baseline
from Neon. Both players must have corroborated identities, and the result
must be completed, unambiguous, and after the original archive cutoff.
Repeat runs skip unchanged records. Updated qualifying rows keep their
previous versions. Forecasts read the latest version observed strictly before
the forecast day, and require the source date to precede that day as well.
Observations use UTC dates. This command updates match results only.
