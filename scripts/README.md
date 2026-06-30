# Scripts

Scripts are organized by use:

- `figures/`: manuscript and supplementary figure rendering.
- `validation/`: Jurkat C2S, Systema, cross-system and calibration analyses.
- `data_prep/`: annotation/resource preprocessing and data-inspection helpers.
- `notebooks/`: cleaned notebook snapshot for the primary scGPT workflow.
- `legacy/`: original development scripts preserved without refactoring.

Many figure scripts were produced as final manuscript renderers and may contain
local path constants near the top of the file. Update those paths for a new
machine before running. Shared logic that is independent of local paths lives in
`src/scperturbtrust/`.
