# Progress

| Area | Status |
|---|---|
| ML research (datasets, cleaning, shared split, models A/B/C) | **Complete.** Selected and frozen: A = B4cal, B = R9c, C = C3aug |
| Coordinated held-out evaluation (`COORD-20261213-03`) | **Complete, run exactly once.** Must not be re-run |
| External evaluation | **Complete** (exploratory) |
| Fresh-data annotation analysis | **Complete** (AI-assisted labels; insufficient class support) |
| Fresh-data model evaluation | **Not executed** (owner decision) |
| Human linguistic spelling review | **Deferred** |
| Consolidated documentation (`docs/`) | **Complete** |
| Portable inference package (`toxiscan_inference/`) | **Complete and verified** locally (Python 3.13.1, Windows 10, CPU) |
| GitHub release | **Prepared and verified locally.** The five release commits and this status commit exist locally. The owner approved publishing all three models to `main` (Model B under CC BY-NC-SA 4.0, non-commercial academic use). **GitHub publication and remote-clone verification were pending when this file was committed**; this row is updated once they are done |
| Django application | **Not started.** The remote repository was empty when inspected (no teammate work existed) |

## Log
* ML release prepared, committed locally (five release commits plus this status commit) and verified from a fresh local clone. Not yet published to GitHub when this entry was written.
* *(Teammate: add one dated line per completed phase.)*
