# impact-scanner





Tkinter + OpenCV desktop app that detects bullet holes on target photos, measures
group size and stores results in SQLite.

- Read `docs/TECHNICAL.md` first: structure, data model, detection algorithm with its
  tuned constants, DB schema, known limitations.
- End-user behaviour is described in `docs/USER_GUIDE.md`.
- Environment: `.\setup.ps1` (creates `.venv`), `.\run.ps1` (starts the app).
  Python: `.venv\Scripts\python`.
- After touching `target_analyzer/detection.py`, run
  `.venv\Scripts\python tests\check_samples.py` and inspect `tests\out\*_detected.jpg`.
- `detection.py`, `stats.py` and `drawstyle.py` must stay free of Tk and SQLite imports.
- `targets.db` in the repo holds real records: test `db.py` changes on a copy. Schema
  changes go through `SCHEMA_VERSION` + an idempotent `_migrate_vN()` in `db.py`.

## Rust edition (`crates/`)

A pure-Rust port of the same app, sharing `targets.db`, the stored copies, the settings
JSON, the labels and `hole_net.onnx` with the Python version.

- `crates/core` (`impact-core`): detection, network (tract), stats, db, images, labels,
  export, record filters, draw style. No GUI code. `imgproc.rs` holds the pure-Rust
  replacements of the OpenCV calls, each following the OpenCV convention it replaces.
- `crates/app` (`impact-scanner`): egui UI. `cargo run -p impact-scanner --release -- [db]`
  (default `targets.db` in the current folder).
- Checks: `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`.
  After touching `detection.rs` or `imgproc.rs`, run
  `cargo run -p impact-core --release --bin check_samples` (add `--net` for the network)
  and compare with `tests\check_samples.py`; images go to `tests\out\rust\`.
- A schema change must land in `db.py` and `db.rs` together (same `SCHEMA_VERSION`).
