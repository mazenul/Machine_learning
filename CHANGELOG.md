# Changelog

All notable changes to this project are recorded here, newest first.

## 2026-12-24: professional update

The notes are easier to read, and the code can be copied and run in order.

### Added

- Notes on splitting for regression and time series, and on filling missing text values
- README overview, MIT license and `.gitignore`

### Changed

- The single long README is now five files in `notes/`
- Code is in proper code blocks, with named placeholders at the top

### Fixed

- Misspelled code, such as `improt`, `random_status` and `X_tarin_prep`
- `stratify` was combined with `shuffle=False`, which scikit-learn does not allow
- The outlier code used the feature name as the limit
- Yes/No encoding had invalid syntax
- Removing outliers left the labels out of step with the features
- XGBoost classification failed on text labels

---

## How to use this file

Add a new section at the top for each update, with the date and a short list under **Added**, **Changed**, **Fixed** or **Removed**.
