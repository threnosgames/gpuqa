# Changelog

All notable changes to this project are documented here.
Format follows Keep a Changelog, and this project adheres to Semantic Versioning.

## [Unreleased]

## [0.2.2] - 2026-12-09

### Added

- **Two-card GEMM fixtures** from one boot with both cards unlocked:
  `fixtures/rtx3090/unlocked-twocard.json` and `fixtures/rtx3060-ikikart/unlocked.json`
  (RTX 3060 on PCIe 3.0 x4). 3090 ×1.77–1.93, 3060 ×1.87–2.10, control paths flat.
- Tests: two-card discriminative verdicts and a check that each file's telemetry comes
  from the measured card (name, PCIe width, one visible CUDA device). 66 tests total.
- CI validates and compares the two-card fixtures.
- **Release workflow** (`.github/workflows/release.yml`): when the version in
  `pyproject.toml` changes on `master`, the `v<version>` tag and GitHub release are
  created automatically. Notes come from `docs/releases/v<version>.md` or this file.
- CI now validates and compares the RTX 3090 fixtures as well.

## [0.2.1] - 2026-12-09

### Added

- **RTX 3090 (GA102) fixtures** in `fixtures/rtx3090/`: one stock and two unlocked
  real measurements at equal protocol (4096³, 300 iterations). Hostname and local DLL
  paths removed. Result: primary paths ×1.67–1.93, control paths flat, discriminative.
- **`tests/test_rtx3090.py`**: 5 tests (provenance, arithmetic, plausibility with
  `--max-tflops 285`, discriminative verdict, personal-data scrub). 63 tests total.
- README: RTX 3090 section, including the non-discriminative cold first set and the
  9 Dec 2026 two-card (3090 + 3060) loader result, which is not yet backed by GEMM data.

### Fixed

- `gpuqa --version` now reads the package version instead of a hard-coded string.

## [0.2.0] - 2026-11-15

### Added

- **Multiple stock baselines.** `--stok` is now repeatable. With two or more stock
  runs, ratios are computed as a full cross-product over every (unlock, stock) pair
  and reported as a min-max range. Reports show stock min / median / max per path,
  and the JSON output carries every individual stock value.
- **`validate --strict`.** Fails with exit code 1 when `provenance` is not
  `measured`. Without the flag the file is still validated but a prominent
  warning is printed.
- **`compare --allow-non-measured`.** `compare` now refuses to compare
  non-`measured` input by default (exit code 1). This flag overrides the
  refusal; the warning stays in the report either way.
- **Protocol mismatch warning.** `compare` warns when stock and unlocked runs
  differ in `protocol.size`, `protocol.iters` or `protocol.warmup`.
  A different iteration count changes thermal and power-throttle behaviour and can
  shift ratios by itself.
- **Provenance warning in reports.** Non-`measured` runs are named explicitly in
  the Warnings section of the Markdown report.
- **Tests.** 28 new hardware-independent tests covering multi-stock comparison,
  control tolerance, protocol mismatch, provenance enforcement and CLI exit codes
  (58 tests total, up from 30).
- `CONTRIBUTING.md`, `SECURITY.md`, this changelog, and an English
  "Usage and Methodology" section in the README.

### Fixed

- **`--control-tolerance` was a dead flag.** It was parsed and accepted but
  never used: two different values produced byte-identical reports. The tolerance is
  now stored on the comparison, actually drives the control-path verdict, and the
  effective value is printed in the report so it is auditable.
- **`provenance` was recorded but not enforced.** A file marked `simulated`
  passed `validate` exactly like a measured one, defeating the purpose of the
  field. It is now surfaced and enforceable.
- **Turkish characters rendered as replacement characters** in console output on
  cp1254/cp857 code pages. stdout/stderr are reconfigured to UTF-8 with
  `errors="replace"`.
- **Multi-stock input raised an opaque AttributeError** — lists are now handled
  explicitly and invalid input raises a clear TypeError.
- **Markdown table misalignment** when an unlocked run lacked a path present in
  another run. Missing values keep their column and appear as null in per-run JSON.
- **Control verdict in JSON.** `kontrol_duz` now reflects the configured tolerance,
  matching the Markdown report.
- Protocol and environment warnings cover all stock/unlock pairs.

### Changed

- Report header reads "Stok kosum (coklu, N baseline)" when several stock baselines
  are supplied, instead of silently showing only the first.
- The JSON summary now includes `control_tolerance`, `coklu_stok`,
  `stok_tflops_hepsi`, `stok_min` / `stok_median` / `stok_max`
  and per-run `provenance`.
- CI now runs on `ubuntu-24.04` with `fail-fast: false`.

## [0.1.0] - 2026-11-13

### Added

- Initial release: `validate`, `recompute` and `compare` subcommands.
- Arithmetic recomputation (TFLOPS = FLOP / seconds), plausibility ceiling on
  TFLOPS, NVML sample-count check, control-path verdict, environment mismatch
  detection, same-boot detection.
- JSON Schema (2020-12) for benchmark files and three fixtures including a
  deliberately corrupt one used as a negative test.
- 30 tests, MIT license, GitHub Actions CI across Python 3.9 / 3.11 / 3.12.
