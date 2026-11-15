# Contributing to gpuqa

Thanks for helping. gpuqa is small on purpose — please keep it that way.

## Ground rules

1. **gpuqa never measures anything.** It reads benchmark JSON and audits it. A pull
   request that adds hardware access, driver loading, CUDA/NVML calls or network
   access will be declined. The only permitted imports are the Python standard library.
2. **No new runtime dependencies.** `pyproject.toml` must keep `dependencies = []`.
3. **Do not weaken a test to make it pass.** If a test is wrong, say why in the pull
   request instead of deleting it.
4. **Personal data never enters the repository.** No usernames, no `\\Users\\` paths,
   no MAC or IP addresses, no device serial numbers, no tokens. Fixtures must be
   synthetic or fully sanitised.
5. **`provenance` must be honest.** Illustrative fixtures are `fixture`, synthetic
   demos are `simulated`, and real hardware captures are `measured`, including
   sanitized captures used as test fixtures.

## Development setup

    git clone https://github.com/threnosgames/gpuqa
    cd gpuqa
    python -m unittest discover -s tests -v

Python 3.9, 3.11 and 3.12 are all supported and tested in CI. There is nothing to
install: the project uses the standard library only.

## Before opening a pull request

- [ ] `python -m unittest discover -s tests -v` passes locally
- [ ] New behaviour has a hardware-independent test
- [ ] `python -m gpuqa validate fixtures/stock.json` still exits 0
- [ ] `python -m gpuqa validate fixtures/corrupt_impossible.json` still exits 1
- [ ] `python -m gpuqa compare --stok fixtures/stock.json --unlock fixtures/unlocked.json` still exits 0
- [ ] No personal data added
- [ ] `CHANGELOG.md` updated under `Unreleased`

## Reporting a bug

Include:

- the exact command you ran and its exit code
- the full output
- the Python version and OS
- if possible, a minimal JSON file that reproduces it

If the problem is about a specific measurement file, sanitise it first.

## Code style

Match the surrounding code. Comments and docstrings are in Turkish or English —
either is fine, but keep a file internally consistent. Prefer explicit code over
clever code: this tool is used to audit claims, so its own logic must be readable.
