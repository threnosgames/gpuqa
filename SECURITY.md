# Security Policy

## What gpuqa is

gpuqa is a **read-only analysis tool**. It parses JSON files and prints reports.
It does not:

- measure or benchmark anything
- load drivers, access GPU registers, or open device handles
- require administrator/root privileges
- open network connections
- execute code contained in the benchmark files it reads
- write anywhere except stdout and the optional `--json-out` path

## Supported versions

| Version | Supported |
|---|---|
| 0.2.x | Yes |
| 0.1.x | No — please upgrade |

## Threat model

The realistic risks are small but non-zero:

1. **Malicious or malformed input files.** A hostile JSON file should cause a clean
   error, not a crash, hang or code execution. Benchmark files are parsed with the
   stdlib `json` module; no `eval`, no `pickle`, no dynamic import.
2. **Denial of service via pathological input.** Extremely large or deeply nested
   files could exhaust memory. Only process files you trust, or cap their size.
3. **Misleading output.** The tool can only check internal consistency and physical
   plausibility. It cannot prove a measurement was produced honestly. Treat a PASS
   as "not contradicted", never as "proven genuine".

## Reporting a vulnerability

Please **do not open a public issue** for a security problem. Contact the maintainer
privately through the GitHub profile linked on the repository
(https://github.com/threnosgames). Include:

- affected version (`python -m gpuqa --version`)
- a minimal reproduction
- the impact you believe it has

You will get an acknowledgement, and the fix and disclosure timing will be agreed
with you.

## Out of scope

- gpuqa is not a sandbox and does not defend against a malicious local user
- "wrong" results caused by fabricated input data — that is what `provenance` and
  `--strict` exist to surface, and it is a data problem, not a code vulnerability
- running gpuqa with elevated privileges (it never needs them)
