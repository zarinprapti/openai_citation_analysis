# Validation record

18 September 2026.

- Original v2: 41 supplied tests passed.
- Original v4: 77 supplied tests passed.
- Reviewed native copy: 93 tests passed (77 retained/adapted fixture tests and 16 new native regression tests).
- Final command: `python3 -m unittest discover -s tests -q`.
- Final result: `Ran 93 tests in 2.265s` / `OK`.
- The end-to-end synthetic check covers saved responses, analysis, mocked page enrichment, snapshots, coded joins, native descriptive stages, visibility and variation.
- Some original tests use local loopback HTTP servers. No paid model calls were made. Optional trafilatura extraction was not installed for validation.
- Passing tests do not validate live account/model access, native telemetry completeness beyond the API contract, original experimental regression inference or external validity.

See REVIEW.md for supported scope and known research limitations.
