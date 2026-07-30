# Security Policy

## Supported versions

Security fixes are applied to the latest release on the default branch.

## Reporting a vulnerability

Please do not open a public issue for a suspected vulnerability. Use the
repository's **Security → Report a vulnerability** form (GitHub private
security advisory). Include reproduction steps, affected files or versions,
and the expected impact. Maintainers should acknowledge a report within seven
days and coordinate disclosure after a fix is available.

## Release security

Every release must pass the automated tests, Ruff, Bandit, `pip-audit`, a clean
PyInstaller build, a Microsoft Defender scan, and a cold-start check. Release
artifacts should be code-signed before public distribution when a signing
certificate is available.
