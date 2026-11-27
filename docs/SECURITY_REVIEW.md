# Security review

Studio is intended for localhost. Trusted hosts, mutation origin checks, bounded files, Pydantic tool arguments, scoped artifact UUIDs and typed DAG edges constrain requests. Model output cannot register arbitrary commands or pass arbitrary URLs to a local vision tool. Dataset archive paths derive from validated names and generated IDs. Markdown limits rendering to an allowlist of presentation elements.

Cloud media transfer is gated by saved Settings. The isolated VLM baseline accepts only the named public fixtures. Connection testing reads saved endpoints. Changing authority requires an explicit key replacement or clearing. HTTP clients use normal TLS validation and provider requests disallow redirects. Link-local and multicast literal endpoint addresses are rejected. Custom endpoints remain administrator-controlled configuration, including explicitly supported loopback services. Open network multi-tenant use requires authentication, origin isolation and operational controls.

Windows DPAPI protects the saved key. GET responses, tool evidence and the experiment ledger exclude credentials and hidden reasoning. The archived Git references and staged index were scanned with a project-local metadata-only scanner. Its patterns are limited, and do not replace a full release audit. [Audit command](../scripts/audit_checkout.py)

Runtime files, model weights, experiment databases, private configuration, media downloads and large cross-platform dependencies remain in ignored directories. Public screenshot and benchmark assets are prepared from the isolated fixtures. Docker startup binds the container service to a host loopback port by default.

## Dependency checks

The core lock initially flagged Pillow 12.1.1 and pytest 9.0.2 in PyPI version vulnerability metadata. Current lock revisions use Pillow 13.0.0 and pytest 9.2.0. The repeat checked 26/26 pins with no findings in the metadata. npm's production dependency audit reported zero findings. Optional model profiles and native wheels have separate dependency graphs. [PyPI Pillow](https://pypi.org/project/Pillow/13.0.0/) · [PyPI pytest](https://pypi.org/project/pytest/9.2.0/)
