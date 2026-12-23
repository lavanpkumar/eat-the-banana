"""Freeze the API contract as OpenAPI 3.1 (T-003).

    .venv/bin/python scripts/export_openapi.py

Client and server types generate from the emitted document. Regenerate it in
the same commit as any route change; CI fails if it drifts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.main import build_app  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "openapi.json"


def main() -> int:
    app = build_app({"warm_on_deploy": False, "json_logs": False})
    spec = app.openapi()
    assert spec["openapi"].startswith("3.1"), spec["openapi"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    print(f"wrote {OUT} ({spec['openapi']}, {len(spec['paths'])} paths)")
    for path in sorted(spec["paths"]):
        methods = ",".join(sorted(m.upper() for m in spec["paths"][path]))
        print(f"  {methods:<12} {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
