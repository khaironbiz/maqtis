import argparse
import json
from pathlib import Path

import yaml

from src.api.app import app


def export_openapi(
    *,
    json_path: str | Path | None = "docs/openapi.json",
    yaml_path: str | Path | None = "docs/openapi.yaml",
) -> dict:
    """Export the FastAPI OpenAPI schema to JSON and/or YAML files."""
    schema = app.openapi()

    if json_path:
        target_json = Path(json_path)
        target_json.parent.mkdir(parents=True, exist_ok=True)
        target_json.write_text(json.dumps(schema, indent=2), encoding="utf-8")

    if yaml_path:
        target_yaml = Path(yaml_path)
        target_yaml.parent.mkdir(parents=True, exist_ok=True)
        target_yaml.write_text(
            yaml.safe_dump(schema, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    return schema


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MAQTIS OpenAPI specification")
    parser.add_argument("--json", default="docs/openapi.json", help="Output path untuk OpenAPI JSON")
    parser.add_argument("--yaml", default="docs/openapi.yaml", help="Output path untuk OpenAPI YAML")
    args = parser.parse_args()

    schema = export_openapi(json_path=args.json, yaml_path=args.yaml)
    print(f"Exported OpenAPI {schema.get('openapi')} ({len(schema.get('paths', {}))} paths) -> {args.json}, {args.yaml}")


if __name__ == "__main__":
    main()
