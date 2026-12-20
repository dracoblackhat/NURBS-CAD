"""``python -m structural_packaging.schemas [config]``

Without arguments prints the JSON Schema; with a config file validates it and
prints its fingerprint and placement order.
"""
import json
import sys

from pydantic import ValidationError

from .config import PipelineConfig


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(json.dumps(PipelineConfig.model_json_schema(), indent=2))
        return 0
    try:
        cfg = PipelineConfig.from_file(argv[0])
    except ValidationError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"ok  {cfg.name}  fingerprint {cfg.fingerprint()}")
    for s in cfg.ordered_subsystems():
        print(f"  p{s.priority}  {s.name:<20} {s.kind:<10} {s.fit:<9} "
              f"{s.target_volume:.4g} m^3  {s.mass():.4g} kg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
