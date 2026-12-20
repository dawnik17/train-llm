from pathlib import Path

import yaml

CONFIG = Path(__file__).parent / "config"


def merge(a, b):
    for k, v in b.items():
        a[k] = (
            merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
        )
    return a


def load_config(experiments):
    """config/v1.yml, then each experiment in order: a name in config/ or a YAML path (later keys win)."""
    cfg = {}
    for name in ["v1", *experiments]:
        merge(
            cfg,
            yaml.safe_load(
                open(
                    name if name.endswith((".yml", ".yaml")) else CONFIG / f"{name}.yml"
                )
            ),
        )
    return cfg
