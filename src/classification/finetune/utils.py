from pathlib import Path

import torch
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


def coarse_ids(labels, depth):
    """Class id -> id of its taxonomy path cut to `depth` levels (labels are " > "-joined paths)."""
    prefixes = [" > ".join(label.split(" > ")[:depth]) for label in labels]
    index = {p: i for i, p in enumerate(dict.fromkeys(prefixes))}
    return torch.tensor([index[p] for p in prefixes])


def path_ids(labels):
    """[classes, max depth] ids of each class's path prefixes ("A", "A > B", ...); -1 past the class's depth."""
    paths = [label.split(" > ") for label in labels]
    index = {}
    rows = [
        [index.setdefault(" > ".join(p[: d + 1]), len(index)) for d in range(len(p))]
        for p in paths
    ]
    depth = max(map(len, rows))
    return torch.tensor([r + [-1] * (depth - len(r)) for r in rows])
