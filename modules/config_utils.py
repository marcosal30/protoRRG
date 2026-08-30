import os

import yaml


def load_yaml(path):
    """Load a YAML file into a dict. Returns {} if path is None or missing."""
    if not path or not os.path.isfile(path):
        return {}
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def expand_env_vars(d):
    """Recursively expand ${VAR}/$VAR placeholders in string values."""
    return {
        k: (os.path.expandvars(v) if isinstance(v, str) else v)
        for k, v in d.items()
    }
