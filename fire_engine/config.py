from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None, workdir=None):
    """Load config.yaml. `workdir` re-roots all relative paths (used by tests)."""
    path = Path(path) if path else ROOT / "config" / "config.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["workdir"] = Path(workdir) if workdir else ROOT
    return cfg


def p(cfg, rel):
    """Resolve a config-relative path against the workdir."""
    return Path(cfg["workdir"]) / rel
