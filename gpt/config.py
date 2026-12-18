"""Experiment configuration.

One YAML file per experiment (see configs/), with three sections that map to the dataclasses below:
    model: GPTConfig     architecture (layers, width, heads, positional embedding, ...)
    optim: OptimConfig   optimizer and learning-rate schedule
    train: TrainConfig   data, batch size, run length, logging

Any value can be overridden on the command line as section.key=value, e.g.
    python scripts/train.py --config tiny model.n_layer=8 optim.name=sgd optim.lr=0.1
"""

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

from gpt.model.config import GPTConfig

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

OPTIMIZERS = ("adamw", "adam", "sgd")
SCHEDULES = ("cosine", "linear", "constant")


@dataclass
class OptimConfig:
    name: str = "adamw"  # "adamw" | "adam" | "sgd"
    lr: float = 1e-3  # peak learning rate (reached at the end of warmup)
    min_lr: float = 1e-4  # learning rate at the end of the schedule (ignored by "constant")
    schedule: str = "cosine"  # decay after warmup: "cosine" | "linear" | "constant"
    warmup_steps: int = 500  # linear warmup from ~0 to lr
    weight_decay: float = 0.1  # applied to weight matrices and embeddings only, not biases/LayerNorm
    beta1: float = 0.9  # adam / adamw
    beta2: float = 0.95  # adam / adamw
    eps: float = 1e-8  # adam / adamw
    momentum: float = 0.9  # sgd
    grad_clip: float = 1.0  # max gradient norm; 0 disables clipping

    def __post_init__(self):
        assert self.name in OPTIMIZERS, f"optim.name must be one of {OPTIMIZERS}"
        assert self.schedule in SCHEDULES, f"optim.schedule must be one of {SCHEDULES}"


@dataclass
class TrainConfig:
    data_dir: str = "data/tinystories"
    out_dir: str = "out/tiny"
    init_from: str = "scratch"  # "scratch" or "resume" (continue from out_dir/ckpt.pt)
    overwrite: bool = False  # allow a scratch run to replace an existing out_dir/ckpt.pt
    # tokens per optimizer step = batch_size * grad_accum_steps * model.seq_len
    batch_size: int = 32
    grad_accum_steps: int = 4
    max_steps: int = 10000
    log_interval: int = 10
    eval_interval: int = 250
    eval_batches: int = 50
    sample_interval: int = 500
    sample_prompt: str = "Once upon a time"
    seed: int = 1337
    device: str = "cuda"

    def __post_init__(self):
        assert self.init_from in ("scratch", "resume"), 'train.init_from must be "scratch" or "resume"'


@dataclass
class Config:
    model: GPTConfig = field(default_factory=GPTConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


SECTIONS = {"model": GPTConfig, "optim": OptimConfig, "train": TrainConfig}


def _coerce(value, default, where: str):
    """Convert a YAML / command-line value to the type of the field's default."""
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ValueError(f"{where}: expected true/false, got {value!r}")
        return value
    try:
        if isinstance(default, int):
            if isinstance(value, float) and not value.is_integer():
                raise ValueError
            return int(value)
        if isinstance(default, float):
            return float(value)  # also handles "1e-3", which YAML reads as a string
    except ValueError:
        raise ValueError(f"{where}: expected {type(default).__name__}, got {value!r}") from None
    return str(value)


def _build(cls, values: dict, section: str):
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"unknown {section} option(s) {sorted(unknown)}; valid: {sorted(known)}")
    defaults = cls()
    kwargs = {k: _coerce(v, getattr(defaults, k), f"{section}.{k}") for k, v in values.items()}
    return cls(**kwargs)


def resolve_config_path(name_or_path: str) -> Path:
    """'tiny' -> configs/tiny.yaml; a path is used as-is."""
    path = Path(name_or_path)
    if path.exists():
        return path
    path = CONFIG_DIR / f"{name_or_path}.yaml"
    if path.exists():
        return path
    available = sorted(p.stem for p in CONFIG_DIR.glob("*.yaml"))
    raise FileNotFoundError(f"no config {name_or_path!r}; available in configs/: {available}")


def load_config(name_or_path: str | None = None, overrides: list[str] = ()) -> Config:
    """Load a YAML config, apply section.key=value overrides, and validate everything."""
    raw = {}
    if name_or_path:
        with open(resolve_config_path(name_or_path)) as f:
            raw = yaml.safe_load(f) or {}

    for item in overrides:
        key, sep, value = item.partition("=")
        section, dot, name = key.partition(".")
        if not sep or not dot:
            raise ValueError(f"override {item!r} must look like section.key=value, e.g. model.n_layer=8")
        raw.setdefault(section, {})[name] = yaml.safe_load(value)  # "8" -> 8, "true" -> True, "sgd" -> "sgd"

    unknown = set(raw) - set(SECTIONS)
    if unknown:
        raise ValueError(f"unknown config section(s) {sorted(unknown)}; valid: {list(SECTIONS)}")
    return Config(**{s: _build(cls, raw.get(s) or {}, s) for s, cls in SECTIONS.items()})


def config_to_dict(cfg: Config) -> dict:
    return asdict(cfg)


def save_config(cfg: Config, path: Path):
    with open(path, "w") as f:
        yaml.safe_dump(config_to_dict(cfg), f, sort_keys=False)
