import argparse
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class Config:
    model_name: str
    out_dir: str

    # Data
    train_dataset: str = "mmlu"  # in-distribution: split into train/test
    n_questions: int = 2000
    test_frac: float = 0.3
    ood_dataset: str | None = "arc_challenge"  # held-out distribution, eval only
    n_ood_questions: int = 500
    seed: int = 0
    allow_abstain: bool = False  # add an "(E) I don't know" option the model may pick when unsure

    # Model / generation
    dtype: str = "bfloat16"
    enable_thinking: bool = False  # Qwen3 chat-template flag
    gen_batch_size: int = 16
    max_new_tokens: int = 96
    backend: str = "hf"  # "hf" (transformers generate) or "vllm"
    temperature: float = 0.0  # 0 = greedy; Qwen3 recommends 0.6 / top_p 0.95 / top_k 20 with thinking
    top_p: float = 1.0
    top_k: int = -1
    max_model_len: int = 8192  # vllm only
    gen_splits: list[str] | None = None  # generate only these splits (e.g. ["test"] for a pilot); None = all
    gen_max_questions: int | None = None  # per split, first N questions

    # Activations
    extract_batch_size: int = 8
    layers: list[int] | None = None  # indices into hidden_states (0 = embeddings); None = all
    positions: list[str] = field(
        default_factory=lambda: ["prompt_last", "pre_answer", "response_mean"]
    )

    @property
    def out(self) -> Path:
        return Path(self.out_dir)


def load_config(path: str, overrides: list[str] | None = None) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        raw[key] = yaml.safe_load(val)
    known = {f.name for f in fields(Config)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    return Config(**raw)


def cli(description: str) -> Config:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    args = p.parse_args()
    cfg = load_config(args.config, args.set)
    cfg.out.mkdir(parents=True, exist_ok=True)
    return cfg
