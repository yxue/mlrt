"""PYTHONPATH=src .venv/bin/python -m minilm.train。"""

import argparse
import hashlib
import json
import math
import time
import shutil
from pathlib import Path

import torch
import yaml

from .checkpoint import CheckpointManager, resume_signature
from .data import DataLoaderFactory
from .corpus import iter_texts
from .logger import TensorBoardLogger
from .model import MiniLM
from .tokenizer import CharTokenizer
from .trainer import Trainer


# Relative data paths are resolved against the repository, not the YAML location.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    schema = {
        "data": {"path", "max_chars", "context_length"},
        "model": {"hidden_dim", "heads", "layers"},
        "evaluation": {"interval", "num_samples", "max_chars", "patience"},
        "logging": {"log_dir", "run_name", "interval"},
        "checkpoint": {"interval"},
        "training": {"batch_size", "steps", "learning_rate", "fixed_batch", "max_hours"},
    }
    if not isinstance(config, dict) or set(config) != {"seed", *schema}:
        raise ValueError(
            "Config must contain exactly seed, data, model, training, evaluation, logging and checkpoint"
        )
    for section, keys in schema.items():
        actual = set(config[section]) if isinstance(config[section], dict) else set()
        if section == "checkpoint":
            actual -= {"best_weights_only"}
        if not isinstance(config[section], dict) or actual != keys:
            raise ValueError(
                f"{section} must contain exactly: {', '.join(sorted(keys))}"
            )
    if type(config["checkpoint"].get("best_weights_only", False)) is not bool:
        raise ValueError("checkpoint.best_weights_only must be boolean")
    integers = [
        ("seed", config["seed"], 0),
        ("data.max_chars", config["data"]["max_chars"], 0),
        ("evaluation.max_chars", config["evaluation"]["max_chars"], 0),
    ]
    for section, keys in {
        "data": ["context_length"],
        "model": ["hidden_dim", "heads", "layers"],
        "training": ["batch_size", "steps"],
        "evaluation": ["interval", "num_samples", "patience"],
        "logging": ["interval"],
        "checkpoint": ["interval"],
    }.items():
        integers.extend((f"{section}.{key}", config[section][key], 1) for key in keys)
    for name, value, minimum in integers:
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if config["seed"] >= 2**64:
        raise ValueError("seed must be less than 2**64")
    model = config["model"]
    if model["hidden_dim"] % model["heads"]:
        raise ValueError("model.hidden_dim must be divisible by model.heads")
    lr = config["training"]["learning_rate"]
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("training.learning_rate must be a finite positive number")
    hours = config["training"]["max_hours"]
    if type(hours) not in (int, float) or not math.isfinite(hours) or hours <= 0:
        raise ValueError("training.max_hours must be a finite positive number")
    if type(config["training"]["fixed_batch"]) is not bool:
        raise ValueError("training.fixed_batch must be true or false")
    data_path = config["data"]["path"]
    if not isinstance(data_path, str) or not data_path.strip():
        raise ValueError("data.path must be a nonempty string")
    data_path = Path(data_path).expanduser()
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path
    if not data_path.exists():
        raise ValueError(f"Data path does not exist: {data_path}")
    logging = config["logging"]
    if not isinstance(logging["log_dir"], str) or not logging["log_dir"].strip():
        raise ValueError("logging.log_dir must be a nonempty string")
    name = logging["run_name"]
    if not isinstance(name, str) or not name or any(
        not (char.isalnum() or char in "-_") for char in name
    ):
        raise ValueError("logging.run_name must contain only letters, numbers, '-' or '_'")
    log_dir = Path(logging["log_dir"]).expanduser()
    logging["log_dir"] = log_dir if log_dir.is_absolute() else PROJECT_ROOT / log_dir
    config["data"]["path"] = data_path
    return config


def main():
    parser = argparse.ArgumentParser(
        description="Train a small character language model"
    )
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs/minilm.yaml"
    )
    parser.add_argument("--resume", type=Path, help="Resume a trusted local last.pt or best.pt; steps is the total target")
    parser.add_argument("--init-from", type=Path, help="Continue pretraining on new data: keep weights/tokenizer; reset Adam, step and validation baseline")
    parser.add_argument("--steps", type=int, help="Total target step, including completed steps")
    parser.add_argument("--resume-learning-rate", type=float,
                        help="Override restored learning rate and save checkpoints in a NEW run")
    args = parser.parse_args()
    if args.init_from and args.resume:
        parser.error("--init-from and --resume are mutually exclusive")
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")
    if args.resume_learning_rate is not None:
        if not args.resume:
            parser.error("--resume-learning-rate requires --resume")
        if not math.isfinite(args.resume_learning_rate) or args.resume_learning_rate <= 0:
            parser.error("--resume-learning-rate must be finite and positive")
    try:
        config = load_config(args.config)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if args.steps is not None:
        config["training"]["steps"] = args.steps
    data = config["data"]
    model_config = config["model"]
    training = config["training"]
    evaluation = config["evaluation"]
    logging = config["logging"]

    started_at = time.monotonic()
    torch.manual_seed(config["seed"])
    torch.set_num_threads(1)
    source_state = CheckpointManager.load(args.resume or args.init_from) if (args.resume or args.init_from) else None
    tokenizer = CharTokenizer.from_state_dict(source_state["tokenizer"]) if source_state else None
    if source_state and (source_state["config"]["model"] != model_config or
                         source_state["config"]["data"]["context_length"] != data["context_length"]):
        parser.error("Checkpoint model dimensions/context must match the new configuration")
    if args.resume and source_state.get("optimizer") is None:
        parser.error("This checkpoint contains weights only; use --init-from, or resume last.pt")
    if args.resume and resume_signature(source_state["config"]) != resume_signature(config):
        parser.error("Resume requires unchanged settings except total steps/time; use --init-from for new data")
    digest = hashlib.sha256()
    characters = set()
    known = set(tokenizer.state_dict()["characters"]) if tokenizer else set()
    unknown_count = total_chars = document_count = 0
    for text in iter_texts(data["path"], "train", data["max_chars"], data["context_length"]):
        encoded = text.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        total_chars += len(text)
        document_count += 1
        if tokenizer:
            unknown_count += sum(char not in known for char in text)
        else:
            characters.update(text)
    if not document_count:
        parser.error("No usable training documents")
    data_hash = digest.hexdigest()
    if tokenizer is None:
        tokenizer = CharTokenizer("".join(sorted(characters)))
    else:
        print(f"Frozen tokenizer: unknown characters={unknown_count}/{total_chars} ({unknown_count/total_chars:.4%})", flush=True)
    state = source_state if args.resume else None
    start_step = 0
    best_val_loss = float("inf")
    bad_evaluations = 0
    if state is not None:
        if state["data_hash"] != data_hash:
            parser.error("Training text changed since the checkpoint")
        start_step = state["step"]
        if training["steps"] <= start_step:
            parser.error("training.steps must exceed the saved step")
        best_val_loss = state["best_val_loss"]
        bad_evaluations = state.get("bad_evaluations", 0)
    factory = DataLoaderFactory(
        corpus_path=data["path"],
        tokenizer=tokenizer,
        context_length=data["context_length"],
        batch_size=training["batch_size"],
    )
    try:
        loader = factory.train(
            max_chars=data["max_chars"],
            num_samples=training["steps"] * training["batch_size"],
            seed=config["seed"],
        )
        # Build once so every evaluation uses the same validation windows.
        val_loader = factory.eval(
            max_chars=evaluation["max_chars"],
            num_samples=evaluation["num_samples"],
            seed=config["seed"],
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(
        f"training books={document_count}, characters={total_chars}; device={device}"
    )

    model = MiniLM(
        tokenizer.vocab_size,
        data["context_length"],
        h_d=model_config["hidden_dim"],
        heads=model_config["heads"],
        layer=model_config["layers"],
    )
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
    if source_state is not None:
        model.load_state_dict(source_state["model"])
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        if args.resume_learning_rate is not None:
            for group in optimizer.param_groups:
                group["lr"] = args.resume_learning_rate
            training["learning_rate"] = args.resume_learning_rate
            logging["run_name"] += "-low-lr"
            # Establish a fresh baseline in the new experiment.
            bad_evaluations = 0
            print(f"Learning rate overridden to {args.resume_learning_rate}")
        if state["device_type"] != device.type:
            print("Resuming on a different device; numerical results may differ")
    if args.init_from:
        print(f"Continued pretraining from {args.init_from}; source step={source_state['step']}; new optimizer and step=0")
    # Model/optimizer have copied their state; do not retain a second checkpoint in RAM.
    source_state = None
    trainer = Trainer(model, optimizer, device)
    batches = iter(loader)
    fixed_batch = next(batches) if training["fixed_batch"] else None
    if state is not None:
        # Replay the seeded sampler to reach the next batch without re-training.
        if not training["fixed_batch"]:
            for _ in range(start_step):
                next(batches)
        CheckpointManager.restore_rng(state, device)
        print(f"Resuming after step {start_step}")
    print(
        f"vocab={tokenizer.vocab_size}, train windows={len(loader.dataset)}, val windows={len(val_loader.dataset)}, fixed_batch={training['fixed_batch']}"
    )

    state = None
    # Reserve space for last.pt, best.pt, and an atomic replacement plus headroom.
    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    factor = 7 if config["checkpoint"].get("best_weights_only", False) else 9
    logging["log_dir"].mkdir(parents=True, exist_ok=True)
    required_space = factor * weight_bytes + 512 * 1024**2
    if args.resume and args.resume_learning_rate is None:
        # Existing best/last already occupy disk; only reserve incremental peak.
        existing_dir = args.resume.resolve().parent
        required_space -= sum((existing_dir / name).stat().st_size
                              for name in ("best.pt", "last.pt") if (existing_dir / name).exists())
        required_space = max(required_space, 3 * weight_bytes + 128 * 1024**2)
    if shutil.disk_usage(logging["log_dir"]).free < required_space:
        parser.error(f"Insufficient checkpoint space: need about {required_space/1e9:.2f} GB free")
    logger = TensorBoardLogger(logging["log_dir"], logging["run_name"], config)
    print(f"TensorBoard run: {logger.log_dir}")
    if args.init_from:
        (logger.log_dir / "initialization.json").write_text(json.dumps({"checkpoint": str(args.init_from.resolve()), "optimizer_reset": True}))

    checkpoint_dir = (args.resume.resolve().parent if args.resume and args.resume_learning_rate is None
                      else logger.log_dir / "checkpoints")
    checkpoints = CheckpointManager(checkpoint_dir)
    print(f"Checkpoints: {checkpoint_dir}")

    def save_checkpoint(name, step):
        checkpoints.save(name, model=model, optimizer=optimizer, tokenizer=tokenizer,
                         config=config, step=step, best_val_loss=best_val_loss,
                         data_hash=data_hash, device=device, bad_evaluations=bad_evaluations,
                         weights_only=(name == "best.pt" and config["checkpoint"].get("best_weights_only", False)))

    def report_validation(step):
        nonlocal best_val_loss, bad_evaluations
        val_loss = trainer.evaluate(val_loader)
        try:
            perplexity = math.exp(val_loss)
        except OverflowError:
            perplexity = float("inf")
        logger.log({"val/loss": val_loss, "val/perplexity": perplexity}, step)
        if math.isfinite(val_loss) and val_loss < best_val_loss:
            best_val_loss = val_loss
            bad_evaluations = 0
            save_checkpoint("best.pt", step)
        else:
            bad_evaluations += 1
        print(
            f"step {step:3d} | val loss {val_loss:.4f} | val perplexity {perplexity:.2f}"
        )

    try:
        if not args.resume or args.resume_learning_rate is not None:
            if args.resume_learning_rate is not None:
                best_val_loss = float("inf")
            report_validation(start_step)
            save_checkpoint("last.pt", start_step)
        for step in range(start_step + 1, training["steps"] + 1):
            if fixed_batch is not None:
                x, y = fixed_batch
            else:
                try:
                    x, y = next(batches)
                except StopIteration:
                    batches = iter(loader)
                    x, y = next(batches)
            loss = trainer.train_step(x, y)
            if step == 1 or step % logging["interval"] == 0 or step == training["steps"]:
                logger.log({"train/loss": loss, "train/learning_rate": optimizer.param_groups[0]["lr"]}, step)
                print(f"step {step:3d} | train loss {loss:.4f}")
            time_limit = time.monotonic() - started_at >= training["max_hours"] * 3600
            evaluated = step % evaluation["interval"] == 0 or step == training["steps"] or time_limit
            if evaluated:
                report_validation(step)
            early_stop = bad_evaluations >= evaluation["patience"]
            if step % config["checkpoint"]["interval"] == 0 or step == training["steps"] or time_limit or early_stop:
                save_checkpoint("last.pt", step)
            if time_limit or early_stop:
                reason = "wall-clock budget reached" if time_limit else "validation loss stopped improving"
                print(f"Stopping at step {step}: {reason}; last.pt saved")
                break
    except KeyboardInterrupt:
        print(f"Interrupted. Resume from the last completed checkpoint in {checkpoint_dir}")
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    main()
