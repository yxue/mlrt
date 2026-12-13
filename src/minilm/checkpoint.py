"""Atomic checkpoints containing everything needed to resume a training run."""

import json
import os
from pathlib import Path
import random
import shutil
import tempfile

import torch


def plain_config(config):
    return json.loads(json.dumps(config, default=str))


def resume_signature(config):
    config = plain_config(config)
    return {
        "seed": config["seed"],
        "data": config["data"],
        "model": config["model"],
        "evaluation": config["evaluation"],
        "training": {
            k: v
            for k, v in config["training"].items()
            if k not in {"steps", "max_hours"}
        },
    }


class CheckpointManager:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        name,
        *,
        model,
        optimizer,
        tokenizer,
        config,
        step,
        best_val_loss,
        data_hash,
        device,
        bad_evaluations=0,
        weights_only=False,
    ):
        weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        needed = weight_bytes * (1 if weights_only else 3) + 128 * 1024**2
        if shutil.disk_usage(self.directory).free < needed:
            raise OSError(
                f"Not enough free space to atomically save {name}: need approximately {needed / 1e9:.2f} GB"
            )
        state = {
            "format_version": 1,
            "model": model.state_dict(),
            "optimizer": None if weights_only else optimizer.state_dict(),
            "weights_only": weights_only,
            "tokenizer": tokenizer.state_dict(),
            "config": plain_config(config),
            "step": step,
            "best_val_loss": best_val_loss,
            "data_hash": data_hash,
            "bad_evaluations": bad_evaluations,
            "torch_rng": torch.get_rng_state(),
            "python_rng": random.getstate(),
            "device_type": device.type,
            "torch_version": str(torch.__version__),
        }
        if device.type == "mps":
            state["mps_rng"] = torch.mps.get_rng_state()
        # Replace only after serialization completes; an interrupted write leaves
        # the previous checkpoint intact.
        fd, temporary = tempfile.mkstemp(
            prefix=".checkpoint-", suffix=".tmp", dir=self.directory
        )
        try:
            with os.fdopen(fd, "wb") as stream:
                torch.save(state, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.directory / name)
        finally:
            Path(temporary).unlink(missing_ok=True)

    @staticmethod
    def load(path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("format_version") != 1:
            raise ValueError("Unsupported checkpoint format")
        return state

    @staticmethod
    def restore_rng(state, device):
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        if device.type == "mps" and "mps_rng" in state:
            torch.mps.set_rng_state(state["mps_rng"])
