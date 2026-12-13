"""Local TensorBoard metrics for one training run."""

from datetime import datetime
import json
from pathlib import Path
from uuid import uuid4

from torch.utils.tensorboard import SummaryWriter


class TensorBoardLogger:
    def __init__(self, log_dir: Path, run_name: str, config: dict):
        suffix = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
        self.log_dir = Path(log_dir) / f"{run_name}-{suffix}"
        self.log_dir.mkdir(parents=True, exist_ok=False)
        # Keep the resolved configuration beside the metrics for reproducibility.
        config_json = json.dumps(config, ensure_ascii=False, indent=2, default=str)
        (self.log_dir / "config.json").write_text(config_json, encoding="utf-8")
        self.writer = SummaryWriter(log_dir=str(self.log_dir), flush_secs=10)
        self.writer.add_text("run/config", f"```json\n{config_json}\n```", 0)

    def log(self, metrics: dict[str, float], step: int):
        for name, value in metrics.items():
            self.writer.add_scalar(name, value, global_step=step)

    def close(self):
        self.writer.close()
