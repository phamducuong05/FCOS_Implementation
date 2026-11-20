import json
import math
import os
import tempfile
from pathlib import Path


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.001):
        if isinstance(patience, bool) or not isinstance(patience, int) or patience < 0:
            raise ValueError("EARLY_STOPPING_PATIENCE must be a nonnegative integer")
        if isinstance(min_delta, bool) or not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("EARLY_STOPPING_MIN_DELTA must be finite and nonnegative")
        self.patience = patience
        self.min_delta = float(min_delta)
        self.best_score = None
        self.bad_validations = 0

    @property
    def should_stop(self):
        return self.patience > 0 and self.bad_validations >= self.patience

    def update(self, score):
        # Undefined COCO AP (-1) and invalid results do not consume patience.
        if self.patience == 0 or not math.isfinite(score) or not 0 <= score <= 1:
            return
        if self.best_score is None or score > self.best_score + self.min_delta:
            self.best_score = score
            self.bad_validations = 0
        else:
            self.bad_validations += 1

    def state_dict(self):
        return {"best_score": self.best_score, "bad_validations": self.bad_validations,
                "patience": self.patience, "min_delta": self.min_delta}

    def load_state_dict(self, state):
        # Restore progress; the current config controls patience/min_delta.
        score = state["best_score"]
        count = state["bad_validations"]
        if score is not None and (not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError("invalid early-stopping best_score")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("invalid early-stopping bad_validations")
        self.best_score = score
        self.bad_validations = count
        if (state.get("patience") != self.patience
                or state.get("min_delta") != self.min_delta):
            # A changed stopping rule starts a fresh patience window.
            self.best_score = None
            self.bad_validations = 0


class TrainingHistory:
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else None
        self.records = []

    def prepare(self, global_step, validation_pending=False):
        self.records = []
        if self.path is None:
            return
        if global_step > 0 and self.path.is_file():
            lines = self.path.read_text(encoding="utf-8").splitlines()
            for index, line in enumerate(lines):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    # An interrupted append may leave only the last line incomplete.
                    if index == len(lines) - 1:
                        break
                    raise
                if row["global_step"] > global_step:
                    continue
                if (validation_pending and row["event"] == "validation"
                        and row["global_step"] == global_step):
                    continue
                self.records.append(row)
        # Remove records ahead of the resumed checkpoint before appending.
        # A fresh run (step 0) starts a new history in this output directory.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                             delete=False) as file:
                temporary = Path(file.name)
                for row in self.records:
                    file.write(json.dumps(row, allow_nan=False) + "\n")
            os.replace(temporary, self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def append(self, event, global_step, **values):
        row = {"event": event, "global_step": global_step, **values}
        # Repeated train() calls at an already recorded step must not duplicate it.
        if any(record["event"] == event and record["global_step"] == global_step
               for record in reversed(self.records)):
            return
        serialized = json.dumps(row, allow_nan=False)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as file:
                file.write(serialized + "\n")
        self.records.append(row)


def plot_loss_history(path, output_path=None, smoothing_window=5):
    import matplotlib.pyplot as plt

    if (isinstance(smoothing_window, bool) or not isinstance(smoothing_window, int)
            or smoothing_window <= 0):
        raise ValueError("smoothing_window must be a positive integer")
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    rows = sorted((row for row in rows if row["event"] == "train"),
                  key=lambda row: row["global_step"])
    if not rows:
        raise ValueError("history contains no training loss records")
    steps = [row["global_step"] for row in rows]
    figure, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for axis, name in zip(axes.flat, ("classification", "regression", "centerness", "total")):
        values = [row["losses"][name] for row in rows]
        # Smooth recorded samples only; preserve the raw batch-loss curve.
        smoothed = [sum(values[max(0, i - smoothing_window + 1):i + 1])
                    / min(i + 1, smoothing_window) for i in range(len(values))]
        axis.plot(steps, values, alpha=0.35, label="Batch loss")
        axis.plot(steps, smoothed, label=f"Mean of last {smoothing_window} records")
        axis.set_title(name.capitalize())
        axis.set_xlabel("Global iteration")
        axis.set_ylabel("Loss")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=150)
    return figure
