import ast
import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "fcos_voc0712_kaggle.ipynb"


class KaggleNotebookTests(unittest.TestCase):
    def setUp(self):
        self.notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def execute_source_cells(self):
        namespace = {"__name__": "__main__"}
        for cell in self.notebook["cells"]:
            if "repo-source" in cell.get("metadata", {}).get("tags", []):
                exec(compile("".join(cell["source"]), str(NOTEBOOK), "exec"), namespace)
        return namespace

    def test_notebook_contains_current_repository_definitions(self):
        snapshot = self.notebook["metadata"]["fcos_source_snapshot"]["files"]
        for name in ("data/sampler.py", "post_process.py", "metrics.py", "evaluate.py", "checkpoint.py", "trainer.py"):
            self.assertIn(name, snapshot)
        for name, digest in snapshot.items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest(), digest, name)
        for cell in self.notebook["cells"]:
            metadata = cell.get("metadata", {})
            if "repo-source" not in metadata.get("tags", []):
                continue
            source = ROOT / metadata["source_file"]
            part = metadata["source_part"]
            definitions = {node.name: node for node in ast.parse(source.read_text(encoding="utf-8")).body
                           if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
            if part in definitions:
                actual = ast.parse("".join(cell["source"])).body[0]
                self.assertEqual(ast.dump(actual), ast.dump(definitions[part]), f"{source.name}:{part}")

    def test_every_code_cell_compiles_without_notebook_magic(self):
        for index, cell in enumerate(self.notebook["cells"]):
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"notebook-cell-{index}", "exec")
                self.assertEqual(cell.get("outputs", []), [])
                self.assertIsNone(cell.get("execution_count"))

    def test_notebook_training_cell_runs_validation_and_resumes_saved_order(self):
        from test_voc import make_voc_fixture
        namespace = self.execute_source_cells()
        settings = namespace["config"]
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(StringIO()):
            root = make_voc_fixture(temporary)
            settings.VOC_ROOT = root
            settings.VOC_VAL_FRACTION = .25
            settings.RESIZE_SIZES = (64,)
            settings.RESIZE_MAX_SIZE = 96
            settings.VAL_RESIZE_SIZE = 64
            settings.VAL_RESIZE_MAX_SIZE = 96
            settings.GRAD_ACCUM_STEPS = 1
            settings.CHECKPOINT_DIR = root / "output" / "checkpoints"
            settings.TRAIN_TIMING_FILE = None
            settings.TRAIN_HISTORY_FILE = root / "output" / "training_history.jsonl"
            settings.MAX_ITERATIONS = 1
            settings.TRAIN_LOG_INTERVAL = 0
            settings.TRAIN_BATCH_SIZE = settings.VAL_BATCH_SIZE = 2
            train_dataset = namespace["VOCDataset"](root, "train")
            val_dataset = namespace["VOCDataset"](root, "val", augmentation=False)
            namespace.update(
                train_dataset=train_dataset, val_dataset=val_dataset,
                RUN_TRAINING=True, PRETRAINED_BACKBONE=False, RESUME_CHECKPOINT=None,
                DEVICE=torch.device("cpu"), OUTPUT_DIR=root / "output", display=lambda value: None,
            )
            import pandas as pd
            import matplotlib
            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as plt
            namespace["pd"] = pd
            namespace["plt"] = plt
            namespace["LOSS_SMOOTHING_WINDOW"] = 5
            run_cell = next(cell for cell in self.notebook["cells"]
                            if "training-run" in cell.get("metadata", {}).get("tags", []))
            exec("".join(run_cell["source"]), namespace)
            trainer = namespace["trainer"]
            self.assertEqual(trainer.global_step, 1)
            self.assertEqual(trainer.model.head.cls_logits.out_channels, 20)
            self.assertEqual(len(trainer.validation_history), 1)
            saved = settings.CHECKPOINT_DIR / "last_checkpoint.pth"
            payload = torch.load(saved, weights_only=True)
            self.assertEqual(payload["data_state"]["next_batch"], 1)
            for name in ("best_weights.pth", "final_weights.pth"):
                self.assertTrue((settings.CHECKPOINT_DIR / name).is_file())
            self.assertTrue((root / "output" / "loss_curves.png").is_file())
            self.assertTrue(settings.TRAIN_HISTORY_FILE.is_file())
            del trainer
            settings.MAX_ITERATIONS = 2
            namespace["RESUME_CHECKPOINT"] = saved
            exec("".join(run_cell["source"]), namespace)
            self.assertEqual(namespace["trainer"].global_step, 2)
            self.assertEqual(namespace["trainer"].batch_sampler.state_dict()["next_batch"], 2)
            history = [json.loads(line) for line in settings.TRAIN_HISTORY_FILE.read_text().splitlines()]
            self.assertEqual([row["global_step"] for row in history if row["event"] == "train"], [1, 2])
            namespace.update(RUN_EVALUATION=True, EVALUATION_SPLIT="test",
                             EVALUATION_WEIGHTS=settings.CHECKPOINT_DIR / "best_weights.pth")
            evaluation_cell = next(cell for cell in self.notebook["cells"]
                                   if "evaluation-run" in cell.get("metadata", {}).get("tags", []))
            exec("".join(evaluation_cell["source"]), namespace)
            self.assertIn("map_50", namespace["evaluation_results"])
            self.assertEqual(len(namespace["evaluation_results"]["per_class"]), 20)

    def test_all_notebook_cells_run_on_voc_fixture(self):
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        self.addCleanup(setattr, plt, "show", plt.show)
        from test_voc import make_voc_fixture
        namespace = {"__name__": "__main__"}
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(StringIO()):
            root = make_voc_fixture(temporary)
            for index, cell in enumerate(self.notebook["cells"]):
                if cell["cell_type"] != "code":
                    continue
                tags = cell.get("metadata", {}).get("tags", [])
                exec(compile("".join(cell["source"]), f"voc-notebook-cell-{index}", "exec"), namespace)
                if "setup" in tags:
                    namespace["DEVICE"] = torch.device("cpu")
                    plt.show = lambda: None
                if "notebook-settings" in tags:
                    settings = namespace["config"]
                    settings.VOC_ROOT = root
                    settings.VOC_VAL_FRACTION = .25
                    settings.TRAIN_AUGMENTATION = False
                    settings.RESIZE_SIZES = (64,)
                    settings.RESIZE_MAX_SIZE = 96
                    settings.VAL_RESIZE_SIZE = 64
                    settings.VAL_RESIZE_MAX_SIZE = 96
                    settings.GRAD_ACCUM_STEPS = 1
                    settings.MAX_ITERATIONS = 2
                    settings.TRAIN_LOG_INTERVAL = 0
                    settings.CHECKPOINT_DIR = root / "output" / "checkpoints"
                    settings.TRAIN_TIMING_FILE = None
                    settings.TRAIN_HISTORY_FILE = root / "output" / "training_history.jsonl"
                    namespace.update(VOC_ROOT_OVERRIDE=root, RUN_TRAINING=True,
                                     PRETRAINED_BACKBONE=False, RUN_EVALUATION=True,
                                     EVALUATION_SPLIT="test", OUTPUT_DIR=root / "output")
                for number in plt.get_fignums():
                    plt.figure(number).canvas.draw()
                plt.close("all")
            self.assertEqual(namespace["trainer"].global_step, 2)
            self.assertEqual(len(namespace["train_dataset"]), 6)
            self.assertEqual(len(namespace["val_dataset"]), 2)
            self.assertFalse(namespace["train_dataset"].augmentation)
            self.assertEqual(len(namespace["evaluation_results"]["per_class"]), 20)
            self.assertTrue((settings.CHECKPOINT_DIR / "last_checkpoint.pth").is_file())


if __name__ == "__main__":
    unittest.main()
