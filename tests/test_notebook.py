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
NOTEBOOK = ROOT / "notebooks" / "fcos_coco2017_kaggle.ipynb"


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
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), digest, name)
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
        namespace = self.execute_source_cells()
        self.assertIn("ResumableBatchSampler", namespace)
        self.assertIn("COCOMetrics", namespace)
        settings = namespace["config"]
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(StringIO()):
            root = Path(temporary)
            (root / "annotations").mkdir()
            for split, base_id in (("train", 100), ("val", 200)):
                images = []
                annotations = []
                (root / f"{split}2017").mkdir()
                for index in range(2):
                    name = f"{index}.png"
                    image_id = base_id + index
                    Image.new("RGB", (96, 64), "white").save(root / f"{split}2017" / name)
                    images.append({"id": image_id, "file_name": name, "width": 96, "height": 64})
                    annotations.append({"id": index + 1, "image_id": image_id, "category_id": 1,
                                        "bbox": [2, 2, 24, 24], "area": 576, "iscrowd": 0})
                categories = [{"id": category_id, "name": f"category_{category_id}", "supercategory": "object"}
                              for category_id in namespace["COCO_CATEGORY_IDS"]]
                payload = {"images": images, "annotations": annotations, "categories": categories}
                (root / "annotations" / f"instances_{split}2017.json").write_text(json.dumps(payload), encoding="utf-8")
            settings.COCO_ROOT = root
            settings.RESIZE_SIZES = (64,)
            settings.RESIZE_MAX_SIZE = 96
            settings.CHECKPOINT_DIR = root / "output" / "checkpoints"
            settings.TRAIN_TIMING_FILE = root / "output" / "training_timing.json"
            settings.MAX_ITERATIONS = 1
            settings.TRAIN_LOG_INTERVAL = 0
            settings.TRAIN_BATCH_SIZE = settings.VAL_BATCH_SIZE = 2
            train_dataset = namespace["COCODataset"](root, "train")
            val_dataset = namespace["COCODataset"](root, "val", augmentation=False)
            namespace.update(
                train_dataset=train_dataset, val_dataset=val_dataset,
                train_loader=namespace["build_dataloader"](train_dataset, resumable=True),
                val_loader=namespace["build_dataloader"](val_dataset),
                RUN_TRAINING=True, PRETRAINED_BACKBONE=False, RESUME_CHECKPOINT=None,
                DEVICE=torch.device("cpu"), OUTPUT_DIR=root / "output", display=lambda value: None,
            )
            import pandas as pd
            namespace["pd"] = pd
            run_cell = next(cell for cell in self.notebook["cells"]
                            if "training-run" in cell.get("metadata", {}).get("tags", []))
            exec("".join(run_cell["source"]), namespace)
            trainer = namespace["trainer"]
            self.assertEqual(trainer.global_step, 1)
            self.assertEqual(len(trainer.validation_history), 1)
            saved = settings.CHECKPOINT_DIR / "last_checkpoint.pth"
            payload = torch.load(saved, weights_only=True)
            self.assertEqual(payload["data_state"]["next_batch"], 1)
            for name in ("best_weights.pth", "final_weights.pth"):
                self.assertTrue((settings.CHECKPOINT_DIR / name).is_file())
            del trainer
            settings.MAX_ITERATIONS = 2
            namespace["RESUME_CHECKPOINT"] = saved
            exec("".join(run_cell["source"]), namespace)
            self.assertEqual(namespace["trainer"].global_step, 2)
            namespace.update(RUN_EVALUATION=True, EVALUATION_WEIGHTS=settings.CHECKPOINT_DIR / "best_weights.pth")
            evaluation_cell = next(cell for cell in self.notebook["cells"]
                                   if "evaluation-run" in cell.get("metadata", {}).get("tags", []))
            exec("".join(evaluation_cell["source"]), namespace)
            self.assertIn("map_50", namespace["evaluation_results"])
            self.assertEqual(len(namespace["evaluation_results"]["per_class"]), 80)


if __name__ == "__main__":
    unittest.main()
