# FCOS from scratch with PyTorch

This project implements the **FCOS object detection pipeline** from scratch to make its components easier to study: a ResNet-50 backbone, FPN, prediction head, feature-map point assignment, losses, box decoding, NMS, training, and evaluation. ResNet-50 is implemented in this repository; for a new training run, the notebook can initialize the backbone with pretrained ImageNet weights. The current training dataset is **Pascal VOC 2007 + 2012**, with 20 object classes.

The Kaggle notebook contains the code needed for training. The local app uses weights downloaded after training. Boxes shown by the app are **model predictions**, not ground-truth annotations.

## Set up a local environment

Download or clone this repository and open a terminal in its root directory, where `requirements.txt` is located. Choose **one** of the following options. The examples use Python 3.12.

### Option 1: Conda

```bash
conda create -n fcos python=3.12 pip -y
conda activate fcos
python -m pip install -r requirements.txt
```

### Option 2: uv

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
```

`uv` creates a `.venv` directory in the repository. To run Python commands in a terminal, activate it:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux/macOS
source .venv/bin/activate
```

These commands follow the [Conda](https://docs.conda.io/projects/conda/en/stable/commands/create.html) and [uv](https://docs.astral.sh/uv/pip/environments/) documentation. Both options install packages from the single `requirements.txt` file; uv [supports installing from requirements files](https://docs.astral.sh/uv/pip/packages/). If you train locally on a GPU, select the PyTorch build that matches your CUDA setup using the [official PyTorch instructions](https://pytorch.org/get-started/locally/).

## Train on Kaggle

1. Open the [FCOS VOC0712 notebook](notebooks/fcos_voc0712_kaggle.ipynb) on Kaggle. It embeds the repository code, so you do not need to clone the repository into the Kaggle session.
2. Use **Add Input** to attach the public [Pascal VOC0712 (2007 + 2012) dataset](https://www.kaggle.com/datasets/bardiaardakanian/voc0712). In **Settings → Accelerator**, select a GPU. See the [Kaggle Notebooks documentation](https://www.kaggle.com/docs/notebooks) for these controls.
3. In the **notebook settings** cell, set at least:

   ```python
   RUN_TRAINING = True
   config.MAX_ITERATIONS = 10000  # Total target iterations; adjust to your GPU budget.
   config.TRAIN_BATCH_SIZE = 2    # Reduce to 1 if GPU memory is insufficient.
   config.AMP_ENABLED = True
   VOC_ROOT_OVERRIDE = None       # Automatically locate the attached dataset.
   ```

   If the notebook cannot find the data, set `VOC_ROOT_OVERRIDE` to the directory containing both `VOC2007` and `VOC2012`, for example `/kaggle/input/voc0712/VOC_dataset/VOCdevkit`. Check the actual path in Kaggle's **Input** panel.
4. Select **Run All**. The first cell installs `pycocotools` only if it is missing. Do not reinstall the full `requirements.txt` in the Kaggle session, because that could replace Kaggle's working PyTorch/CUDA build.

The notebook combines the VOC2007 and VOC2012 `trainval` splits and holds out 10% for validation. It keeps `VOC2007 test` for final evaluation. By default, it logs losses every 50 iterations, saves a checkpoint every 1,000 iterations, and validates every 1,000 iterations. `config.MAX_ITERATIONS` is the **total number of optimizer updates from the start**, not an additional number of updates after resuming.

Outputs are saved under `/kaggle/working/fcos_voc0712_run/`:

| File | Purpose |
| --- | --- |
| `checkpoints/last_checkpoint.pth` | Resume training with model, optimizer, training step, and sampler state. |
| `checkpoints/best_weights.pth` | Weights with the best validation mAP; recommended for inference. |
| `checkpoints/final_weights.pth` | Weights from the final training step. |
| `training_history.jsonl`, `loss_curves.png` | Loss history and plot. |
| `training_timing.json` | Average time for the first 50 iterations. |

To **resume** in a new Kaggle session, attach the previous checkpoint through **Add Input**, set `RESUME_CHECKPOINT` to its `last_checkpoint.pth` path, and set `config.MAX_ITERATIONS` above the saved step. Keep the same batch size, train/validation split, optimizer, and scheduler settings. To preserve the best weights and the loss plot across sessions, also attach `best_weights.pth` in the same directory as the checkpoint and `training_history.jsonl` in the parent directory of that checkpoint directory. The notebook looks for and copies those files.

## Run the image detection app

A [FCOS weight file trained for 15,000 iterations on Kaggle](https://drive.google.com/drive/u/0/folders/1Ijjab6SuW5mRrE8s0W9TUbvGhAYbBG1y) is available for this Pascal VOC 2007 + 2012 model.

1. Download the `.pth` weight file from the linked folder or use one from your own Kaggle output. Place it in `checkpoints/`. By default, [app.py](app.py) loads `checkpoints/last_checkpoint.pth`; if your file has a different name, change the `WEIGHTS_PATH` constant near the top of `app.py` to match. The app accepts both resume checkpoints and plain weight files.
2. On Windows, double-click [run_app.bat](run_app.bat). If you created the environment with uv, the launcher uses the repository's `.venv`. With Conda, open Anaconda Prompt, run `conda activate fcos`, then run `python app.py`. On Linux/macOS, activate the environment and run `python app.py`.
3. The app opens in your local browser. Upload an image, adjust the score threshold if needed, and click the orange detection button. The result shows predicted boxes, VOC class names, and scores, with the number of boxes below the image. The [Gradio Image component](https://www.gradio.app/docs/gradio/image) handles image upload and display.

The screenshot below shows the interface after running `python app.py` and detecting a cat:

![FCOS image detection app showing an uploaded cat image and its predicted bounding box](docs/images/app_interface.png)

The app uses CUDA when a GPU is available and otherwise runs on CPU. `.pth` files placed in `checkpoints/` are excluded from Git.
