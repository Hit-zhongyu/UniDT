# UniDT

Complete model training and inference code, supporting DTI classification, DTA affinity point prediction, and DTI uncertainty. DTA does not produce uncertainty outputs.

## Directory Structure

```text
UniDT/
├── models/       # UniDTModel, shared backbone, joint task heads, evidence strength module
├── data/         # Feature loading, batching, structure dropout, input table preparation
├── training/     # Joint training, uncertainty training, losses, learning rate schedules, and essential training metrics
├── inference/    # Single-PT inference and full checkpoint export
├── utils/        # Configuration, checkpoint I/O, random seeds, and numerical utilities
├── configs/      # Configurations for joint training and uncertainty training
├── scripts/      # Unified command entry point and training job submission script
├── checkpoints/  # UniDT.pt: unified full checkpoint
├── environment.yaml       # Conda environment configuration
├── requirements-lock.txt  # Pinned Python dependency versions of the current runtime environment
├── THIRD_PARTY_NOTICES.md # Licenses of third-party code
└── pyproject.toml
```

The unified checkpoint is located at `checkpoints/UniDT.pt` and covers DTI, DTA point prediction, and DTI uncertainty. Data and features are provided externally; replace the example data paths in `configs/` with your actual paths. Run the following commands from this directory.

## Training

### Joint training with structure dropout

```bash
python -m scripts.run train-joint --config configs/joint.yaml --num-workers 2
```

DTI and DTA are trained together from random initialization. In every batch, each sample independently has its protein and ligand structures dropped with probability 0.5 (`training.structure_dropout`): samples without structures contribute to the DTI evidential classification loss, and samples with structures contribute to the DTA MSE loss. The two losses are summed with equal weights. Validation is computed during training only to save the best checkpoint and adjust the learning rate; after training, other datasets are processed through the inference entry point, and no additional evaluation sets are run automatically. Checkpoints and logs are written to `experiment.output_dir` in the configuration.

### Uncertainty training

```bash
python -m scripts.run train-uncertainty --config configs/uncertainty.yaml \
  --checkpoint checkpoints/UniDT.pt --output-dir outputs/uncertainty_run \
  --train-table /path/to/train.tsv --valid-table /path/to/valid.tsv --num-workers 2

# Export the trained uncertainty module into a single full inference PT
python -m scripts.run merge --base checkpoints/UniDT.pt \
  --uncertainty outputs/uncertainty_run/best_uncertainty.pt \
  --output outputs/UniDT.pt
```

Uncertainty training freezes the trained model, loading only its `base.*` parameters, and trains only the DTI evidence strength module, which starts from an identity initialization. Defaults: 200 epochs, initial lr = 1e-3, halved when the validation metric has not improved for 25 consecutive epochs, minimum lr = 1e-5. The SHA-256 of the input checkpoint is pinned in `configs/uncertainty.yaml`; moving the same file keeps the hash unchanged, but when using different weights, update `base_checkpoint_sha256`.

## Inference

```bash
# DTI: interaction probability, predicted label, and uncertainty
python -m scripts.run predict --task dti --checkpoint checkpoints/UniDT.pt \
  --config configs/joint.yaml --table /path/to/input.tsv \
  --output outputs/dti.tsv --device cuda

# DTA: affinity point prediction
python -m scripts.run predict --task dta --checkpoint checkpoints/UniDT.pt \
  --config configs/joint.yaml --table /path/to/input.tsv \
  --output outputs/dta.tsv --device cuda
```

DTI automatically disables structural inputs and outputs class probabilities, predicted labels, and uncertainty. DTA requires both protein and ligand structures and outputs affinity point predictions. Both modes use the same full PT.

Python API:

```python
import torch
from utils.checkpoints import load_model

model = load_model("checkpoints/UniDT.pt", device="cuda")
with torch.inference_mode():
    output = model(batch)

probability = output["dti_probabilities"]
uncertainty = output["dti_uncertainty"]
affinity = output["dta_prediction"]
```

Create `batch` with `data.routing.JointCollator("dti")` or `JointCollator("dta")`, then move it to the same device with `data.embeddings.move_batch_to_device`.

## Inputs and Runtime Environment

Training and inference use the prepared TSV tables: `pair_id`, `protein_id`, `molecule_id`, `p_affinity`, plus protein/molecule feature file paths and shape fields; structure indices are specified in the joint configuration. `data.prepare_joint` provides tools for preparing input tables and structure indices, and does not re-extract pretrained features.

The environment configuration matches the environment currently used for training and inference: Linux x86_64, Python 3.10.21, PyTorch 2.10.0+cu128, PyG 2.8.0.post1, torch-scatter 2.1.2+pt210cu128, torch-sparse 0.6.18+pt210cu128. `requirements-lock.txt` pins the versions of the relevant Python packages and their runtime dependencies; it does not include other experiment or feature extraction tools.

Create the environment from the `UniDT/` directory:

```bash
conda env create -f environment.yaml
conda activate UniDT
python -m pip install -e . --no-deps --no-build-isolation
```

After installation, the `unidt` command can be used in place of `python -m scripts.run` with the same arguments. If you already have a Python 3.10.21 environment, you can also run `python -m pip install -r requirements-lock.txt` directly.

The lock file uses the [official PyTorch CUDA 12.8 index](https://download.pytorch.org/whl/cu128/torch/) and the [official PyG wheel index for the matching version](https://data.pyg.org/whl/torch-2.10.0%2Bcu128.html) to install extensions compatible with the current PyTorch/CUDA. Installation requires network access; this directory provides the environment configuration only and does not include a copy of the installed Conda environment directory or offline installation packages. GPU training and inference also require a working NVIDIA driver on the machine.

Dependency versions and constraints have been checked against the existing runtime environment; a fresh reinstall has not been tested. Run training on GPU compute nodes; the example script for this cluster is `scripts/pbs/train.pbs`, and the project directory and Python interpreter should be specified at submission time.
