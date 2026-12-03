# Gravitational-wave transient classification
### Comparing STFT and Q-transform inputs for a four-class CNN

PHYS 575 — Selected Topics in Applications of Physics, University of Washington, Autumn 2026.

**Team:** Daniel Fredin, Glen “Bubba” Chung, and Tyler Grabarczyk.

## Project overview

We compare the short-time Fourier transform (STFT) and Q-transform as input representations for the same compact two-channel convolutional neural network. The task is to classify one-second gravitational-wave detector strain clips as background, binary black hole (BBH), core-collapse supernova (CCSN), or glitch.

The course-provided `GW2_Andy.h5` contains 8,192 observations (2,048 per class), each with shape `(2, 4096)` and sampling rate 4096 Hz. Both representations use the same stratified 70/15/15 split (5,734 train, 1,229 validation, 1,229 test), 40–1024 Hz band, 256 × 256 images per channel, CNN architecture (40,372 trainable parameters), and training protocol. Feature clipping and standardization are fitted only on training data; the best model for each representation is selected by validation loss. No additional whitening is applied.

## Repository contents

```text
GW2_CBC/
├── GW2_CBC_Final_Report.ipynb   # Integrated final report with saved outputs
├── README.md
├── requirements.txt
└── .gitignore
```

The final notebook contains the complete integrated scientific report and codebase. It follows the course report template:

- Part I — Strategic Planning: understanding the data; understanding the task and initial plan.
- Part II — Codebase: prepare data; model setup; train and evaluate.
- Part III — Results & Conclusions: discussion, references, and team contributions.

The integrated notebook was executed end to end on the complete GW2 dataset: both feature caches were regenerated and both CNNs retrained, reproducing the earlier classification metrics. This editorial/code-reporting revision preserves the experimental configuration and legacy cache/checkpoint IDs. Saved numeric outputs and unchanged figures come from the verified run; revised figures, checksum and automatic summary must be populated by running the notebook locally. The reference results below are from the executed HTML, not a new training run.

## Verified full-data results

| Metric | Majority-class dummy | STFT CNN | Q-transform CNN |
|---|---:|---:|---:|
| Held-out test accuracy | 24.98% | **87.88%** | 86.33% |
| Macro F1 | 0.0999 | **0.8804** | 0.8639 |
| Background recall | — | 87.7% | 85.4% |
| BBH recall | — | 93.8% | **97.4%** |
| CCSN recall | — | **85.0%** | 78.5% |
| Glitch recall | — | 85.0% | 84.0% |
| Feature conversion | — | 5.377 min | 10.805 min |
| Model training | — | 13.204 min | 13.671 min |

The dummy metrics were evaluated on the same held-out test split. STFT performed better overall and converted data faster in the verified integrated run, while Q-transform recovered more BBH observations. The paired bootstrap 95% interval for the Q-transform-minus-STFT accuracy difference was −3.17 to 0.00 percentage points, so the difference should not be interpreted as a decisive general advantage. Timings are specific to the GTX 1650 hardware and original software. The absence of event/template IDs limits conclusions about genuinely independent signals. The bootstrap assumes independent test records and does not capture training-seed variation. The results compare these specific transform configurations, not the inherent superiority of one transform. The 40–1024 Hz band excludes higher-frequency information; its optimality has not been established.

## Setup and execution

### 1. Clone the repository

```bash
git clone https://github.com/dfredin/GW2_CBC.git
cd GW2_CBC
```

Repository access is required if private.

### 2. Select a Python environment

If the existing `phys575` environment is working, use it rather than replacing it:

```bash
conda activate phys575
python -m pip install -r requirements.txt
```

For a new environment:

```bash
conda create -n phys575 python=3.10 -y
conda activate phys575
python -m pip install -r requirements.txt
python -m ipykernel install --user --name phys575 --display-name "phys575"
```

The verified integrated run used Python 3.10.22, PyTorch 2.3.0+cu121, GWpy 3.0.14, and an NVIDIA GeForce GTX 1650. The requirements file is a compatible dependency specification, not an exact freeze of the original environment. A CUDA-enabled PyTorch build is recommended for full training; see [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/) for the appropriate build for your system. For example, the original CUDA 12.1 PyTorch build can be installed with:

```bash
python -m pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121
```

The notebook automatically selects CUDA when available and otherwise runs on CPU. GPU training is recommended. In VS Code, install the Python and Jupyter extensions and select the `phys575` kernel; alternatively launch Jupyter with `jupyter lab`.

### 3. Obtain the dataset

Download `GW2_Andy.h5` from the PHYS 575 course materials. The dataset is not included in Git (approximately 256 MiB). Place it in the local `data/` directory:

```text
GW2_CBC/data/GW2_Andy.h5
```

The notebook also checks the repository root and the parent `data/` directory. Alternatively, set an absolute path before launching VS Code/Jupyter:

```bash
export GW2_DATA_PATH="/path/to/GW2_Andy.h5"
```

PowerShell equivalent:

```powershell
$env:GW2_DATA_PATH = "C:\path\to\GW2_Andy.h5"
```

### 4. Run the final notebook

Open `GW2_CBC_Final_Report.ipynb` from the repository root and choose **Restart Kernel & Run All**. Default settings in the setup cell reproduce the full-data comparison:

- `QUICK_TEST = False`: full dataset; set `True` only for a small pipeline smoke test (not reportable).
- `REUSE_TRAINED_MODELS = True`: reuse checkpoints only when the matching configuration and dataset identifier exist; otherwise train from scratch. Set `False` to force retraining.
- `SAVE_FIGURES = True`: export plots locally as well as displaying them inline.

The two float16 feature caches require approximately 4 GiB total; allow additional disk space for the raw file, figures, checkpoints and temporary files. Set `GW2_CACHE_DIR` to a writable local directory with sufficient storage if needed. The cache manifest supports resuming a partial conversion. The original run took approximately 16.182 minutes for combined feature conversion and 26.875 minutes for combined training, excluding other overhead; actual runtime varies. A different dataset modification time may produce different cache/checkpoint IDs; software differences may affect numerical results. The new checksum is recorded separately from the existing legacy ID. Legacy caches without a stored checksum can still be reused based on the original ID; the checksum is enforced for newly generated caches and checkpoints. Changing newly centralized model/preprocessing settings changes the checkpoint ID; unchanged defaults retain the legacy ID. Existing checkpoints must remain in `outputs/results/`. Do not delete caches or checkpoints just to refresh figures.

## Generated local files (not tracked)

```text
data/                         # course dataset
cache/                        # resumable STFT/Q-transform .npy arrays and manifests
outputs/results/             # model checkpoints, metrics CSVs, manifest, figures
outputs/smoke_test/           # separate outputs when QUICK_TEST=True
```

The report saves both per-class CSV files, a CNN comparison CSV, `comparison_with_baseline.csv`, training histories, `final_summary.csv`, and `experiment_manifest.json`. The manifest records dataset identifiers (including a SHA-256 content checksum), split indices, transform and training settings, scalers, metrics, confusion matrices, timing, and software versions. If rerunning the full experiment produces different results, update the notebook's written discussion and this README before submitting. Do not report smoke-test outputs as final results.

## References

- `GW2_Andy.h5`, Andy, PHYS 575 course-provided dataset and accompanying course presentation.
- [PHYS 575 Lab 8 instructions](https://canvas.uw.edu/files/106242897/download?download_frd=1)
- Chatterji et al. (2004), [Multiresolution techniques for the detection of gravitational-wave bursts](https://doi.org/10.1088/0264-9381/21/20/024).
- Zevin et al. (2017), [Gravity Spy: integrating advanced LIGO detector characterization, machine learning, and citizen science](https://doi.org/10.1088/1361-6382/aa5cea) (scientific context, not the course dataset source).
- [GWpy TimeSeries and Q-transform](https://gwpy.readthedocs.io/en/stable/reference/gwpy.timeseries.TimeSeries/)
- [SciPy STFT](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.stft.html)
- [PyTorch](https://pytorch.org/docs/stable/index.html)
- [scikit-learn evaluation metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [h5py](https://docs.h5py.org/)
