# TMEDRP

We propose a deep learning framework called TMEDRP (Decoding Tumor-Intrinsic and Microenvironmental Signatures for Clinical Drug Response Prediction), which is designed to predict clinical drug responses by integrating tumor-intrinsic and microenvironmental signatures. 

The framework consists of a pre-training module to learn robust representations from multi-omics data, followed by a fine-tuning module tailored for accurate downstream drug response prediction.

## Quick Start

TMEDRP is implemented in Python and based on the open-source deep learning library **PyTorch 2.4.1**. To set up the environment, we recommend using `conda` or `pip`.

### 1. Environment Configuration

**Using Conda:**
```bash
# Create an environment from the provided yaml file
conda env create -f environment.yaml

# Activate the environment
conda activate environment
```

**Using Pip:**
If you prefer using pip, you can install the required dependencies directly via:
```bash
pip install -r requirements.txt
```

### 2. Running the Model

The pipeline is split into three main stages: pre-training, fine-tuning, and evaluation. 

#### 🔹🔹🔹 Phase 1: pre-training / Retraining
To start the model pre-training phase, open `main.py` and set `retrain_flag = True`. Then execute the script:
```bash
python main.py
```

#### 🔹🔹🔹 Phase 2: Fine-Tuning / Running
To switch to the fine-tuning and prediction phase, open `main.py` and set `retrain_flag = False`. Then execute the script:
```bash
python main.py
```



## Repository Structure

```text
├── utils/                  # Utility functions for data processing and evaluation
├── dataload.py             # Data loading and preprocessing pipeline
├── environment.yaml        # Conda environment configuration file
├── requirements.txt        # Pip dependencies list
├── train_params.json       # Hyper-parameters configuration file
├── models.py               # Model architecture definitions
├── pretraining.py          # Script for model pre-training
├── finetuning.py           # Script for downstream fine-tuning
└── main.py                 # Main entry script (Controls training/fine-tuning via retrain_flag)
```

## 📦 Dataset
Please ensure your gene expression data and drug response datasets are formatted properly before running the scripts. 
- **Google Drive / Direct Download**: [TMEDRPdata.zip](https://drive.google.com/file/d/18QEVwjuekks-_2JvsqXBrBzhOD68JPY5/view?usp=sharing)

### Correction to Hyperparameter Reporting

A typographical error was identified in the hyperparameter description of the published paper. The effective coefficient of the CORAL loss, **$\lambda_3$**, should be **5 rather than 10**, as reported in the manuscript. Specifically, `lam1` is set to `0.5` in `train_params.json`, and the CORAL loss is further multiplied by `10` in `finetuning.py`, resulting in an effective coefficient of **$10 \times 0.5 = 5$**.  **This correction does not affect the original experimental results or conclusions**. 

## Notes on Supplementary Material Updates
The TCGA clinical response annotations used in TMEDRP were inherited from the TransDRP benchmark, and the initial dataset statistics were carried over from the corresponding data summary.
During subsequent research, we revisited the underlying clinical response records and identified discrepancies in the previously reported sensitivity rates. We therefore recalculated the positive sample proportions directly from the clinical annotations and updated Table S1 accordingly.
**This correction concerns the reported dataset statistics only.** It does not involve changes to the original clinical response records or the TMEDRP model training and evaluation results.

Note for researchers reproducing TransDRP. During our initial review of the publicly available TransDRP implementation, we also noticed a potential issue in its clinical response binarization: Partial Response is mapped to 0.0 (resistant), rather than 1.0 (sensitive). This is inconsistent with the commonly adopted definition in which both Complete Response (CR) and Partial Response (PR) are considered sensitive. We recommend that researchers reproducing TransDRP carefully check the Binarize mapping in its data loader and change 'Partial Response': 0.0 to 'Partial Response': 1.0 when adopting the CR/PR-sensitive definition. We highlight this detail to help ensure consistent label definitions and reproducible comparisons.
