# Deep Learning-Based Intrusion Detection on NSL-KDD

**Author:** Cristopher Ramos-Cervantes (cramoscervantes@arizona.edu)

## Description

This project aims to implement a deep leraning-based intrusion detection system using the NSL-KDD Dataset.

A simple feedforward neural network is trained to classify network connections as either normal or attack traffic. I also use a logistic regression baseline for comparission.

## Requirements

- Python 3.x
- Python dependencies are located in `requirements.txt`

## Insturctions to install dependecies:

```bash
pip install -r requirements.txt
```

## Data that this project uses

The code expects to use the following KSL-KDD files:

- `KDDTest+.txt`
- `KDDTrain+.txt`

Files download from the following Github repository: https://github.com/HoaNP/NSL-KDD-DataSet

If these are being downloaded seperatly please put them into `data/raw/`

## Training

From the `final_project/` root:

```bash
python src/train.py
```

The following will happen:

- Load and preprocess the NSL-KDD data
- Train a logistic regression baseline, printing validation and test metrics
- Train the MLP model and print validation and test metrics
- Save MLP weights to `models/best_model.h5`

## Evaluation

From the `final_project/` root:

```bash
python src/evaluate.py
```

The following will happen:

- Reloads the data
- Load earlier `models/best_model.h5`
- Evaluate on the test set
- Print a classification report and AUC-ROC
- Save confusion matrixx and ROC curve figures to `results/figures/`
- Save metrics into `results/metrics/mlp_metrics.txt`

## Results

I evaluate both a logistic regression baseline and the proposed MLP on the NSL_KDD KDDTest+ split. 

### Overall Performance

On the valadation step both models perform strongly (KDDTrain+). 

- **Baseline Validation:**  
  - Accuracy ≈ 0.97  
  - AUC-ROC ≈ 0.996  
  - Precision/Recall/F1 for both normal and attack classes around 0.97  

- **MLP Validation:**  
  - Accuracy ≈ 0.995  
  - Minimal validation loss (~0.0135)  
  - Training and validation curves indicate limited overfitting at this stage.

On KDDTest+ set perfomace drops for both models, this is to be expected. In any case the MLP still outperforms the baseline overall:

- **Baseline Test:**  
  - Accuracy ≈ 0.75  
  - AUC-ROC ≈ 0.796  
  - Normal class | precision ≈ 0.65 / recall ≈ 0.93 / F1 ≈ 0.76  
  - Attack class | precision ≈ 0.92 / recall ≈ 0.62 / F1 ≈ 0.74  

- **MLP Test:**  
  - Accuracy ≈ 0.78  
  - AUC-ROC ≈ 0.919  
  - Normal class | precision ≈ 0.68 / recall ≈ 0.95 / F1 ≈ 0.79  
  - Attack class | precision ≈ 0.94 / recall ≈ 0.66 / F1 ≈ 0.78  

The MLP improved both accuracy and AUC-ROC compared to logistic regression. It only slightly increases F1-score on the attack class. This is especially important when it comes to security use cases.

## Notebooks

- `notebooks/experiments.ipynb`: Main Colab experiment notebook with training curves, ROC curves, and confusion matrix

## Report

The final projet report is privided at `report/Final_Report.pdf` 


