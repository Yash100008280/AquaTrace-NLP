# Baseline Failure Analysis

## Experiment E1: TF-IDF + Logistic Regression

### Experimental configuration

- Total pilot dataset: 80 labeled examples
- Training examples: 54
- Validation examples: 15
- Remaining test examples: 11 (inferred from dataset totals)
- Vocabulary size: 8,588
- Feature representation: TF-IDF unigrams and bigrams
- Class weighting: Balanced
- Splitting strategy: Source-grouped allocation

### Validation results

| Metric | Result |
|---|---:|
| Accuracy | 46.67% |
| Macro Precision | 53.47% |
| Macro Recall | 55.56% |
| Macro F1-score | 42.78% |
| Weighted F1-score | 41.78% |
| Training time | 0.1038 seconds |
| Batch validation inference time | 0.0069 seconds |

### Observed failures

The model correctly classified seven of fifteen validation examples. Both water quality examples were incorrectly classified as monitoring and forecasting.

Monitoring and forecasting accounted for eight predictions despite representing only four validation examples.

### Explainability findings

Inspection of learned coefficients revealed a mixture of meaningful domain features and source-specific features. Terms such as mg/l, toxins, poisoning and conservation were relevant to their respective categories. However, features such as USGS, Eighteenmile, 2025 and milestone report suggest possible shortcut learning.

The monitoring class had an intercept of approximately 0.2399, while water quality had an intercept of approximately -0.3579. This difference contributed to the incorrect classification of short water-quality statements.

### Identified limitations

- Small training dataset relative to feature dimensionality.
- Uneven class representation.
- Potential source-specific shortcut learning.
- Differences between training and inference text lengths.
- Missing vocabulary features.
- Preliminary AI-assisted annotations requiring independent verification.

### Planned improvements

- Compare against a fine-tuned DistilBERT model using identical dataset splits.
- Expand and independently verify the labeled dataset.
- Evaluate alternative TF-IDF configurations.
- Investigate source-specific feature removal.
- Evaluate short-text robustness separately.
- Perform final evaluation on untouched test data.

The current results represent a pilot validation experiment and should not be interpreted as reliable final system performance.

## Experiment E2c — Weighted DistilBERT Fine-Tuning

### Configuration

- Pretrained model: distilbert-base-uncased
- Training examples: 54
- Validation examples: 15
- Epochs: 8
- Batch size: 4
- Gradient accumulation: 1
- Learning rate: 2e-5
- Weighted cross-entropy: enabled
- Optimizer updates: 112
- Training hardware: NVIDIA GeForce RTX 4050 Laptop GPU
- Training time: 83.49 seconds

### Results

| Metric | Value |
|---|---:|
| Accuracy | 46.67% |
| Macro precision | 33.81% |
| Macro recall | 41.67% |
| Macro F1 | 36.87% |

### Findings

Balanced class weighting improved macro F1 from 17.86% in E2b to 36.87% in E2c while retaining the same principal training hyperparameters.

The model predicted four distinct categories, compared with two in E2b and one in the original transformer experiment.

Health impacts, monitoring and forecasting, and mitigation and policy achieved nonzero F1-scores. Causes and drivers, water quality, and general background remained unresolved.

### Model selection

The traditional TF-IDF and Logistic Regression baseline achieved the highest validation macro F1 of 42.78%. E2c achieved the best transformer performance.

Both models will be retained for further evaluation.

### Limitations

The dataset contains only 54 training examples and 15 validation examples. Preliminary AI-assisted annotations require independent verification.

Repeated model selection using the same validation dataset may introduce validation overfitting. The observed improvements cannot establish reliable generalization.

Future work will prioritize dataset expansion, annotation quality, independent source diversity and final held-out evaluation rather than additional hyperparameter tuning on the current pilot dataset.