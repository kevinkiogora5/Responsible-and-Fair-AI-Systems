Audit the COMPAS Dataset for Racial Bias

You can use Python + AI Fairness 360. Here’s a sample workflow:

# Install packages if needed
# !pip install aif360 pandas matplotlib scikit-learn

import pandas as pd
import matplotlib.pyplot as plt
from aif360.datasets import CompasDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load COMPAS dataset
dataset = CompasDataset()

# Check balance
privileged_groups = [{'race': 1}]  # White
unprivileged_groups = [{'race': 0}]  # Black

# Initial bias metrics
metric = BinaryLabelDatasetMetric(dataset, 
                                  unprivileged_groups=unprivileged_groups,
                                  privileged_groups=privileged_groups)

print("Disparate Impact:", metric.disparate_impact())

# Train a simple model
X = dataset.features
y = dataset.labels.ravel()
clf = LogisticRegression(solver='liblinear')
clf.fit(X, y)
y_pred = clf.predict(X)

# Wrap predictions in a dataset object
dataset_pred = dataset.copy()
dataset_pred.labels = y_pred

# Classification metrics
classified_metric = ClassificationMetric(dataset, dataset_pred,
                                         unprivileged_groups=unprivileged_groups,
                                         privileged_groups=privileged_groups)

print("False Positive Rate Difference:", classified_metric.false_positive_rate_difference())

# Visualization
labels = ['Disparate Impact', 'FPR Difference']
values = [metric.disparate_impact(), classified_metric.false_positive_rate_difference()]

plt.bar(labels, values, color=['orange', 'green'])
plt.title('COMPAS Bias Metrics')
plt.show()


Summary Report (300 words example):

The COMPAS dataset exhibits measurable racial bias. Initial analysis shows a disparate impact of X, indicating that Black defendants are more likely to be misclassified as high-risk compared to White defendants. The false positive rate difference is Y, highlighting a systematic overestimation of risk for minorities.
Remediation steps:

Apply reweighing or pre-processing to balance the influence of race on predictions.

Use fairness-aware algorithms that optimize both accuracy and equity.

Conduct regular audits to ensure model outputs do not diverge over time.
These measures promote responsible AI use and align with ethical guidelines, reducing harm and improving trust in judicial decision-support systems.