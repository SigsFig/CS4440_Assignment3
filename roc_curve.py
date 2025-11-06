# decision_tree.py
# AUTHOR: Nicholas Hoang
# FILENAME: decision_tree.py
# SPECIFICATION: Compute and plot ROC curve for decision tree classifier on cheat_data.csv
# FOR: CS 4440 - Assignment #3
# TIME SPENT: 5 hours

from sklearn import tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import os

def str_to_bool_indicator(s):
    if s is None:
        return 0
    s = str(s).strip().lower()
    return 1 if s in ('yes', 'y', 'true', 't', '1') else 0

def parse_taxable_income(val):
    if val is None:
        return 0.0
    v = str(val).strip().replace('$', '').replace(',', '')
    try:
        return float(v)
    except:
        # fallback: extract digits and decimal point
        digits = ''.join(ch for ch in v if (ch.isdigit() or ch == '.' or ch == '-'))
        try:
            return float(digits) if digits != '' else 0.0
        except:
            return 0.0

def map_label_to_int(lbl):
    if lbl is None:
        return 0
    s = str(lbl).strip().lower()
    if s in ('yes', 'y', 'true', 't', '1'):
        return 1
    if s in ('no', 'n', 'false', 'f', '0'):
        return 0
    # fallback numeric
    try:
        iv = int(float(s))
        return 1 if iv != 0 else 0
    except:
        return 1 if 'yes' in s else 0

# path to dataset
datafile = 'cheat_data.csv'
if not os.path.isfile(datafile):
    raise FileNotFoundError(f"{datafile} not found in current directory.")

# read CSV
df = pd.read_csv(datafile, sep=',', header=0)

# If there's an ID column in first position (common in these assignments),
# assume last column is the label and first three after ID are features.
# To be robust: if df has >4 columns we drop first column (assumed ID).
if df.shape[1] > 4:
    data = np.array(df.values)[:, 1:]   # drop ID
else:
    data = np.array(df.values)

# Expect features order: Refund, Marital Status, Taxable Income, Class (label) as last column.
X_list = []
y_list = []
for row in data:
    # features part: first 3 columns (Refund, Marital Status, Taxable Income)
    features = row[:-1]
    label_raw = row[-1]
    if len(features) < 3:
        raise ValueError("Expected at least 3 feature columns (Refund, Marital Status, Taxable Income).")

    refund_raw = features[0]
    marital_raw = features[1]
    taxable_raw = features[2]

    refund_num = str_to_bool_indicator(refund_raw)

    m = '' if marital_raw is None else str(marital_raw).strip().lower()
    single = 1 if m == 'single' else 0
    divorced = 1 if m == 'divorced' else 0
    married = 1 if m == 'married' else 0

    taxable_float = parse_taxable_income(taxable_raw)

    X_list.append([refund_num, single, divorced, married, taxable_float])
    y_list.append(map_label_to_int(label_raw))

X = np.array(X_list)
y = np.array(y_list)

# split into train/test sets using 30% for test
trainX, testX, trainy, testy = train_test_split(X, y, test_size=0.30, random_state=1, stratify=y)

# generate random thresholds for a no-skill prediction (random classifier)
# Use a fixed seed so results are reproducible
rng = np.random.RandomState(1)
ns_probs = rng.rand(len(testy))

# fit a decision tree model by using entropy with max depth = 2
clf = tree.DecisionTreeClassifier(criterion='entropy', max_depth=2, random_state=1)
clf = clf.fit(trainX, trainy)

# predict probabilities for all test samples (scores)
dt_probs_all = clf.predict_proba(testX)

# keep probabilities for the positive outcome only (probability of class '1')
# predict_proba returns shape (n_samples, n_classes); positive class assumed label 1
# find the column index for class 1 (in case classes are ordered differently)
if clf.classes_.tolist().count(1) == 1:
    pos_index = list(clf.classes_).index(1)
else:
    # fallback: if classes are [0,1] assume index 1
    pos_index = 1

dt_probs = dt_probs_all[:, pos_index]

# calculate scores by using both classifiers (no skill and decision tree)
ns_auc = roc_auc_score(testy, ns_probs)
dt_auc = roc_auc_score(testy, dt_probs)

# summarize scores
print('No Skill: ROC AUC=%.3f' % (ns_auc))
print('Decision Tree: ROC AUC=%.3f' % (dt_auc))

# calculate roc curves
ns_fpr, ns_tpr, _ = roc_curve(testy, ns_probs)
dt_fpr, dt_tpr, _ = roc_curve(testy, dt_probs)

# plot the roc curve for the model
plt.plot(ns_fpr, ns_tpr, linestyle='--', label='No Skill')
plt.plot(dt_fpr, dt_tpr, marker='.', label='Decision Tree')

# axis labels
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')

# show the legend
plt.legend()

# show the plot
plt.show()
