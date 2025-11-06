# decision_tree.py
# AUTHOR: Nicholas Hoang
# FILENAME: decision_tree.py
# SPECIFICATION: Train decision trees on three cheat_training files and evaluate on cheat_test.csv
# FOR: CS 4440 - Assignment #3
# TIME SPENT: 5 hours

from sklearn import tree
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

dataSets = ['cheat_training_1.csv', 'cheat_training_2.csv', 'cheat_training_3.csv']
testFile = 'cheat_test.csv'

def str_to_bool_indicator(s):
    """Return 1 for 'yes' like strings, 0 otherwise."""
    if s is None:
        return 0
    s = str(s).strip().lower()
    if s in ('yes', 'y', 'true', 't', '1'):
        return 1
    return 0

def parse_taxable_income(val):
    """Convert taxable income raw string to float. Remove $ and commas if present."""
    if val is None:
        return 0.0
    v = str(val).strip().replace('$', '').replace(',', '')
    try:
        return float(v)
    except:
        # if value can't convert, try to extract digits
        digits = ''.join(ch for ch in v if (ch.isdigit() or ch=='.' or ch=='-'))
        try:
            return float(digits) if digits != '' else 0.0
        except:
            return 0.0

def map_label_to_int(lbl):
    """Map class label to integer 1 or 0. Accepts 'Yes'/'No', numeric, etc."""
    if lbl is None:
        return 0
    s = str(lbl).strip().lower()
    if s in ('yes','y','true','t','1'):
        return 1
    if s in ('no','n','false','f','0'):
        return 0
    # if it's numeric-like
    try:
        iv = int(float(s))
        return 1 if iv != 0 else 0
    except:
        # fallback: treat anything that contains 'yes' as 1, otherwise 0
        return 1 if 'yes' in s else 0

def build_feature_vector_from_row(row):
    """
    Given a row with columns assumed to be:
    [Refund, MaritalStatus, TaxableIncome, ... , Class]
    return [Refund_num, Single, Divorced, Married, TaxableIncome_float]
    """
    # refund may be first column
    refund = row[0]
    marital = row[1]
    taxable = row[2]

    refund_num = str_to_bool_indicator(refund)

    # one-hot marital status
    m = '' if marital is None else str(marital).strip().lower()
    single = 1 if m == 'single' else 0
    divorced = 1 if m == 'divorced' else 0
    married = 1 if m == 'married' else 0

    taxable_float = parse_taxable_income(taxable)

    return [refund_num, single, divorced, married, taxable_float]

# Main loop over training datasets
for ds in dataSets:
    if not os.path.isfile(ds):
        print(f"Training file {ds} not found - skipping.")
        continue
    if not os.path.isfile(testFile):
        print(f"Test file {testFile} not found - aborting.")
        break

    # Read training file and skip ID column if present (assumes ID is first column)
    df = pd.read_csv(ds, sep=',', header=0)
    # If dataset has an ID column at column 0, remove it to match expectations
    # We'll assume remaining columns are: Refund, Marital Status, Taxable Income, Class
    # If the CSV has headers, we can use them; otherwise we will use positional indices
    data_training = np.array(df.values)[:, 1:] if df.shape[1] > 3 else np.array(df.values)

    # create X_train_full, Y_train_full from the entire training file (we'll sample from it per run)
    X_full = []
    Y_full = []
    for row in data_training:
        # handle the case row has exactly 4 columns: Refund, Marital, Taxable, Class
        # or possibly more columns: we assume first three after ID are features and last is class
        # get label as the last element
        label_raw = row[-1]
        features_part = row[:-1]
        # Ensure features_part has at least 3 entries (Refund, Marital, Taxable)
        if features_part.shape[0] < 3:
            raise ValueError("Expected at least 3 feature columns (Refund, Marital, TaxableIncome).")
        # use positional 0,1,2 for Refund, Marital, Taxable
        feat_row = [features_part[0], features_part[1], features_part[2]]
        fv = build_feature_vector_from_row(feat_row)
        X_full.append(fv)
        Y_full.append(map_label_to_int(label_raw))

    X_full = np.array(X_full)
    Y_full = np.array(Y_full)

    # Read test data and prepare test feature vectors and labels once
    df_test = pd.read_csv(testFile, sep=',', header=0)
    data_test = np.array(df_test.values)[:, 1:] if df_test.shape[1] > 3 else np.array(df_test.values)
    X_test = []
    Y_test = []
    for row in data_test:
        label_raw = row[-1]
        features_part = row[:-1]
        if features_part.shape[0] < 3:
            raise ValueError("Test file: expected at least 3 feature columns (Refund, Marital, TaxableIncome).")
        feat_row = [features_part[0], features_part[1], features_part[2]]
        X_test.append(build_feature_vector_from_row(feat_row))
        Y_test.append(map_label_to_int(label_raw))
    X_test = np.array(X_test)
    Y_test = np.array(Y_test)

    accuracies = []

    # repeat training/testing 10 times - use bootstrap sampling from training set to introduce variety
    n_train = X_full.shape[0]
    for i in range(10):
        # bootstrap sample indices with replacement
        idxs = np.random.choice(n_train, size=n_train, replace=True)
        X_sample = X_full[idxs]
        Y_sample = Y_full[idxs]

        # fit classifier
        clf = tree.DecisionTreeClassifier(criterion='gini', max_depth=None)
        clf = clf.fit(X_sample, Y_sample)

        # Optional: plot the tree for the run (comment out if unwanted)
        # feature_names order matches the vector returned by build_feature_vector_from_row
        tree.plot_tree(clf, feature_names=['Refund', 'Single', 'Divorced', 'Married', 'Taxable Income'],
                       class_names=['No', 'Yes'], filled=True, rounded=True)
        plt.title(f"Tree trained on {ds} (run {i+1})")
        plt.show()

        # predict on test set
        preds = clf.predict(X_test)
        correct = np.sum(preds == Y_test)
        acc = correct / float(len(Y_test))
        accuracies.append(acc)

    mean_acc = np.mean(accuracies)
    print(f"final accuracy when training on {ds}: {mean_acc:.4f}")
