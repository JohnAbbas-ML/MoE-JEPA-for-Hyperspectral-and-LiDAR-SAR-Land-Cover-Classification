"""Classification metrics."""
import numpy as np
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support, cohen_kappa_score,
                             matthews_corrcoef, balanced_accuracy_score, accuracy_score)

def compute_metrics(y, p, nc):
    cm = confusion_matrix(y, p, labels=np.arange(nc))
    pres = np.nonzero(cm.sum(1) > 0)[0]                      # classes present in the test set (all, for random splits)
    rec = np.diag(cm) / np.maximum(cm.sum(1), 1)             # per-class accuracy (producer's acc.)
    absent = cm.sum(1) == 0
    prec_c, rec_c, f1_c, _ = precision_recall_fscore_support(y, p, labels=np.arange(nc), zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y, p, labels=pres, average='macro', zero_division=0)
    wp, wr, wf, _ = precision_recall_fscore_support(y, p, labels=pres, average='weighted', zero_division=0)
    # specificity / G-mean
    tn = cm.sum() - cm.sum(0) - cm.sum(1) + np.diag(cm)
    fp = cm.sum(0) - np.diag(cm)
    spec = tn / np.maximum(tn + fp, 1)
    return dict(
        OA=100 * accuracy_score(y, p), AA=100 * rec[pres].mean(), Kappa=100 * cohen_kappa_score(y, p),
        MCC=100 * matthews_corrcoef(y, p), BalancedAcc=100 * balanced_accuracy_score(y, p),
        MacroPrecision=100 * mp, MacroRecall=100 * mr, MacroF1=100 * mf,
        WeightedPrecision=100 * wp, WeightedRecall=100 * wr, WeightedF1=100 * wf,
        MacroSpecificity=100 * spec[pres].mean(), GMean=100 * float(np.prod(rec[pres] + 1e-12) ** (1 / len(pres))),
        per_class_acc=np.where(absent, np.nan, 100 * rec).tolist(), per_class_precision=np.where(absent, np.nan, 100 * prec_c).tolist(),
        per_class_f1=np.where(absent, np.nan, 100 * f1_c).tolist(), n_classes_present=int(len(pres)), confusion=cm.tolist())
