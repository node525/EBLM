import csv
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def checkpoint_metadata(checkpoint):
    keys = ('selection_protocol', 'selection_source', 'classifier_calibration', 'head_finetuning')
    return {key: checkpoint[key] for key in keys if key in checkpoint}


def setup_logger(directory, dataset):
    Path(directory).mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stderr, format="{time:HH:mm:ss} | {level} | {message}")
    logger.add(Path(directory) / f"{dataset}.log", encoding="utf-8",
               format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}")


def classification_metrics(labels, predictions):
    p, r, f, _ = precision_recall_fscore_support(labels, predictions, labels=[0, 1], zero_division=0)
    return {"accuracy": float(accuracy_score(labels, predictions)), "macro_f1": float(f.mean()),
            "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
            "precision": p.tolist(), "recall": r.tolist(), "f1": f.tolist()}


def metric_summary(metrics):
    return {"acc": metrics["accuracy"], "f1": metrics["macro_f1"],
            "pre": metrics["macro_precision"], "rec": metrics["macro_recall"], "loss": metrics["loss"]}


def format_metrics(metrics):
    return " | ".join(f"{name}={value:.4f}" for name, value in metric_summary(metrics).items())


def append_results(path, *, dataset, phase, epoch, split, samples, metrics, seed, checkpoint):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": datetime.now().astimezone().isoformat(timespec="seconds"),
           "dataset": dataset, "phase": phase, "epoch": epoch, "split": split, "samples": samples,
           **metric_summary(metrics), "seed": seed, "checkpoint": str(checkpoint)}
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=row.keys())
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
