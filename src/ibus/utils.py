# Copyright (c) 2026 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

# Based on https://github.com/linusericsson/einspace licensed under MIT License.
# cf. 3rd-party-licenses.txt in root directory.
# Modified by Bosch Research and for the IBUS project.


import os
import inspect
import math
import random
import psutil

from copy import deepcopy

from pyclbr import Class

import numpy as np
import scipy.stats as stats
import torch


class SearchSpaceSamplingError(Exception):
    """Raised when an error occurs during the sampling of an architecture."""

    pass


class ArchitectureCompilationError(Exception):
    """Raised when an error occurs during the compilation of an architecture."""

    pass


class DotProductSamplingError(Exception):
    """Raised when an error occurs during the sampling of an architecture with dot product aggregation."""

    pass


class ShapePreservationCheckError(Exception):
    """Raised when shape preservation check fails for an architecture."""

    pass


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    random.seed(seed)
    np.random.seed(seed)


def get_init_keys(cls: Class):
    """
    This function takes a class as input and returns a list of strings representing
    the keys needed in the class's __init__ method.

    Args:
      cls: The class to analyze.

    Returns:
      A list of strings representing the keys needed in the class's __init__ method.
    """

    init_signature = inspect.signature(cls.__init__)
    init_keys = [
        param.name
        for param in init_signature.parameters.values()
        if param.name != 'self'
    ]
    return init_keys


def prepare_init_dict(cls: Class, input_dict: dict):
    """
    This function takes a class and a dictionary as input and returns a dictionary
    with only the keys needed in the class's __init__ method.

    Args:
      cls: The class to analyze.
      init_dict: The dictionary to prepare.

    Returns:
      A dictionary with only the keys needed in the class's __init__ method.
    """

    init_keys = get_init_keys(cls)
    prepared_init_dict = {k: v for k, v in input_dict.items() if k in init_keys}
    return prepared_init_dict


def millify(n, bytes=False, return_float=False):
    n = float(n)
    if bytes:
        millnames = ['B', 'KB', 'MB', 'GB', 'TB', 'PB']
    else:
        millnames = ['', 'K', 'M', 'B', 'T']
    millidx = max(
        0,
        min(
            len(millnames) - 1,
            int(math.floor(0 if n == 0 else math.log10(abs(n)) / 3)),
        ),
    )
    if return_float:
        return n / 10 ** (3 * millidx)
    else:
        return f'{int(n / 10 ** (3 * millidx))}{millnames[millidx]}'


def get_exp_name(
    dataset,
    epochs,
    search_strategy,
    history_size,
    population_size,
    tournament_sample_size,
    use_prior_blocks,
    seed,
    **kwargs,
):
    exp_name = (
        f'search_strategy={search_strategy}'
        f'_dataset={dataset}'
        f'_epochs={epochs}'
        f'_history_size={history_size}'
        f'_pop_size={population_size}'
        f'_sample_size={tournament_sample_size}'
        f'_prior_blocks={use_prior_blocks}'
        f'_randomseed={seed}'
    )
    return exp_name


def kendall_rank_correlation(all_labels, all_preds):
    """Gets the kendall's tau-b rank correlation coefficient.
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kendalltau.html
    Parameters
    ----------
    all_labels: list
        A list of labels.
    all_preds: list
        A list of predicted values.
    Returns
    -------
    correlation: float
        The tau statistic.
    pvalue: float
        The two-sided p-value for a hypothesis test whose null hypothesis is an absence of association, tau = 0.
    """

    tau, p_value = stats.kendalltau(all_preds, all_labels)
    return tau


# --------- functions for scanning making predictions from one-hot or multi-hot models
def scan_thresholded(thresh_row):
    predicted_label = 0
    for ind in range(thresh_row.shape[0]):  # start scanning from left to right
        if thresh_row[ind] == 1:
            predicted_label += 1
        else:  # break the first time we see 0
            break
    return predicted_label


def logits_to_preds(logits, loss_type):
    with torch.no_grad():
        if loss_type == 'multi_hot':
            probs = torch.sigmoid(logits)
            thresholded = torch.where(
                probs > 0.5, torch.ones_like(probs), torch.zeros_like(probs)
            )  # apply threshold 0.5
            preds = []
            batch_size = thresholded.shape[0]
            for i in range(batch_size):  # for each item in batch
                # apply threshold to probabilities to replace floats with either 1's or 0's
                thresholded_row = thresholded[i, :]
                # scan from left to right and make the final prediction
                predicted_label = scan_thresholded(thresholded_row)
                preds.append(predicted_label)

        else:  # softamx followed by argmax
            probs = torch.softmax(logits, dim=1)
            # argmax in dim 1 over 8 classes
            preds_tensor = torch.argmax(probs, dim=1)
            preds = [pred.item() for pred in preds_tensor]
        return preds, probs  # preds is 1d list, probs 2d tensor


def cpu_mem_usage(message=''):
    memory_usage = psutil.Process().memory_info().rss
    memory_usage_gb = memory_usage / 1024**3
    if message:
        message = ' ' + message
    print(f'Memory usage{message}: {memory_usage_gb:.3f} GB', flush=True)
    return memory_usage_gb


def gpu_mem_usage(message=''):
    device = torch.device('cuda:0')
    free, total = torch.cuda.mem_get_info(device)
    mem_used_MB = total - free
    if message:
        message = ' ' + message
    print(f'GPU memory usage{message}: {mem_used_MB / 1024**3:.3f} GB', flush=True)


def mem_usage(message=''):
    gpu_mem_usage(message)
    return cpu_mem_usage(message)


def arch_to_onnx(space, d, input_shape=None, filename='d', device='cuda'):
    input_shape = input_shape or (1, *d['input_shape'][1:])
    input_tensor = torch.randn(input_shape, device=device)
    d = deepcopy(d)
    space.recurse_shape(d, input_shape)
    model = space.compile(d).to(device)
    os.makedirs('onnx', exist_ok=True)
    torch.onnx.export(
        model,
        (input_tensor,),
        f'onnx/{filename}.onnx',
        input_names=['input'],
        output_names=['output'],
    )
    print(
        f'onnxsim {filename}.onnx {filename}_simple.onnx; netron {filename}_simple.onnx'
    )
