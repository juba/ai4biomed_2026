# SPDX-FileCopyrightText: 2024-present Julien Barnier <julien.barnier@cnrs.fr>
#
# SPDX-License-Identifier: MIT


__version__ = "0.0.1"

from adl import activations, cooking, metrics, model_1p, model_2p, optimizers
from adl.sklearn import skl_regression
from adl.tensors import plot_points1d
from adl.utils import add_styles

__all__ = [
    "activations",
    "add_styles",
    "cooking",
    "metrics",
    "model_1p",
    "model_2p",
    "optimizers",
    "plot_points1d",
    "skl_regression",
]
