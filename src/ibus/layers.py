# Copyright (c) 2026 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

# Based on https://github.com/linusericsson/einspace licensed under MIT License.
# cf. 3rd-party-licenses.txt in root directory.
# Modified by Bosch Research and for the IBUS project.


import torch
import torch.nn as nn

from math import sqrt
from ibus.utils import ArchitectureCompilationError


# region Functions
def relu(**kwargs):
    return nn.LeakyReLU()


def softmax(**kwargs):
    return nn.Softmax(dim=-1)


def identity(**kwargs):
    return nn.Identity()


def linear_same(**kwargs):
    return nn.Linear(
        kwargs['input_shape'][-1],
        kwargs['input_shape'][-1],
        device=kwargs.get('device', None),
    )


def linear(**kwargs):
    return nn.Linear(
        kwargs['input_shape'][-1],
        kwargs['out_features'],
        device=kwargs.get('device', None),
    )


def conv_same(**kwargs):
    return nn.Conv2d(
        kwargs['input_shape'][1],
        kwargs['input_shape'][1],
        kernel_size=kwargs['k'],
        stride=kwargs['s'],
        padding=kwargs['p'],
        device=kwargs.get('device', None),
    )


def conv(**kwargs):
    return nn.Conv2d(
        kwargs['input_shape'][1],
        kwargs['out_channels'],
        kernel_size=kwargs['k'],
        stride=kwargs['s'],
        padding=kwargs['p'],
        device=kwargs.get('device', None),
    )


def learnable_positional_encoding(**kwargs):
    return LearnablePositionalEncoding(**kwargs)


def im2col(**kwargs):
    return Im2Col(**kwargs)


def col2im(**kwargs):
    return Col2Im(**kwargs)


def permute_col(**kwargs):
    return Permute(dims=(0, 2, 1), **kwargs)


def permute_im(**kwargs):
    return Permute(**kwargs)


def clone_tensor(**kwargs):
    return CloneTensor(num_clones=kwargs['n'], **kwargs)


def group_dim(**kwargs):
    return GroupDim(
        splits=kwargs['n'],
        dim=kwargs['split_dim'],
        dim_total=kwargs['input_shape'][kwargs['split_dim']],
        **kwargs,
    )


def add_tensors(**kwargs):
    return AddTensors(**kwargs)


def cat_tensors(**kwargs):
    return CatTensors(dim=kwargs['aggr_dim'], **kwargs)


def dot_product(**kwargs):
    return DotProduct(scaled=False, **kwargs)


def scaled_dot_product(**kwargs):
    return DotProduct(scaled=True, **kwargs)


def sequential_module(**kwargs):
    return SequentialModule(**kwargs)


def branching_module(**kwargs):
    return BranchingModule(**kwargs)


def routing_module(**kwargs):
    return RoutingModule(**kwargs)


def repeat_module(**kwargs):
    return RepeatModule(**kwargs)


def norm_module(**kwargs):
    return NormModule(**kwargs)


def skip_module(**kwargs):
    return SkipModule(**kwargs)


def shape_restoring_module(**kwargs):
    return ShapeRestoringModule(**kwargs)


# endregion


# region Modules
class SequentialModule(nn.Module):
    def __init__(self, first_fn, second_fn):
        super().__init__()
        self.first_fn = first_fn
        self.second_fn = second_fn

    def forward(self, x):
        return self.second_fn(self.first_fn(x))


class BranchingModule(nn.Module):
    def __init__(self, branching_fn, inner_fn, aggregation_fn):
        super().__init__()
        self.branching_fn = branching_fn
        self.inner_fn = nn.ModuleList(inner_fn)
        self.aggregation_fn = aggregation_fn
        self.n = len(inner_fn)

    def forward(self, x):
        branching_outs = list(self.branching_fn(x))
        inner_outs = []
        for i in range(self.n):
            inner_out = self.inner_fn[i](branching_outs[i])
            inner_outs.append(inner_out)
        aggregation_out = self.aggregation_fn(inner_outs)
        return aggregation_out


class RoutingModule(nn.Module):
    def __init__(self, prerouting_fn, inner_fn, postrouting_fn, **kwargs):
        super().__init__()
        self.prerouting_fn = prerouting_fn
        self.inner_fn = inner_fn
        self.postrouting_fn = postrouting_fn

    def forward(self, x):
        return self.postrouting_fn(self.inner_fn(self.prerouting_fn(x)))


class RepeatModule(nn.Module):
    def __init__(self, inner_fn):
        super().__init__()
        self.inner_fn = nn.Sequential(*inner_fn)

    def forward(self, x):
        return self.inner_fn(x)


class NormModule(nn.Module):
    def __init__(self, inner_fn, activation_fn, output_shape, **kwargs):
        super().__init__()
        self.inner_fn = inner_fn

        if len(output_shape) in [2, 3]:
            self.norm = nn.LayerNorm(
                output_shape[-1], device=kwargs.get('device', None)
            )
        elif len(output_shape) == 4:
            self.norm = nn.BatchNorm2d(
                output_shape[1], device=kwargs.get('device', None)
            )
        else:
            raise NotImplementedError(
                'Only shapes of (B, C, H, W) and (B, C, L) implemented.'
            )

        self.activation_fn = activation_fn

    def forward(self, x):
        return self.activation_fn(self.norm(self.inner_fn(x)))


class SkipModule(nn.Module):
    def __init__(self, inner_fn):
        super().__init__()
        self.inner_fn = inner_fn

    def forward(self, x):
        return self.inner_fn(x) + x


class ShapeRestoringModule(nn.Module):
    def __init__(
        self, inner_fn, inner_preserves_shape, input_shape, inner_output_shape, **kwargs
    ):
        super().__init__()
        self.inner_fn = inner_fn

        if inner_preserves_shape:
            self.fn = nn.Identity()
        else:
            if len(input_shape) == 3:
                self.fn = nn.Linear(
                    inner_output_shape[-1],
                    input_shape[-1],
                    device=kwargs.get('device', None),
                )
            elif len(input_shape) == 4:
                self.fn = nn.Conv2d(
                    inner_output_shape[1],
                    input_shape[1],
                    kernel_size=1,
                    device=kwargs.get('device', None),
                )
            else:
                raise NotImplementedError(
                    'Only shapes of (B, C, H, W) and (B, C, L) implemented.'
                )

    def forward(self, x):
        return self.fn(self.inner_fn(x))


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, input_shape, **kwargs):
        super().__init__()
        self.input_shape = input_shape
        if len(input_shape) == 3:
            self.fn = nn.Parameter(
                torch.randn(
                    (1, input_shape[1], input_shape[2]),
                    device=kwargs.get('device', None),
                )
            )
        elif len(input_shape) == 4:
            self.fn = nn.Parameter(
                torch.randn(
                    (1, input_shape[1], input_shape[2], input_shape[3]),
                    device=kwargs.get('device', None),
                )
            )
        else:
            raise NotImplementedError(
                'Only shapes of (B, C, H, W) and (B, C, L) implemented.'
            )

    def forward(self, x):
        return x + self.fn


class Im2Col(nn.Module):
    def __init__(self, k, s=1, p=0, **kwargs):
        super().__init__()
        self.kernel_size, self.stride, self.padding = (k, s, p)
        self.unfold = nn.Unfold(kernel_size=k, stride=s, padding=p)

    def forward(self, x):
        return self.unfold(x).permute(0, 2, 1)

    def __repr__(self):
        return f'Im2Col(kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding})'


class Col2Im(nn.Module):
    def __init__(self, **kwargs):
        super(Col2Im, self).__init__()

    def forward(self, x):
        x = x.permute(0, 2, 1)
        side_dim = int(sqrt(x.shape[2]))
        x = x.reshape(x.shape[0], -1, side_dim, side_dim)
        return x

    def __repr__(self):
        return 'Col2Im()'


class Permute(nn.Module):
    def __init__(self, dims, **kwargs):
        super().__init__()
        self.dims = dims

    def forward(self, x):
        return x.permute(self.dims)


class CloneTensor(nn.Module):
    def __init__(self, num_clones, **kwargs):
        super().__init__()
        self.n = num_clones

    def forward(self, x):
        return (torch.clone(x) for _ in range(self.n))


class GroupDim(nn.Module):
    def __init__(self, splits, dim, dim_total, **kwargs):  # dim in [1, 2, 3]
        super().__init__()
        if dim_total % splits != 0:
            raise ArchitectureCompilationError(
                f'dim_total must be divisible by splits (was given splits={splits}, dim={dim}, dim_total={dim_total}).'
            )
        self.sections = [dim_total // splits] * splits
        self.n = splits
        self.dim = dim

    def forward(self, x):
        return torch.split(x, self.sections, dim=self.dim)


class AddTensors(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, tensors):
        return sum(tensors)


class CatTensors(nn.Module):
    def __init__(self, dim, **kwargs):
        super().__init__()
        self.dim = dim

    def forward(self, tensors):
        try:
            return torch.cat(tensors, dim=self.dim)
        except RuntimeError as e:
            raise ArchitectureCompilationError(
                f'CatTensors failed. dim: {self.dim}, tensors: {[t.shape for t in tensors]}.\n'
                + f'\tRuntimeError: {e}'
            )


class DotProduct(nn.Module):
    def __init__(self, scaled=False, **kwargs):
        super().__init__()
        self.scaled = scaled

    def forward(self, tensors):
        a, b = tensors
        scale_factor = 1.0 / sqrt(a.size(-1)) if self.scaled else 1.0
        if (a.dim() == 2) and (b.dim() == 2):
            a, b = a.unsqueeze(1), b.unsqueeze(-1)
            return (a @ b * scale_factor).squeeze(-1)
        else:
            return a @ b * scale_factor


# endregion
