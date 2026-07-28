# Copyright (c) 2026 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

# Based on https://github.com/linusericsson/einspace licensed under MIT License.
# cf. 3rd-party-licenses.txt in root directory.
# Modified by Bosch Research and for the IBUS project.


import torch

from copy import deepcopy
from math import prod, sqrt, log2, ceil, floor
from random import choice, choices, randrange

from ibus.utils import (
    DotProductSamplingError,
    SearchSpaceSamplingError,
    ShapePreservationCheckError
)
from ibus.building_blocks import create_primitive_blocks, named_blocks
from ibus.layers import (
    add_tensors,
    branching_module,
    cat_tensors,
    clone_tensor,
    dot_product,
    group_dim,
    norm_module,
    repeat_module,
    routing_module,
    scaled_dot_product,
    sequential_module,
    shape_restoring_module,
    skip_module
)


class IBUS:
    def __init__(
            self,
            input_shape,
            input_mode='im',
            module_probs_=None,
            use_prior_blocks=False,
            use_convs=True,
            use_norm_blocks=False,
            max_param_count=3e7,
            max_arch_depth=1000,
            max_arch_width=1000,
            num_iter_sampling=800,
            num_iter_mutation=200,
            device=None
        ):
        self.input_shape = input_shape
        if len(input_shape) == 4:
            self.hw = 2 ** ceil(log2(max(input_shape[2], input_shape[3])))
        else:
            self.hw = 64
        self.block_shape = {
            'im': (1, 256, self.hw, self.hw),
            'col': (1, 256, 256)
        }

        self.input_mode = input_mode
        self.use_prior_blocks = use_prior_blocks
        self.use_convs = use_convs
        self.use_norm_blocks = use_norm_blocks
        self.modules = [
            sequential_module,
            branching_module,
            routing_module,
            repeat_module,
            norm_module,
            skip_module,
            shape_restoring_module
        ]

        self.module_probs_ = {
            'sequential_module': 0.3,
            'branching_module': 0.1,
            'routing_module': 0.2,
            'repeat_module': 0.1,
            'norm_module': 0.1,
            'skip_module': 0.1,
            'shape_restoring_module': 0.1
        }
        self.module_probs_ = module_probs_ or self.module_probs_
        self.module_probs_ = {m.__name__: self.module_probs_.get(m.__name__, 0) for m in self.modules}
        self.module_probs = list(self.module_probs_.values())

        self.branching_fns = [clone_tensor, group_dim]
        self.aggregation_fns = [add_tensors, cat_tensors, dot_product, scaled_dot_product]

        self.prepare_initial_blocks()
        self.block_counts = {}

        self.max_param_count = max_param_count
        self.max_arch_depth = max_arch_depth
        self.max_arch_width = max_arch_width
        self.num_iter_sampling = num_iter_sampling
        self.num_iter_mutation = num_iter_mutation
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

    def prepare_initial_blocks(self):
        blocks, spb, routing_blocks, activations = create_primitive_blocks()
        self.blocks = blocks
        self.shape_preserving_blocks = spb
        self.routing_blocks = routing_blocks
        self.activations = activations

        if not self.use_convs:
            self.blocks = [block for block in self.blocks if 'conv' not in block['fn'].__name__]
            self.shape_preserving_blocks = [
                block for block in self.shape_preserving_blocks
                if 'conv' not in block['fn'].__name__
            ]

        if self.use_norm_blocks:
            from ibus.building_blocks import norm_block, norm_block_im
            norm_block_ = deepcopy(norm_block)
            norm_block_im_ = deepcopy(norm_block_im)
            norm_block_['block_id'] = len(self.blocks) + len(self.shape_preserving_blocks)
            norm_block_im_['block_id'] = len(self.blocks) + len(self.shape_preserving_blocks) + 1
            self.shape_preserving_blocks.append(norm_block_)
            self.shape_preserving_blocks.append(norm_block_im_)

        if self.use_prior_blocks:
            print('Using blocks from seed architectures.', flush=True)
            for block in named_blocks.values():
                block_ = deepcopy(block)
                block_['block_id'] = len(self.blocks) + len(self.shape_preserving_blocks)
                block_['depth'] = 0
                if block_['preserves_shape']:
                    self.shape_preserving_blocks.append(block_)
                else:
                    self.blocks.append(block_)

        for block in self.blocks + self.shape_preserving_blocks:
            block['arch_depth'] = 1

        self.orig_len_b = len(self.blocks)
        self.orig_len_spb = len(self.shape_preserving_blocks)
        self.num_primitives = len(self.blocks) + len(self.shape_preserving_blocks)

    def get_block_probs(self, blocks):
        if len(blocks) == 0:
            raise SearchSpaceSamplingError('No blocks available for sampling.')
        return [1/len(blocks)] * len(blocks)

    def filter_blocks(self, blocks, input_mode=None, output_mode=None, exclude_module=None):
        if input_mode is not None:
            blocks = [
                block for block in blocks
                if block['input_mode'] in [input_mode, None]
            ]
        if output_mode is not None:
            blocks = [
                block for block in blocks
                if block['output_mode'] in [output_mode, None]
            ]
        if exclude_module is not None:
            blocks = [
                block for block in blocks
                if block['fn'].__name__ != exclude_module
            ]
        return blocks

    def preserves_shape(self, d, input_mode):
        hw = self.hw
        if input_mode == 'im':
            shapes = [
                (1, 128, hw, hw),
                (1, 256, hw, hw),
                (1, 128, hw * 2, hw),
                (1, 128, hw, hw * 2)
            ]
        elif input_mode == 'col':
            shapes = [
                (1, 128, 128),
                (1, 256, 128),
                (1, 128, 256)
            ]

        preserves_all = True
        for shape in shapes:
            try:
                output_shape = self.recurse_shape(d, shape)

                if len(output_shape) != len(shape):
                    return False, False
                if len(shape) == 3:
                    if output_shape[1] != shape[1]:
                        return False, False
                    preserves_all = preserves_all and (output_shape[2] == shape[2])

                if len(shape) == 4:
                    if output_shape[2:] != shape[2:]:
                        return False, False
                    preserves_all = preserves_all and (output_shape[1] == shape[1])
            except:
                return False, False
        return preserves_all, True

    def sample(
        self,
        module=None,
        num_iter=None,
        input_shape=None,
        input_mode=None,
        update_blocks=True
    ):
        self.prepare_initial_blocks()

        num_iter = num_iter or self.num_iter_sampling
        for i in range(num_iter):
            if i < num_iter - 1:
                input_mode_ = choice(['im', 'col'])
                input_shape_ = self.block_shape[input_mode_]
            else:
                input_mode_ = input_mode or self.input_mode
                if input_mode_ == self.input_mode:
                    input_shape_ = input_shape or self.input_shape
                else:
                    input_shape_ = input_shape or self.block_shape[input_mode_]

            module_ = module or choices(self.modules, weights=self.module_probs)[0]

            is_valid = False
            while not is_valid:
                try:
                    d = self._sample(module_, input_shape=input_shape_, input_mode=input_mode_)
                    is_valid = self.validate(d, input_shape=input_shape_)
                except DotProductSamplingError:
                    pass
                except ShapePreservationCheckError:
                    pass
                except Exception as e:
                    print(f'Sampling error with {module_.__name__} at iter {i}:', e)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            d['block_id'] = len(self.blocks) + len(self.shape_preserving_blocks)
            if update_blocks:
                if d['preserves_shape']:
                    self.shape_preserving_blocks.append(d)
                else:
                    self.blocks.append(d)
        return d

    def _sample(self, module=None, input_shape=None, input_mode=None):
        input_mode = input_mode or self.input_mode
        if input_shape is None:
            input_shape = self.input_shape if input_mode == 'im' else self.col_input_shape
        chosen_module = module or choices(self.modules, weights=self.module_probs)[0]

        if chosen_module.__name__ == 'sequential_module':
            options = self.filter_blocks(self.blocks + self.shape_preserving_blocks,
                                         input_mode=input_mode)

            indices = list(range(len(options)))

            done = False
            while not done:
                idx = choices(indices, weights=self.get_block_probs(indices))[0]
                first_fn = deepcopy(options[idx])
                try:
                    self.recurse_shape(first_fn, input_shape)
                    done = True
                except:
                    indices.remove(idx)
            options = self.filter_blocks(self.blocks + self.shape_preserving_blocks,
                                         input_mode=first_fn['output_mode'] or input_mode)
            indices = list(range(len(options)))

            done = False
            while not done:
                if len(indices) == 0:
                    raise SearchSpaceSamplingError(
                        f'No valid second function found for sequential module. {input_shape=}, {input_mode=}.'
                    )                        
                idx = choices(indices, weights=self.get_block_probs(indices))[0]
                second_fn = deepcopy(options[idx])
                try:
                    self.recurse_shape(second_fn, first_fn['output_shape'])
                    done = True
                except:
                    indices.remove(idx)

            first_fn['input_mode'] = first_fn['input_mode'] or input_mode
            first_fn['output_mode'] = first_fn['output_mode'] or first_fn['input_mode']
            second_fn['input_mode'] = second_fn['input_mode'] or first_fn['output_mode']
            second_fn['output_mode'] = second_fn['output_mode'] or second_fn['input_mode']

            d = {
                'fn': sequential_module,
                'children': {'first_fn': first_fn, 'second_fn': second_fn},
                'preserves_shape': first_fn['preserves_shape'] and second_fn['preserves_shape'],
                'input_mode': first_fn['input_mode'],
                'output_mode': second_fn['output_mode']
            }

            preserves_shape, preserves_nonhidden = self.preserves_shape(d, d['input_mode'])
            d['preserves_shape'] = preserves_shape
            d['preserves_nonhidden'] = preserves_nonhidden
        elif chosen_module.__name__ == 'branching_module':
            n = choices([2, 4, 8], weights=[0.5, 0.25, 0.25])[0]
            args = {'n': n}

            branching_fn = choice(self.branching_fns)
            if branching_fn.__name__ == 'group_dim':
                dims = [i for i in range(1, len(input_shape)) if input_shape[i] % n == 0]
                if dims:
                    split_dim = choice(dims)
                    args['split_dim'] = split_dim
                else:
                    branching_fn = clone_tensor

            options = self.filter_blocks(self.blocks + self.shape_preserving_blocks,
                                         input_mode=input_mode)

            if branching_fn.__name__ == 'clone_tensor':
                block_input_shape = input_shape
            else:
                block_input_shape = list(input_shape)
                block_input_shape[split_dim] = input_shape[split_dim] // n
                block_input_shape = tuple(block_input_shape)

            if n == 2:
                indices = list(range(len(options)))

                done = False
                while not done:
                    idx = choices(indices, weights=self.get_block_probs(indices))[0]
                    first_fn = deepcopy(options[idx])
                    try:
                        first_fn_output_shape = self.recurse_shape(first_fn, block_input_shape)
                        done = True
                    except:
                        indices.remove(idx)

                aggregation_fn = choice(self.aggregation_fns)
                if aggregation_fn.__name__ == 'cat_tensors':
                    aggr_dim = choice(range(1, len(first_fn_output_shape)))
                    args['aggr_dim'] = aggr_dim

                options = self.filter_blocks(options, output_mode=first_fn['output_mode'] or input_mode)
                indices = list(range(len(options)))

                done = False
                while not done:
                    if len(indices) == 0:
                        if 'dot_product' in aggregation_fn.__name__:
                            raise DotProductSamplingError('No valid second function found for dot product.')
                        raise SearchSpaceSamplingError(
                            'No valid second function found for branching module '
                            f'with {aggregation_fn.__name__}, input shape {block_input_shape} and '
                            f'{first_fn_output_shape=}.'
                        )
                    idx = choices(indices, weights=self.get_block_probs(indices))[0]
                    second_fn = deepcopy(options[idx])
                    try:
                        second_fn_output_shape = self.recurse_shape(second_fn, block_input_shape)
                        if aggregation_fn.__name__ == 'add_tensors':
                            if second_fn_output_shape == first_fn_output_shape:
                                done = True
                        elif aggregation_fn.__name__ == 'cat_tensors':
                            other_dims = [i for i in range(1, len(second_fn_output_shape)) if i != aggr_dim]
                            if all(
                                second_fn_output_shape[i] == first_fn_output_shape[i]
                                for i in other_dims
                            ):
                                done = True
                        elif 'dot_product' in aggregation_fn.__name__:
                            if len(first_fn_output_shape) == len(second_fn_output_shape):
                                if (len(first_fn_output_shape) == 3
                                    and first_fn_output_shape[-1] == second_fn_output_shape[-2]):
                                    done = True
                                if (len(first_fn_output_shape) == 4
                                    and first_fn_output_shape[1] == second_fn_output_shape[1]
                                    and first_fn_output_shape[-1] == second_fn_output_shape[-2]):
                                    done = True
                        if not done:
                            indices.remove(idx)
                    except:
                        indices.remove(idx)

                inner_fn = [deepcopy(first_fn), deepcopy(second_fn)]
            else:
                indices = list(range(len(options)))

                done = False
                while not done:
                    idx = choices(indices, weights=self.get_block_probs(indices))[0]
                    inner_fn = deepcopy(options[idx])
                    try:
                        inner_fn_output_shape = self.recurse_shape(inner_fn, block_input_shape)
                        done = True
                    except:
                        indices.remove(idx)

                aggregation_fn = choice([add_tensors, cat_tensors])
                if aggregation_fn.__name__ == 'cat_tensors':
                    args['aggr_dim'] = choice(range(1, len(inner_fn_output_shape)))
                inner_fn = [deepcopy(inner_fn) for _ in range(n)]

            for fn in inner_fn:
                fn['input_mode'] = fn['input_mode'] or input_mode
                fn['output_mode'] = fn['output_mode'] or fn['input_mode']

            d = {
                'fn': branching_module,
                'children': {
                    'branching_fn': branching_fn,
                    'inner_fn': inner_fn,
                    'aggregation_fn': aggregation_fn
                },
                'args': args,
                'input_mode': inner_fn[0]['input_mode'],
                'output_mode': inner_fn[0]['output_mode']
            }
            preserves_shape, preserves_nonhidden = self.preserves_shape(d, d['input_mode'])
            d['preserves_shape'] = preserves_shape
            d['preserves_nonhidden'] = preserves_nonhidden
        elif chosen_module.__name__ == 'routing_module':
            options = self.filter_blocks(self.routing_blocks, input_mode=input_mode)

            if len(input_shape) == 3:
                # check for perfect square
                if sqrt(input_shape[1]) % 1 != 0:
                    options = self.filter_blocks(options, exclude_module='col2im')

            if len(input_shape) == 4:
                H, W = input_shape[-2], input_shape[-1]
                options = [
                    block for block in options
                    if 'min_spatial_dim' not in block or min(H, W) >= block['min_spatial_dim']
                ]

            prerouting_fn = deepcopy(choice(options))

            inner_fn_input_mode = prerouting_fn['output_mode'] or input_mode
            options = self.filter_blocks(self.blocks + self.shape_preserving_blocks,
                                         input_mode=inner_fn_input_mode)
            indices = list(range(len(options)))

            shape = self.recurse_shape(prerouting_fn, input_shape)
            done = False
            while not done:
                if len(indices) == 0:
                    print(shape, inner_fn_input_mode, prerouting_fn)
                idx = choices(indices, weights=self.get_block_probs(indices))[0]
                inner_fn = deepcopy(options[idx])
                try:
                    self.recurse_shape(inner_fn, shape)
                    done = True
                except:
                    indices.remove(idx)

            inner_fn_output_mode = inner_fn['output_mode'] or inner_fn_input_mode
            options = self.filter_blocks(self.routing_blocks, input_mode=inner_fn_output_mode)
            if prerouting_fn['fn'].__name__ == 'identity':
                options = self.filter_blocks(options, exclude_module='identity')

            if len(inner_fn['output_shape']) == 3:
                # check for perfect square
                if sqrt(inner_fn['output_shape'][1]) % 1 != 0:
                    options = self.filter_blocks(options, exclude_module='col2im')

            if len(inner_fn['output_shape']) == 4:
                H, W = inner_fn['output_shape'][-2], inner_fn['output_shape'][-1]
                options = [
                    block for block in options
                    if 'min_spatial_dim' not in block or min(H, W) >= block['min_spatial_dim']
                ]

            postrouting_fn = deepcopy(choice(options))

            inner_fn['input_mode'] = inner_fn['input_mode'] or inner_fn_input_mode
            inner_fn['output_mode'] = inner_fn['output_mode'] or inner_fn['input_mode']

            d = {
                'fn': routing_module,
                'children': {
                    'prerouting_fn': prerouting_fn,
                    'inner_fn': inner_fn,
                    'postrouting_fn': postrouting_fn
                },
                'input_mode': input_mode,
                'output_mode': postrouting_fn['output_mode'] or inner_fn['output_mode']
            }
            preserves_shape, preserves_nonhidden = self.preserves_shape(d, d['input_mode'])
            d['preserves_shape'] = preserves_shape
            d['preserves_nonhidden'] = preserves_nonhidden
        elif chosen_module.__name__ == 'repeat_module':
            n = choice([2, 4, 6])

            options = self.filter_blocks(
                self.shape_preserving_blocks,
                input_mode=input_mode,
                exclude_module='repeat_module'
            )
            options = [block for block in options if block['arch_depth'] * n <= self.max_arch_depth]

            inner_fn = choices(options, weights=self.get_block_probs(options))[0]
            inner_fn = [deepcopy(inner_fn) for _ in range(n)]

            for fn in inner_fn:
                fn['input_mode'] = fn['input_mode'] or input_mode
                fn['output_mode'] = fn['output_mode'] or fn['input_mode']

            d = {
                'fn': repeat_module,
                'children': {'inner_fn': inner_fn},
                'args': {'n': n},
                'preserves_shape': True,
                'preserves_nonhidden': True,
                'input_mode': input_mode,
                'output_mode': input_mode
            }
        elif chosen_module.__name__ == 'norm_module':
            options = self.filter_blocks(
                self.blocks + self.shape_preserving_blocks,
                input_mode=input_mode,
                exclude_module='norm_module'
            )
            indices = list(range(len(options)))

            done = False
            while not done:
                idx = choices(indices, weights=self.get_block_probs(indices))[0]
                inner_fn = deepcopy(options[idx])
                try:
                    shape = self.recurse_shape(inner_fn, input_shape)
                    if len(shape) == 4 and shape[2:] == (1, 1):
                        indices.remove(idx)
                        continue
                    done = True
                except:
                    indices.remove(idx)

            activation_fn = deepcopy(choice(self.activations))

            inner_fn['input_mode'] = inner_fn['input_mode'] or input_mode
            inner_fn['output_mode'] = inner_fn['output_mode'] or inner_fn['input_mode']

            d = {
                'fn': norm_module,
                'children': {'inner_fn': inner_fn, 'activation_fn': activation_fn},
                'preserves_shape': inner_fn['preserves_shape'],
                'input_mode': inner_fn['input_mode'],
                'output_mode': inner_fn['output_mode']
            }
            if inner_fn['preserves_nonhidden'] is None: # only happens for some linear layers
                d['preserves_nonhidden'] = inner_fn['preserves_nonhidden_' + input_mode]
            else:
                d['preserves_nonhidden'] = inner_fn['preserves_nonhidden']
        elif chosen_module.__name__ == 'skip_module':
            options = self.filter_blocks(
                self.shape_preserving_blocks,
                input_mode=input_mode,
                exclude_module='skip_module'
            )

            inner_fn = deepcopy(choices(options, weights=self.get_block_probs(options))[0])
            inner_fn['input_mode'] = inner_fn['input_mode'] or input_mode
            inner_fn['output_mode'] = inner_fn['output_mode'] or inner_fn['input_mode']

            d = {
                'fn': skip_module,
                'children': {'inner_fn': inner_fn},
                'preserves_shape': True,
                'preserves_nonhidden': True,
                'input_mode': inner_fn['input_mode'],
                'output_mode': inner_fn['output_mode']
            }
        elif chosen_module.__name__ == 'shape_restoring_module':
            options = [block for block in self.blocks if block['preserves_nonhidden'] in [True, None]]
            options = [block for block in options if block['preserves_nonhidden'] or block['preserves_nonhidden_' + input_mode]]
            options = self.filter_blocks(
                options,
                input_mode=input_mode,
                exclude_module='shape_restoring_module'
            )

            inner_fn = deepcopy(choices(options, weights=self.get_block_probs(options))[0])
            inner_fn['input_mode'] = inner_fn['input_mode'] or input_mode
            inner_fn['output_mode'] = inner_fn['output_mode'] or inner_fn['input_mode']
            d = {
                'fn': shape_restoring_module,
                'children': {'inner_fn': inner_fn},
                'preserves_shape': True,
                'preserves_nonhidden': True,
                'input_mode': inner_fn['input_mode'],
                'output_mode': inner_fn['output_mode']
            }
        else:
            raise Exception('Unknown module type.')

        return d

    def mutate(self, d, max_attempts=1000):
        is_valid = False
        attempts = 0
        while not is_valid:
            if attempts >= max_attempts:
                raise SearchSpaceSamplingError(
                    f'Failed to produce a valid mutation after {max_attempts} attempts.'
                )
            attempts += 1
            try:
                new_d, new_node, old_note = self._mutate(d)
                is_valid = self.validate(new_d)
            except DotProductSamplingError:
                pass
            except SearchSpaceSamplingError:
                pass
            except Exception as e:
                print('Mutation error:', e)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        return new_d

    def _mutate(self, d):
        d = deepcopy(d)

        self.num_nodes = 0
        self.recurse_num_nodes(d)

        node_id = randrange(self.num_nodes + 1)
        node = self.find_node(d, node_id)

        # Collect building blocks
        self.sample(
            input_shape=node['input_shape'],
            input_mode=node['input_mode'],
            num_iter=self.num_iter_mutation
        )

        done = False
        while not done:
            new_node = deepcopy(self._sample(input_shape=node['input_shape'], input_mode=node['input_mode']))
            done = (
                new_node['output_mode'] == node['output_mode']
                and new_node['preserves_shape'] == node['preserves_shape']
                and new_node['preserves_nonhidden'] == node['preserves_nonhidden']
            )

        d = self.replace_node(d, node_id, deepcopy(new_node))
        return d, new_node, deepcopy(node)

    def validate(self, d, input_shape=None):
        input_shape = input_shape or (
            self.input_shape if d['input_mode'] == 'im' else self.col_input_shape
        )
        arch_depth = self.recurse_arch_depth(d)
        if arch_depth > self.max_arch_depth:
            raise SearchSpaceSamplingError(
                f'Architecture depth {arch_depth} is too large.'
            )
        d['arch_depth'] = arch_depth

        arch_width = self.recurse_width(d)
        if arch_width > self.max_arch_width:
            raise SearchSpaceSamplingError(
                f'Architecture width {arch_width} is too large.'
            )
        d['arch_width'] = arch_width

        self.recurse_mode(d, d['input_mode'])
        self.recurse_shape(d, input_shape)
        self.num_nodes = 0
        self.recurse_num_nodes(d)
        self.recurse_tree_depth(d)

        num_params = self.recurse_num_params(d)
        if num_params == 0 or num_params > self.max_param_count:
            return False

        modules = self.compile(d)
        try:
            with torch.no_grad():
                modules(torch.zeros(1, *input_shape[1:], device=self.device))
        except torch.cuda.OutOfMemoryError:
            return False
        finally:
            del modules
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return True

    def recurse_mode(self, d, input_mode):
        d['input_mode'] = input_mode
        if d['fn'].__name__ == 'sequential_module':
            mode = self.recurse_mode(d['children']['first_fn'], input_mode)
            mode = self.recurse_mode(d['children']['second_fn'], mode)
        elif d['fn'].__name__ in ['branching_module', 'repeat_module']:
            inner_fns = d['children']['inner_fn']
            for fn in inner_fns:
                mode = self.recurse_mode(fn, input_mode)
        elif d['fn'].__name__ == 'routing_module':
            mode = self.recurse_mode(d['children']['prerouting_fn'], input_mode)
            mode = self.recurse_mode(d['children']['inner_fn'], mode)
            mode = self.recurse_mode(d['children']['postrouting_fn'], mode)
        elif d['fn'].__name__ in ['norm_module', 'skip_module', 'shape_restoring_module']:
            mode = self.recurse_mode(d['children']['inner_fn'], input_mode)
        elif 'im2col' in d['fn'].__name__:
            if input_mode != 'im':
                raise SearchSpaceSamplingError(
                    'im2col called with non-im input mode.'
                )
            mode = 'col'
        elif 'col2im' in d['fn'].__name__:
            if input_mode != 'col':
                raise SearchSpaceSamplingError(
                    'col2im called with non-col input mode.'
                )
            mode = 'im'
        elif 'conv' in d['fn'].__name__ and input_mode == 'col':
            raise SearchSpaceSamplingError(
                'Conv with col mode encountered.'
            )
        else:
            mode = input_mode

        d['output_mode'] = mode
        return d['output_mode']

    def recurse_shape(self, d, input_shape):
        d['input_shape'] = input_shape

        if d['fn'].__name__ == 'sequential_module':
            shape = self.recurse_shape(d['children']['first_fn'], input_shape)
            output_shape = self.recurse_shape(d['children']['second_fn'], shape)
            d['output_shape'] = output_shape
        elif d['fn'].__name__ == 'branching_module':
            inner_fns = d['children']['inner_fn']
            if d['children']['branching_fn'].__name__ == 'group_dim':
                dim = d['args']['split_dim']
                if input_shape[dim] % d['args']['n'] != 0:
                    raise SearchSpaceSamplingError(
                        f'Input shape {input_shape} is not divisible by {d['args']['n']} along dimension {dim}.'
                    )
                inner_fn_input_shape = list(input_shape)
                inner_fn_input_shape[dim] = input_shape[dim] // d['args']['n']
                inner_fn_input_shape = tuple(inner_fn_input_shape)
            else:
                inner_fn_input_shape = input_shape

            if d['args']['n'] == 2:
                self.recurse_shape(inner_fns[0], inner_fn_input_shape)
                self.recurse_shape(inner_fns[1], inner_fn_input_shape)
            else:
                self.recurse_shape(inner_fns[0], inner_fn_input_shape)
                for i in range(1, len(inner_fns)):
                    inner_fns[i] = deepcopy(inner_fns[0])

            if d['children']['aggregation_fn'].__name__ == 'add_tensors':
                if inner_fns[0]['output_shape'] != inner_fns[1]['output_shape']:
                    raise SearchSpaceSamplingError(
                        f'Incompatible shapes for addition: '
                        f'{inner_fns[0]['output_shape']} and '
                        f'{inner_fns[1]['output_shape']}.'
                    )
                d['output_shape'] = inner_fns[0]['output_shape']
            elif d['children']['aggregation_fn'].__name__ == 'cat_tensors':
                shape = list(inner_fns[0]['output_shape'])
                aggr_dim = d['args']['aggr_dim']
                if d['args']['n'] == 2:
                    other_dims = [i for i in range(1, len(shape)) if i != aggr_dim]
                    if any(
                        inner_fns[0]['output_shape'][i] != inner_fns[1]['output_shape'][i]
                        for i in other_dims
                    ):
                        raise SearchSpaceSamplingError(
                            f'Incompatible shapes for concatenation along dimension {aggr_dim}: '
                            f'{inner_fns[0]['output_shape']} and '
                            f'{inner_fns[1]['output_shape']}.'
                        )
                    shape[aggr_dim] += inner_fns[1]['output_shape'][aggr_dim]
                else:
                    shape[aggr_dim] = shape[aggr_dim] * d['args']['n']
                d['output_shape'] = tuple(shape)
            elif 'dot_product' in d['children']['aggregation_fn'].__name__:
                # (B, N, D) @ (B, D, M) -> (B, N, M)
                # (B, C, N, D) @ (B, C, D, M) -> (B, C, N, M)
                fn1 = inner_fns[0]
                fn2 = inner_fns[1]
                is_valid = all([
                    len(fn1['output_shape']) == len(fn2['output_shape']),
                    fn1['output_shape'][-1] == fn2['output_shape'][-2],
                    fn1['output_shape'][-3] == fn2['output_shape'][-3] # always true for col mode
                ])
                if not is_valid:
                    raise SearchSpaceSamplingError(
                        f'Incompatible shapes for dot product: {fn1['output_shape']} and {fn2['output_shape']}.'
                    )

                shape = list(inner_fns[0]['output_shape'])
                shape[-1] = inner_fns[1]['output_shape'][-1]
                d['output_shape'] = tuple(shape)
        elif d['fn'].__name__ == 'routing_module':
            shape = self.recurse_shape(d['children']['prerouting_fn'], input_shape)
            shape = self.recurse_shape(d['children']['inner_fn'], shape)
            d['output_shape'] = self.recurse_shape(d['children']['postrouting_fn'], shape)
        elif d['fn'].__name__ == 'repeat_module':
            self.recurse_shape(d['children']['inner_fn'][0], input_shape)
            for i in range(1, len(d['children']['inner_fn'])):
                d['children']['inner_fn'][i] = deepcopy(d['children']['inner_fn'][0])
            d['output_shape'] = d['children']['inner_fn'][-1]['output_shape']

            if d['output_shape'] != input_shape:
                raise SearchSpaceSamplingError(
                    f'Repeat module output shape {d['output_shape']} does not match input shape {input_shape}.'
                )
        elif d['fn'].__name__ == 'norm_module':
            d['output_shape'] = self.recurse_shape(d['children']['inner_fn'], input_shape)

            if len(d['output_shape']) == 4 and d['output_shape'][2:] == (1, 1):
                raise SearchSpaceSamplingError(
                    f'Invalid output shape {d['output_shape']} for norm module.'
                )
        elif d['fn'].__name__ == 'skip_module':
            d['output_shape'] = self.recurse_shape(d['children']['inner_fn'], input_shape)

            if d['output_shape'] != input_shape:
                raise SearchSpaceSamplingError(
                    f'Skip module output shape {d["output_shape"]} does not match input shape {input_shape}.'
                )
        elif d['fn'].__name__ == 'shape_restoring_module':
            self.recurse_shape(d['children']['inner_fn'], input_shape)
            d['output_shape'] = input_shape
        elif d['fn'].__name__ in ['linear_same', 'conv_same', 'identity', 'relu', 'softmax', 'learnable_positional_encoding']:
            d['output_shape'] = input_shape
            if 'linear' in d['fn'].__name__ or 'conv' in d['fn'].__name__:
                num_params = self.recurse_num_params(d)
                if num_params > self.max_param_count:
                    raise SearchSpaceSamplingError(
                        f'Number of parameters in {d['fn'].__name__} layer exceeds maximum.'
                    )
        elif 'linear' in d['fn'].__name__:
            d['output_shape'] = (*input_shape[:-1], d['fn'].keywords['out_features'])
            num_params = self.recurse_num_params(d)
            if num_params > self.max_param_count:
                raise SearchSpaceSamplingError(
                    'Number of parameters in linear layer exceeds maximum.'
                )
        elif 'conv' in d['fn'].__name__:
            if len(input_shape) != 4:
                raise SearchSpaceSamplingError(
                    f'recurse_shape, conv: called with non-image input shape {input_shape}.'
                )

            k, s, p = d['fn'].keywords['k'], d['fn'].keywords['s'], d['fn'].keywords['p']
            out_channels = d['fn'].keywords['out_channels']
            B, C_in, H_in, W_in = input_shape
            H_out = floor((H_in + 2 * p - k) / s + 1)
            W_out = floor((W_in + 2 * p - k) / s + 1)

            if H_out <= 0 or W_out <= 0:
                raise SearchSpaceSamplingError(
                    f'recurse_shape, conv: kernel size cannot be greater than input size. k={k}, p={p}, s={s}, H_in={H_in}, W_in={W_in}.'
                )
            d['output_shape'] = (B, out_channels, H_out, W_out)

            num_params = self.recurse_num_params(d)
            if num_params > self.max_param_count:
                raise SearchSpaceSamplingError(
                    'Number of parameters in conv layer exceeds maximum.'
                )
        elif 'im2col' in d['fn'].__name__:
            if len(input_shape) != 4:
                raise SearchSpaceSamplingError(
                    f'recurse_shape, im2col: called with non-image input shape {input_shape}.'
                )

            k, s, p = d['fn'].keywords['k'], d['fn'].keywords['s'], d['fn'].keywords['p']
            B, C, H, W = input_shape
            H_out = floor((H + 2 * p - k) / s + 1)
            W_out = floor((W + 2 * p - k) / s + 1)
            if H_out <= 0 or W_out <= 0:
                raise SearchSpaceSamplingError(
                    f'recurse_shape, im2col: kernel size cannot be greater than input size. k={k}, p={p}, s={s}, H={H}, W={W}.'
                )

            d['output_shape'] = (B, H_out * W_out, C * k * k)
        elif 'col2im' in d['fn'].__name__:
            if len(input_shape) != 3:
                raise SearchSpaceSamplingError(
                    f'recurse_shape, col2im: called with non-col input shape {input_shape}.'
                )

            hw = sqrt(input_shape[1])
            if hw % 1 != 0:
                raise SearchSpaceSamplingError(
                    f'recurse_shape, col2im: input shape {input_shape} is not a perfect square in spatial dimensions.'
                )

            d['output_shape'] = (input_shape[0], input_shape[2], int(hw), int(hw))
        elif d['fn'].__name__ == 'permute_col':
            if len(input_shape) != 3:
                raise SearchSpaceSamplingError(
                    f'recurse_shape, permute_col: called with non-col input shape {input_shape}.'
                )

            d['output_shape'] = (input_shape[0], input_shape[2], input_shape[1])
        elif d['fn'].__name__ == 'permute_im':
            if len(input_shape) != 4:
                raise SearchSpaceSamplingError(
                    f'recurse_shape, permute_im: called with non-im input shape {input_shape}.'
                )

            order = d['fn'].keywords['dims']
            d['output_shape'] = tuple(input_shape[i] for i in order)
        else:
            print(f'recurse_shape: unaccounted module {d['fn'].__name__}', flush=True)
            fn = d['fn'](input_shape=input_shape, device=self.device)
            if sum(p.numel() for p in fn.parameters()) > self.max_param_count:
                del fn
                torch.cuda.empty_cache()

                raise SearchSpaceSamplingError(
                    f'Number of parameters in module {d['fn'].__name__} exceeds maximum.'
                )
            dummy_input = torch.zeros((1, *input_shape[1:]), device=self.device)
            d['output_shape'] = (input_shape[0], *fn(dummy_input).shape[1:])

        return d['output_shape']

    def recurse_num_nodes(self, d):
        d['node_id'] = self.num_nodes

        if d['fn'].__name__ == 'sequential_module':
            self.num_nodes += 1
            self.recurse_num_nodes(d['children']['first_fn'])
            self.num_nodes += 1
            self.recurse_num_nodes(d['children']['second_fn'])
        elif d['fn'].__name__ in ['branching_module', 'repeat_module']:
            for inner_fn in d['children']['inner_fn']:
                self.num_nodes += 1
                self.recurse_num_nodes(inner_fn)
        elif d['fn'].__name__ in ['routing_module', 'norm_module', 'skip_module', 'shape_restoring_module']:
            self.num_nodes += 1
            self.recurse_num_nodes(d['children']['inner_fn'])
        else:
            pass

    def recurse_num_params(self, d):
        if d['fn'].__name__ == 'sequential_module':
            num_params = self.recurse_num_params(d['children']['first_fn'])
            num_params += self.recurse_num_params(d['children']['second_fn'])
        elif d['fn'].__name__ == 'branching_module':
            inner_fns = d['children']['inner_fn']
            if len(inner_fns) == 2:
                num_params = self.recurse_num_params(inner_fns[0])
                num_params += self.recurse_num_params(inner_fns[1])
            else:
                num_params = self.recurse_num_params(inner_fns[0]) * len(inner_fns)
        elif d['fn'].__name__ == 'repeat_module':
            num_params = self.recurse_num_params(d['children']['inner_fn'][0]) * d['args']['n']
        elif d['fn'].__name__ == 'norm_module':
            num_params = self.recurse_num_params(d['children']['inner_fn'])
            if len(d['output_shape']) in [2, 3]:
                num_params += d['output_shape'][-1] * 2
            elif len(d['output_shape']) == 4:
                num_params += d['output_shape'][1] * 2
        elif d['fn'].__name__ == 'shape_restoring_module':
            num_params = self.recurse_num_params(d['children']['inner_fn'])
            if len(d['output_shape']) in [2, 3]:
                num_params += d['output_shape'][-1] * d['children']['inner_fn']['output_shape'][-1] + d['output_shape'][-1]
            elif len(d['output_shape']) == 4:
                num_params += d['children']['inner_fn']['output_shape'][1] * d['output_shape'][1] + d['output_shape'][1]
        elif d['fn'].__name__ in ['routing_module', 'skip_module']:
            num_params = self.recurse_num_params(d['children']['inner_fn'])
        elif 'linear' in d['fn'].__name__:
            num_params = d['input_shape'][-1] * d['output_shape'][-1] + d['output_shape'][-1]
        elif 'conv' in d['fn'].__name__:
            num_params = (d['input_shape'][1] * d['fn'].keywords['k'] ** 2 + 1) * d['output_shape'][1]
        elif d['fn'].__name__ == 'learnable_positional_encoding':
            num_params = prod(d['input_shape'][1:])
        elif d['fn'].__name__ in ['identity', 'relu', 'softmax']:
            num_params = 0 
        else:
            raise SearchSpaceSamplingError(f'Unknown module {d['fn'].__name__}.')
        return num_params

    def recurse_tree_depth(self, d):
        if d['fn'].__name__ == 'sequential_module':
            d['depth'] = max(
                self.recurse_tree_depth(d['children']['first_fn']),
                self.recurse_tree_depth(d['children']['second_fn'])
            ) + 1
        elif d['fn'].__name__ in ['branching_module', 'repeat_module']:
            d['depth'] = max(
                self.recurse_tree_depth(inner_fn)
                for inner_fn in d['children']['inner_fn']
            ) + 1
        elif d['fn'].__name__ in ['routing_module', 'norm_module', 'skip_module', 'shape_restoring_module']:
            d['depth'] = self.recurse_tree_depth(d['children']['inner_fn']) + 1
        else:
            d['depth'] = 0
        return d['depth']

    def recurse_arch_depth(self, d, minimum=False):
        if d['fn'].__name__ == 'sequential_module':
            depth = self.recurse_arch_depth(d['children']['first_fn'], minimum)
            depth += self.recurse_arch_depth(d['children']['second_fn'], minimum)
        elif d['fn'].__name__ == 'branching_module':
            inner_fns = d['children']['inner_fn']
            if len(inner_fns) == 2:
                selection_fn = min if minimum else max
                depth = selection_fn(
                    self.recurse_arch_depth(inner_fns[0], minimum),
                    self.recurse_arch_depth(inner_fns[1], minimum)
                )
            else:
                depth = self.recurse_arch_depth(inner_fns[0], minimum)
        elif d['fn'].__name__ == 'repeat_module':
            depth = sum(self.recurse_arch_depth(fn, minimum) for fn in d['children']['inner_fn'])
        elif d['fn'].__name__ in ['routing_module', 'norm_module', 'skip_module', 'shape_restoring_module']:
            depth = self.recurse_arch_depth(d['children']['inner_fn'], minimum)
        elif 'linear' in d['fn'].__name__ or 'conv' in d['fn'].__name__:
            depth = 1
        else:
            depth = 0
        return depth

    def recurse_width(self, d):
        if d['fn'].__name__ == 'sequential_module':
            width = max(
                self.recurse_width(d['children']['first_fn']),
                self.recurse_width(d['children']['second_fn'])
            )
        elif d['fn'].__name__ == 'branching_module':
            inner_fns = d['children']['inner_fn']
            width = self.recurse_width(inner_fns[0])
            if len(inner_fns) == 2:
                width += self.recurse_width(inner_fns[1])
            else:
                width *= len(inner_fns)
        elif d['fn'].__name__ == 'repeat_module':
            width = self.recurse_width(d['children']['inner_fn'][0])
        elif d['fn'].__name__ in ['routing_module', 'norm_module', 'skip_module', 'shape_restoring_module']:
            width = self.recurse_width(d['children']['inner_fn'])
        else:
            width = int('linear' in d['fn'].__name__ or 'conv' in d['fn'].__name__)
        return width

    def find_node(self, d, node_id):
        if d['node_id'] == node_id:
            return d

        if d['fn'].__name__ == 'sequential_module':
            target_node = self.find_node(d['children']['first_fn'], node_id)
            if target_node is not None:
                return target_node

            target_node = self.find_node(d['children']['second_fn'], node_id)
            if target_node is not None:
                return target_node

        if d['fn'].__name__ in ['branching_module', 'repeat_module']:
            for inner_fn in d['children']['inner_fn']:
                target_node = self.find_node(inner_fn, node_id)
                if target_node is not None:
                    return target_node

        if d['fn'].__name__ in ['routing_module', 'norm_module', 'skip_module', 'shape_restoring_module']:
            target_node = self.find_node(d['children']['inner_fn'], node_id)
            if target_node is not None:
                return target_node

    def replace_node(self, d, node_id, new_node):
        if d['node_id'] == node_id:
            return new_node

        if d['fn'].__name__ == 'sequential_module':
            d['children']['first_fn'] = self.replace_node(
                d['children']['first_fn'], node_id, new_node,
            )
            d['children']['second_fn'] = self.replace_node(
                d['children']['second_fn'], node_id, new_node,
            )
        elif d['fn'].__name__ == 'branching_module':
            if len(d['children']['inner_fn']) == 2:
                d['children']['inner_fn'][0] = self.replace_node(
                    d['children']['inner_fn'][0], node_id, new_node
                )
                d['children']['inner_fn'][1] = self.replace_node(
                    d['children']['inner_fn'][1], node_id, new_node
                )
            else:
                for inner_fn in d['children']['inner_fn']:
                    if self.find_node(inner_fn, node_id) is not None:
                        inner_fn = self.replace_node(inner_fn, node_id, new_node)
                        for i in range(len(d['children']['inner_fn'])):
                            d['children']['inner_fn'][i] = deepcopy(inner_fn)
                        break
        elif d['fn'].__name__ == 'repeat_module':
            for inner_fn in d['children']['inner_fn']:
                if self.find_node(inner_fn, node_id) is not None:
                    inner_fn = self.replace_node(inner_fn, node_id, new_node)
                    for i in range(len(d['children']['inner_fn'])):
                        d['children']['inner_fn'][i] = deepcopy(inner_fn)
                    break
        elif d['fn'].__name__ in ['routing_module', 'norm_module', 'skip_module', 'shape_restoring_module']:
            d['children']['inner_fn'] = self.replace_node(
                d['children']['inner_fn'], node_id, new_node
            )

        return d

    def compile(self, d):
        if d['fn'].__name__ == 'sequential_module':
            return sequential_module(
                first_fn=self.compile(d['children']['first_fn']),
                second_fn=self.compile(d['children']['second_fn'])
            )
        elif d['fn'].__name__ == 'branching_module':
            return branching_module(
                branching_fn=d['children']['branching_fn'](
                    input_shape=d['input_shape'], **d['args']
                ),
                inner_fn=[self.compile(m) for m in d['children']['inner_fn']],
                aggregation_fn=d['children']['aggregation_fn'](
                    input_shape=d['input_shape'], **d['args']
                )
            )
        elif d['fn'].__name__ == 'routing_module':
            return routing_module(
                prerouting_fn=d['children']['prerouting_fn']['fn'](),
                inner_fn=self.compile(d['children']['inner_fn']),
                postrouting_fn=d['children']['postrouting_fn']['fn']()
            )
        elif d['fn'].__name__ == 'repeat_module':
            return repeat_module(
                inner_fn=[self.compile(m) for m in d['children']['inner_fn']]
            )
        elif d['fn'].__name__ == 'norm_module':
            return norm_module(
                inner_fn=self.compile(d['children']['inner_fn']),
                activation_fn=d['children']['activation_fn']['fn'](),
                output_shape=d['output_shape'],
                device=self.device
            )
        elif d['fn'].__name__ == 'skip_module':
            return skip_module(
                inner_fn=self.compile(d['children']['inner_fn'])
            )
        elif d['fn'].__name__ == 'shape_restoring_module':
            return shape_restoring_module(
                inner_fn=self.compile(d['children']['inner_fn']),
                inner_preserves_shape=d['children']['inner_fn']['preserves_shape'],
                input_shape=d['input_shape'],
                inner_output_shape=d['children']['inner_fn']['output_shape'],
                device=self.device
            )
        else:
            return d['fn'](input_shape=d['input_shape'], device=self.device)
