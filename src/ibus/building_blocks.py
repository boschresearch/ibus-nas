# Copyright (c) 2026 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0


from copy import deepcopy
from functools import partial
from itertools import product

from ibus.layers import (
    add_tensors,
    branching_module,
    cat_tensors,
    clone_tensor,
    col2im,
    conv,
    conv_same,
    dot_product,
    identity,
    im2col,
    learnable_positional_encoding,
    linear,
    linear_same,
    norm_module,
    permute_col,
    permute_im,
    relu,
    repeat_module,
    routing_module,
    scaled_dot_product,
    sequential_module,
    shape_restoring_module,
    skip_module,
    softmax,
)


def create_primitive_blocks():
    block_fns = []

    out_features = [16, 32, 64, 128, 256, 512, 1024, 2048]
    for out_f in out_features:
        new_func = partial(linear, out_features=out_f)
        new_func.__name__ = linear.__name__
        block_fns.append(new_func)

    conv_params = [
        dict(k=1, s=1, p=0),
        dict(k=1, s=2, p=0),
        dict(k=3, s=1, p=0),
        dict(k=3, s=1, p=1),
        dict(k=3, s=2, p=1),
        dict(k=5, s=1, p=2),
        dict(k=7, s=1, p=3),
        dict(k=7, s=2, p=3),
        dict(k=4, s=4, p=0),
        dict(k=8, s=8, p=0),
        dict(k=16, s=16, p=0)
    ]

    out_channels = [16, 32, 64, 128, 256, 512]
    for out_c, conv_param in product(out_channels, conv_params):
        new_func = partial(conv, out_channels=out_c, **conv_param)
        new_func.__name__ = conv.__name__
        block_fns.append(new_func)

    conv_same_params = [
        dict(k=1, s=1, p=0),
        dict(k=3, s=1, p=1),
        dict(k=5, s=1, p=2),
        dict(k=7, s=1, p=3)
    ]

    shape_preserving_block_fns = [linear_same]
    for conv_param in conv_same_params:
        new_func = partial(conv_same, **conv_param)
        new_func.__name__ = conv_same.__name__
        shape_preserving_block_fns.append(new_func)

    routing_blocks = [
        {'fn': identity, 'preserves_shape': True, 'input_mode': None, 'output_mode': None},
        {'fn': permute_col, 'preserves_shape': False, 'input_mode': 'col', 'output_mode': 'col'},
        {'fn': col2im, 'preserves_shape': False, 'input_mode': 'col', 'output_mode': 'im'}
    ]

    for conv_param in conv_params:
        new_func = partial(im2col, **conv_param)
        new_func.__name__ = im2col.__name__
        routing_blocks.append({
            'fn': new_func,
            'preserves_shape': False,
            'input_mode': 'im',
            'output_mode': 'col',
            'min_spatial_dim': conv_param['k'] - conv_param['p'] * 2
        })

    permute_dims = [
        (0, 1, 3, 2),
        (0, 2, 1, 3),
        (0, 2, 3, 1),
        (0, 3, 1, 2),
        (0, 3, 2, 1)
    ]

    for dims in permute_dims:
        new_func = partial(permute_im, dims=dims)
        new_func.__name__ = permute_im.__name__
        routing_blocks.append({
            'fn': new_func,
            'preserves_shape': False,
            'input_mode': 'im',
            'output_mode': 'im'
        })

    blocks = []
    for i, block_fn in enumerate(block_fns):
        block = {
            'fn': block_fn,
            'preserves_shape': False,
            'input_mode': 'im' if 'conv' in block_fn.__name__ else None,
            'output_mode': 'im' if 'conv' in block_fn.__name__ else None,
            'block_id': i,
            'depth': 0
        }
        if 'conv' in block_fn.__name__:
            params  = {key: block_fn.keywords[key] for key in ['k', 's', 'p']}
            block['preserves_nonhidden'] = params in conv_same_params
        if 'linear' in block_fn.__name__:
            block['preserves_nonhidden'] = None
            block['preserves_nonhidden_im'] = False
            block['preserves_nonhidden_col'] = True

        blocks.append(block)

    shape_preserving_blocks = []
    for i, block_fn in enumerate(shape_preserving_block_fns):
        shape_preserving_blocks.append({
            'fn': block_fn,
            'preserves_shape': True,
            'preserves_nonhidden': True,
            'input_mode': 'im' if 'conv' in block_fn.__name__ else None,
            'output_mode': 'im' if 'conv' in block_fn.__name__ else None,
            'block_id': i + len(blocks),
            'depth': 0
        })

    activations = []
    for fn in [identity, relu, softmax]:
        block = {
            'fn': fn,
            'preserves_shape': True,
            'preserves_nonhidden': True,
            'input_mode': None,
            'output_mode': None,
            'block_id': len(blocks) + len(shape_preserving_blocks),
            'depth': 0
        }
        shape_preserving_blocks.append(block)
        activations.append(deepcopy(block))

    shape_preserving_blocks.append({
        'fn': learnable_positional_encoding,
        'preserves_shape': True,
        'preserves_nonhidden': True,
        'input_mode': None,
        'output_mode': None,
        'block_id': len(blocks) + len(shape_preserving_blocks),
        'depth': 0
    })
    return blocks, shape_preserving_blocks, routing_blocks, activations


blocks, spb, routing_blocks, activations = create_primitive_blocks()

spbnames = []
for i, b in enumerate(spb):
    bname = b['fn'].__name__
    if 'conv' in b['fn'].__name__:
        bname += ''.join(f'{k}{v}' for k, v in b['fn'].keywords.items())
    spbnames.append(bname)

bnames = []
for b in blocks:
    if 'linear' in b['fn'].__name__:
        bname = f'{b["fn"].__name__}{b["fn"].keywords["out_features"]}'
    if 'conv' in b['fn'].__name__:
        bname = f'conv{b["fn"].keywords["out_channels"]}'
        bname += ''.join(f'{k}{v}' for k, v in b['fn'].keywords.items() if k != 'out_channels')
    bnames.append(bname)

# region ResNet
def resnet_stem(out_channels):
    return {
        'fn': sequential_module,
        'children': {
            'first_fn': {
                'fn': norm_module,
                'children': {
                    'inner_fn': deepcopy(blocks[bnames.index(f'conv{out_channels}k3s1p1')]),
                    'activation_fn': deepcopy(activations[1])
                },
                'preserves_shape': False,
                'preserves_nonhidden': True,
                'input_mode': 'im',
                'output_mode': 'im'
            },
            'second_fn': deepcopy(blocks[bnames.index(f'conv{out_channels}k3s2p1')])
        },
        'preserves_shape': False,
        'preserves_nonhidden': False,
        'input_mode': 'im',
        'output_mode': 'im'
    }

def resnet_block():
    return {
        'fn': sequential_module,
        'children': {
            'first_fn': {
                'fn': skip_module,
                'children': {'inner_fn': {
                    'fn': sequential_module,
                    'children': {
                        'first_fn': {
                            'fn': norm_module,
                            'children': {
                                'inner_fn': deepcopy(spb[spbnames.index('conv_samek3s1p1')]),
                                'activation_fn': deepcopy(activations[1])
                            },
                            'preserves_shape': True,
                            'preserves_nonhidden': True,
                            'input_mode': 'im',
                            'output_mode': 'im'
                        },
                        'second_fn': {
                            'fn': norm_module,
                            'children': {
                                'inner_fn': deepcopy(spb[spbnames.index('conv_samek3s1p1')]),
                                'activation_fn': deepcopy(activations[0])
                            },
                            'preserves_shape': True,
                            'preserves_nonhidden': True,
                            'input_mode': 'im',
                            'output_mode': 'im'
                        }
                    },
                    'preserves_shape': True,
                    'preserves_nonhidden': True,
                    'input_mode': 'im',
                    'output_mode': 'im'
                }},
                'preserves_shape': True,
                'preserves_nonhidden': True,
                'input_mode': 'im',
                'output_mode': 'im'
            },
            'second_fn': deepcopy(spb[spbnames.index('relu')])
        },
        'preserves_shape': True,
        'preserves_nonhidden': True,
        'input_mode': 'im',
        'output_mode': 'im',
        'name': 'resnet_block'
    }

def resnet_strided_block_branch_1(out_channels):
    return {
        'fn': sequential_module,
        'children': {
            'first_fn': {
                'fn': norm_module,
                'children': {
                    'inner_fn': deepcopy(blocks[bnames.index(f'conv{out_channels}k3s2p1')]),
                    'activation_fn': deepcopy(activations[1])
                },
                'preserves_shape': False,
                'preserves_nonhidden': False,
                'input_mode': 'im',
                'output_mode': 'im'
            },
            'second_fn': {
                'fn': norm_module,
                'children': {
                    'inner_fn': deepcopy(spb[spbnames.index('conv_samek3s1p1')]),
                    'activation_fn': deepcopy(activations[0])
                },
                'preserves_shape': True,
                'preserves_nonhidden': True,
                'input_mode': 'im',
                'output_mode': 'im'
            }
        },
        'preserves_shape': False,
        'preserves_nonhidden': False,
        'input_mode': 'im',
        'output_mode': 'im'
    }

def resnet_strided_block_branch_2(out_channels):
    return {
        'fn': norm_module,
        'children': {
            'inner_fn': deepcopy(blocks[bnames.index(f'conv{out_channels}k1s2p0')]),
            'activation_fn': deepcopy(activations[0])
        },
        'preserves_shape': False,
        'preserves_nonhidden': False,
        'input_mode': 'im',
        'output_mode': 'im'
    }

def resnet_strided_block(out_channels):
    return {
        'fn': sequential_module,
        'children': {
            'first_fn': {
                'fn': branching_module,
                'children': {
                    'branching_fn': clone_tensor,
                    'inner_fn': [
                        resnet_strided_block_branch_1(out_channels),
                        resnet_strided_block_branch_2(out_channels)
                    ],
                    'aggregation_fn': add_tensors
                },
                'args': {'n': 2},
                'preserves_shape': False,
                'preserves_nonhidden': False,
                'input_mode': 'im',
                'output_mode': 'im'
            },
            'second_fn': deepcopy(spb[spbnames.index('relu')])
        },
        'preserves_shape': False,
        'preserves_nonhidden': False,
        'input_mode': 'im',
        'output_mode': 'im',
        'name': 'resnet_strided_block'
    }

def resnet_bottleneck_block(out_channels):
    convs = {
        'fn': shape_restoring_module,
        'children': {'inner_fn': {
            'fn': sequential_module,
            'children': {
                'first_fn': {
                    'fn': norm_module,
                    'children': {
                        'inner_fn': deepcopy(blocks[bnames.index(f'conv{out_channels}k1s1p0')]),
                        'activation_fn': deepcopy(activations[1])
                    },
                    'preserves_shape': False,
                    'preserves_nonhidden': True,
                    'input_mode': 'im',
                    'output_mode': 'im'
                },
                'second_fn': {
                    'fn': norm_module,
                    'children': {
                        'inner_fn': deepcopy(blocks[bnames.index(f'conv{out_channels}k3s1p1')]),
                        'activation_fn': deepcopy(activations[1])
                    },
                    'preserves_shape': False,
                    'preserves_nonhidden': True,
                    'input_mode': 'im',
                    'output_mode': 'im'
                }
            },
            'preserves_shape': False,
            'preserves_nonhidden': True,
            'input_mode': 'im',
            'output_mode': 'im'
        }},
        'preserves_shape': True,
        'preserves_nonhidden': True,
        'input_mode': 'im',
        'output_mode': 'im'
    }

    return {
        'fn': sequential_module,
        'children': {
            'first_fn': {
                'fn': skip_module,
                'children': {'inner_fn': {
                    'fn': norm_module,
                    'children': {
                        'inner_fn': convs,
                        'activation_fn': deepcopy(activations[0])
                    },
                    'preserves_shape': True,
                    'preserves_nonhidden': True,
                    'input_mode': 'im',
                    'output_mode': 'im'
                },
                'preserves_shape': True,
                'preserves_nonhidden': True,
                'input_mode': 'im',
                'output_mode': 'im'
            }},
            'second_fn': deepcopy(spb[spbnames.index('relu')])
        },
        'preserves_shape': True,
        'preserves_nonhidden': True,
        'input_mode': 'im',
        'output_mode': 'im',
        'name': 'resnet_bottleneck_block'
    }

resnet18_blocks = {
    'fn': sequential_module,
    'children': {
        'first_fn': {
            'fn': sequential_module,
            'children': {
                'first_fn': {
                    'fn': sequential_module,
                    'children': {
                        'first_fn': resnet_block(),
                        'second_fn': resnet_block()
                    },
                    'preserves_shape': False,
                    'preserves_nonhidden': False,
                    'input_mode': 'im',
                    'output_mode': 'im'
                },
                'second_fn': {
                    'fn': sequential_module,
                    'children': {
                        'first_fn': resnet_strided_block(128),
                        'second_fn': resnet_block()
                    },
                    'preserves_shape': False,
                    'preserves_nonhidden': False,
                    'input_mode': 'im',
                    'output_mode': 'im'
                }
            },
            'preserves_shape': False,
            'preserves_nonhidden': False,
            'input_mode': 'im',
            'output_mode': 'im'
        },
        'second_fn': {
            'fn': sequential_module,
            'children': {
                'first_fn': {
                    'fn': sequential_module,
                    'children': {
                        'first_fn': resnet_strided_block(256),
                        'second_fn': resnet_block()
                    },
                    'preserves_shape': False,
                    'preserves_nonhidden': False,
                    'input_mode': 'im',
                    'output_mode': 'im'
                },
                'second_fn': {
                    'fn': sequential_module,
                    'children': {
                        'first_fn': resnet_strided_block(512),
                        'second_fn': resnet_block()
                    },
                    'preserves_shape': False,
                    'preserves_nonhidden': False,
                    'input_mode': 'im',
                    'output_mode': 'im'
                }
            },
            'preserves_shape': False,
            'preserves_nonhidden': False,
            'input_mode': 'im',
            'output_mode': 'im'
        }
    },
    'preserves_shape': False,
    'preserves_nonhidden': False,
    'input_mode': 'im',
    'output_mode': 'im'
}

resnet18 = {
    'fn': sequential_module,
    'children': {
        'first_fn': resnet_stem(64),
        'second_fn': resnet18_blocks
    },
    'preserves_shape': False,
    'preserves_nonhidden': False,
    'input_mode': 'im',
    'output_mode': 'im'
}
# endregion

# region ViT
norm_block = {
    'fn': norm_module,
    'children': {
        'inner_fn': deepcopy(spb[spbnames.index('identity')]),
        'activation_fn': deepcopy(activations[0])
    },
    'preserves_shape': True,
    'preserves_nonhidden': True,
    'input_mode': 'col',
    'output_mode': 'col',
    'name': 'norm_block'
}

norm_block_im = {
    'fn': norm_module,
    'children': {
        'inner_fn': deepcopy(spb[spbnames.index('identity')]),
        'activation_fn': deepcopy(activations[0])
    },
    'preserves_shape': True,
    'preserves_nonhidden': True,
    'input_mode': 'im',
    'output_mode': 'im',
    'name': 'norm_block_im'
}

Q = deepcopy(blocks[bnames.index('linear64')])
K = deepcopy(blocks[bnames.index('linear64')])
V = deepcopy(blocks[bnames.index('linear64')])

KT = {
    'fn': routing_module,
    'children': {
        'prerouting_fn': deepcopy(routing_blocks[0]),
        'inner_fn': K,
        'postrouting_fn': deepcopy(routing_blocks[1])
    },
    'preserves_shape': False,
    'preserves_nonhidden': False,
    'input_mode': 'col',
    'output_mode': 'col'
}

# QKT: [B, S, D], [B, D, S] -> [B, S, S]
QKT = {
    'fn': branching_module,
    'children': {
        'branching_fn': clone_tensor,
        'inner_fn': [Q, KT],
        'aggregation_fn': scaled_dot_product
    },
    'args': {'n': 2},
    'preserves_shape': False,
    'preserves_nonhidden': True,
    'input_mode': 'col',
    'output_mode': 'col',
    'name': 'QKT'
}

# softmaxQKT: [B, S, S] -> [B, S, S]
softmaxQKT = {
    'fn': sequential_module,
    'children': {'first_fn': QKT, 'second_fn': deepcopy(spb[spbnames.index('softmax')])},
    'preserves_shape': False,
    'preserves_nonhidden': True,
    'input_mode': 'col',
    'output_mode': 'col',
    'name': 'softmaxQKT'
}

# SDPA: [B, S, S], [B, S, D] -> [B, S, D]
sdpa = {
    'fn': branching_module,
    'children': {
        'branching_fn': clone_tensor,
        'inner_fn': [softmaxQKT, V],
        'aggregation_fn': dot_product
    },
    'args': {'n': 2},
    'preserves_shape': False,
    'preserves_nonhidden': True,
    'input_mode': 'col',
    'output_mode': 'col',
    'name': 'sdpa'
}

# Multi SDPA: [B, S, D] -> [B, S, 4*D]
multi_sdpa = {
    'fn': branching_module,
    'children': {
        'branching_fn': clone_tensor,
        'inner_fn': [deepcopy(sdpa) for _ in range(4)],
        'aggregation_fn': cat_tensors
    },
    'args': {'n': 4, 'aggr_dim': 2},
    'preserves_shape': False,
    'preserves_nonhidden': True,
    'input_mode': 'col',
    'output_mode': 'col',
    'name': 'multi_sdpa'
}

# MHA: [B, S, D] -> [B, S, D]
mha = {
    'fn': shape_restoring_module,
    'children': {'inner_fn': multi_sdpa},
    'preserves_shape': True,
    'preserves_nonhidden': True,
    'input_mode': 'col',
    'output_mode': 'col',
    'name': 'mha'
}

mha_skip = {
    'fn': skip_module,
    'children': {'inner_fn': {
        'fn': sequential_module,
        'children': {
            'first_fn': deepcopy(norm_block),
            'second_fn': mha
        },
        'preserves_shape': True,
        'preserves_nonhidden': True,
        'input_mode': 'col',
        'output_mode': 'col'
    }},
    'preserves_shape': True,
    'preserves_nonhidden': True,
    'input_mode': 'col',
    'output_mode': 'col',
    'name': 'mha_skip'
}

mlp = {
    'fn': shape_restoring_module,
    'children': {'inner_fn':  {
        'fn': sequential_module,
        'children': {
            'first_fn': deepcopy(blocks[bnames.index('linear2048')]),
            'second_fn': deepcopy(spb[spbnames.index('relu')])
        },
        'preserves_shape': False,
        'preserves_nonhidden': True,
        'input_mode': 'col',
        'output_mode': 'col'
    }},
    'preserves_shape': True,
    'preserves_nonhidden': True,
    'input_mode': 'col',
    'output_mode': 'col',
    'name': 'mlp'
}

mlp_skip = {
    'fn': skip_module,
    'children': {'inner_fn': {
        'fn': sequential_module,
        'children': {
            'first_fn': deepcopy(norm_block),
            'second_fn': mlp
        },
        'preserves_shape': True,
        'preserves_nonhidden': True,
        'input_mode': 'col',
        'output_mode': 'col'
    }},
    'preserves_shape': True,
    'preserves_nonhidden': True,
    'input_mode': 'col',
    'output_mode': 'col',
    'name': 'mlp_skip'
}

vit_block = {
    'fn': sequential_module,
    'children': {
        'first_fn': mha_skip,
        'second_fn': mlp_skip
    },
    'preserves_shape': True,
    'preserves_nonhidden': True,
    'input_mode': 'col',
    'output_mode': 'col',
    'name': 'vit_block'
}

vit_blocks = {
    'fn': repeat_module,
    'children': {'inner_fn': [deepcopy(vit_block) for _ in range(4)]},
    'args': {'n': 4},
    'preserves_shape': True,
    'preserves_nonhidden': True,
    'input_mode': 'col',
    'output_mode': 'col'
}

vit_patch_embedding = {
    'fn': sequential_module,
    'children': {
        'first_fn': {
            'fn': routing_module,
            'children': {
                'prerouting_fn': deepcopy(routing_blocks[11]),
                'inner_fn': deepcopy(blocks[bnames.index('linear512')]),
                'postrouting_fn': deepcopy(routing_blocks[0])
            },
            'preserves_shape': False,
            'preserves_nonhidden': False,
            'input_mode': 'im',
            'output_mode': 'col'
        },
        'second_fn': deepcopy(spb[spbnames.index('learnable_positional_encoding')])
    },
    'preserves_shape': False,
    'preserves_nonhidden': False,
    'input_mode': 'im',
    'output_mode': 'col',
    'name': 'vit_patch_embedding'
}

vit = {
    'fn': sequential_module,
    'children': {'first_fn': vit_patch_embedding, 'second_fn': vit_blocks},
    'preserves_shape': False,
    'preserves_nonhidden': False,
    'input_mode': 'im',
    'output_mode': 'col'
}
# endregion

# region MLP-Mixer
mixer_patch_embedding = {
    'fn': routing_module,
    'children': {
        'prerouting_fn': deepcopy(routing_blocks[11]),
        'inner_fn': deepcopy(blocks[bnames.index('linear512')]),
        'postrouting_fn': deepcopy(routing_blocks[0])
    },
    'preserves_shape': False,
    'preserves_nonhidden': False,
    'input_mode': 'im',
    'output_mode': 'col',
    'name': 'mixer_patch_embedding'
}

token_mixing_mlp = {
    'fn': shape_restoring_module,
    'children': {'inner_fn': {
        'fn': sequential_module,
        'children': {
            'first_fn': deepcopy(blocks[bnames.index('linear2048')]),
            'second_fn': deepcopy(spb[spbnames.index('relu')])
        },
        'preserves_shape': False,
        'preserves_nonhidden': True,
        'input_mode': 'col',
        'output_mode': 'col'
    }},
    'preserves_shape': True,
    'preserves_nonhidden': True,
    'input_mode': 'col',
    'output_mode': 'col',
    'name': 'mlp'
}

token_mixer = {
    'fn': routing_module,
    'children': {
        'prerouting_fn': deepcopy(routing_blocks[1]),
        'inner_fn': token_mixing_mlp,
        'postrouting_fn': deepcopy(routing_blocks[1])
    },
    'preserves_shape': True,
    'preserves_nonhidden': True,
    'input_mode': 'col',
    'output_mode': 'col',
    'name': 'token_mixer'
}

token_mixer_skip = {
    'fn': skip_module,
    'children': {'inner_fn': {
        'fn': sequential_module,
        'children': {
            'first_fn': deepcopy(norm_block),
            'second_fn': token_mixer
        },
        'preserves_shape': True,
        'preserves_nonhidden': True,
        'input_mode': 'col',
        'output_mode': 'col'
    }},
    'preserves_shape': True,
    'preserves_nonhidden': True,
    'input_mode': 'col',
    'output_mode': 'col',
    'name': 'token_mixer_skip'
}

channel_mixing_mlp = {
    'fn': shape_restoring_module,
    'children': {'inner_fn': {
        'fn': sequential_module,
        'children': {
            'first_fn': deepcopy(blocks[bnames.index('linear2048')]),
            'second_fn': deepcopy(spb[spbnames.index('relu')])
        },
        'preserves_shape': False,
        'preserves_nonhidden': True,
        'input_mode': 'col',
        'output_mode': 'col'
    }},
    'preserves_shape': True,
    'preserves_nonhidden': True,
    'input_mode': 'col',
    'output_mode': 'col',
    'name': 'mlp'
}

channel_mixer_skip = {
    'fn': skip_module,
    'children': {'inner_fn': {
        'fn': sequential_module,
        'children': {
            'first_fn': deepcopy(norm_block),
            'second_fn': channel_mixing_mlp
        },
        'preserves_shape': True,
        'preserves_nonhidden': True,
        'input_mode': 'col',
        'output_mode': 'col'
    }},
    'preserves_shape': True,
    'preserves_nonhidden': True,
    'input_mode': 'col',
    'output_mode': 'col',
    'name': 'channel_mixer_skip'
}

mixer_block = {
    'fn': sequential_module,
    'children': {
        'first_fn': token_mixer_skip,
        'second_fn': channel_mixer_skip
    },
    'preserves_shape': True,
    'preserves_nonhidden': True,
    'input_mode': 'col',
    'output_mode': 'col',
    'name': 'mixer_block'
}

mixer_blocks = {
    'fn': sequential_module,
    'children': {
        'first_fn': {
            'fn': repeat_module,
            'children': {'inner_fn': [deepcopy(mixer_block) for _ in range(4)]},
            'args': {'n': 4},
            'preserves_shape': True,
            'preserves_nonhidden': True,
            'input_mode': 'col',
            'output_mode': 'col'
        },
        'second_fn': {
            'fn': repeat_module,
            'children': {'inner_fn': [deepcopy(mixer_block) for _ in range(4)]},
            'args': {'n': 4},
            'preserves_shape': True,
            'preserves_nonhidden': True,
            'input_mode': 'col',
            'output_mode': 'col'
        }
    },
    'preserves_shape': True,
    'preserves_nonhidden': True,
    'input_mode': 'col',
    'output_mode': 'col'
}

mlp_mixer = {
    'fn': sequential_module,
    'children': {'first_fn': mixer_patch_embedding, 'second_fn': mixer_blocks},
    'preserves_shape': False,
    'preserves_nonhidden': False,
    'input_mode': 'im',
    'output_mode': 'col'
}
# endregion

architectures = {
    'resnet18': resnet18,
    'vit': vit,
    'mlp_mixer': mlp_mixer
}

named_blocks = {
    'resnet_block': resnet_block(),
    'resnet_strided_block': resnet_strided_block(128),
    'resnet_bottleneck_block': resnet_bottleneck_block(128),
    'vit_patch_embedding': vit_patch_embedding,
    'norm_block': norm_block,
    'mlp': mlp,
    'mlp_skip': mlp_skip,
    'QKT': QKT,
    'softmaxQKT': softmaxQKT,
    'sdpa': sdpa,
    'multi_sdpa': multi_sdpa,
    'mha': mha,
    'mha_skip': mha_skip,
    'vit_block': vit_block,    
    'mixer_patch_embedding': mixer_patch_embedding,
    'channel_mixing_mlp': channel_mixing_mlp,
    'channel_mixer_skip': channel_mixer_skip,
    'token_mixing_mlp': token_mixing_mlp,
    'token_mixer': token_mixer,
    'token_mixer_skip': token_mixer_skip,
    'mixer_block': mixer_block,
}