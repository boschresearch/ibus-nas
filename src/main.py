# Copyright (c) 2026 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

# Based on https://github.com/linusericsson/einspace licensed under MIT License.
# cf. 3rd-party-licenses.txt in root directory.
# Modified by Bosch Research and for the IBUS project.


import os
import resource
import json
import yaml

import torch

from argparse import ArgumentParser
from pprint import pprint

from ibus.data import get_data_loaders
from ibus.fitness_fns import fitness_fns
from ibus.network import Network
from ibus.search_spaces import IBUS
from ibus.search_strategies import RegularisedEvolution
from ibus.trainers import Trainer
from ibus.utils import get_exp_name, set_seed


def parse_args():
    parser = ArgumentParser()
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--config', type=str)
    parser.add_argument('--fitness_fn', type=str)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--population_size', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--experiment_type', type=str)
    parser.add_argument('--train_mode', type=str, nargs='+')
    parser.add_argument('--use_prior_blocks', action='store_true')
    parser.add_argument('--index', type=int, default=0)
    return parser.parse_args()


def get_config(args):
    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.Loader)

    for key, value in config.items():
        if value == 'None':
            config[key] = None

    args_dict = {k: v for k, v in vars(args).items() if v is not None}
    config.update(args_dict)

    if 'train_mode' not in config:
        config['train_mode'] = ['train', 'val']
    
    return config


def main():
    args = parse_args()
    config = get_config(args)
    pprint(config)

    if 'cuda' in config['device'] and not torch.cuda.is_available():
        raise ValueError('CUDA device specified but not available.')
    device = config['device']

    set_seed(config['seed'])

    (
        original_train_loader,
        original_val_loader,
        original_trainval_loader,
        original_test_loader
    ) = get_data_loaders(
        dataset=config['dataset'],
        batch_size=config['batch_size'],
        image_size=config['image_size'],
        load_in_gpu=config['load_in_gpu'],
        device=device
    )
    if config['train_mode'][0] == 'train':
        train_loader = original_train_loader
    elif config['train_mode'][0] == 'trainval':
        train_loader = original_trainval_loader
    if config['train_mode'][1] == 'val':
        val_loader = original_val_loader
    elif config['train_mode'][1] == 'test':
        val_loader = original_test_loader

    search_space = IBUS(
        input_shape=(
            config['batch_size'],
            config['channels'],
            *config['image_size']
        ),
        input_mode=config['input_mode'],
        module_probs_=config['module_probs'],
        use_prior_blocks=config['use_prior_blocks'],
        use_convs=config.get('use_convs', True),
        max_param_count=config['max_param_count'],
        device=device
    )

    exp_type = config.get('exp_type')
    results_dir = f'results_{exp_type}' if exp_type else 'results'
    os.makedirs(f'{results_dir}/test', exist_ok=True)

    exp_name = get_exp_name(**config)
    print('Exp. name:', exp_name)

    def evaluation_fn(architecture, modules):
        model = Network(
            modules,
            architecture['output_shape'],
            config['num_classes'],
            config
        )

        fitness_fn = fitness_fns[config['fitness_fn']]
        stats = fitness_fn(model, train_loader, val_loader, config, device)
        return stats

    search_strategy = RegularisedEvolution(
        search_space=search_space,
        evaluation_fn=evaluation_fn,
        history_size=config['history_size'],
        population_size=config['population_size'],
        tournament_sample_size=config['tournament_sample_size'],
        save_name=exp_name,
        results_dir=results_dir,
        continue_search=config['continue_search'],
        update_population=True
    )

    history = search_strategy.search()

    best_individual = sorted(history, key=lambda i: i.accuracy, reverse=True)[config['index']]
 
    print(f'Re-training and testing architecture {best_individual.id}.', end=' ')
    print(f'It achieved {best_individual.accuracy:.2f}% on the validation set.')

    best_model = Network(
        search_space.compile(best_individual.arch),
        best_individual.arch['output_shape'],
        config['num_classes'],
        config
    )
    config['lr'] = best_individual.hpo_dict['lr']
    config['momentum'] = best_individual.hpo_dict['momentum']
    config['weight_decay'] = best_individual.hpo_dict['weight_decay']
    config['epochs'] = config['test_epochs']

    trainer = Trainer(
        best_model,
        device=device,
        train_dataloader=original_trainval_loader,
        valid_dataloader=None,
        test_dataloader=original_test_loader,
        config=config,
        logger=None
    )

    try:
        best = trainer.train()
        print(f'Best accuracy: {best["val_score"]} at epoch {best["epoch"]}')
    except Exception as e:
        print(f'Error during training: {e}')

    config['test_accuracy'] = best['val_score']
    with open(f'{results_dir}/test/{exp_name}.json', 'w') as f:
        json.dump(config, f, indent=4)


if __name__ == '__main__':
    # sometimes the search can exceed the available RAM, so we set a limit of, e.g., 31 GB,
    # to prevent the process from crashing.
    max_memory = 63 * 1024 ** 3
    resource.setrlimit(resource.RLIMIT_AS, (max_memory, max_memory))

    main()
