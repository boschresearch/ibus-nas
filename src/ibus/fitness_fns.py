# Copyright (c) 2026 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

# Based on https://github.com/linusericsson/einspace licensed under MIT License.
# cf. 3rd-party-licenses.txt in root directory.
# Modified by Bosch Research and for the IBUS project.

from random import random
from ibus.trainers import Trainer


def val_accuracy(model, train_loader, val_loader, config, device):
    trainer = Trainer(
        model,
        device=device,
        train_dataloader=train_loader,
        valid_dataloader=val_loader,
        test_dataloader=None,
        config=config,
        logger=None,
    )
    best = trainer.train()
    return best


def random_accuracy(model, train_loader, val_loader, config, device):
    stats = {'val_score': random(), 'duration': 0, 'epoch': None}

    for key in ['lr', 'momentum', 'weight_decay']:
        stats[key] = config[key]
    return stats


fitness_fns = {'val_accuracy': val_accuracy, 'random_accuracy': random_accuracy}
