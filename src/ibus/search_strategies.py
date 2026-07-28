# Copyright (c) 2026 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

# Based on https://github.com/linusericsson/einspace licensed under MIT License.
# cf. 3rd-party-licenses.txt in root directory.
# Modified by Bosch Research and for the IBUS project.


import gc
import traceback
import os
import sys

import torch

from collections import deque
from copy import deepcopy
from os.path import exists, join
from pickle import dump, load
from random import choice, sample
from time import time
from itertools import cycle

from ibus.utils import (
    ArchitectureCompilationError,
    SearchSpaceSamplingError,
    millify,
    mem_usage
)


class Individual(object):
    """A class representing a model containing an architecture, its modules and its accuracy."""

    def __init__(
        self,
        id,
        parent_id,
        arch=None,
        accuracy=None,
        num_parameters=None,
        age=0,
        hpo_dict=None,
        num_mutations=0,
        name=None,
        full_duration=None
    ):
        self.id = id
        self.parent_id = parent_id
        self.arch = arch
        self.accuracy = accuracy
        self.age = age
        self.hpo_dict = hpo_dict
        self.num_mutations = num_mutations
        self.name = name
        self.full_duration = full_duration

        self.alive = True

        self.feature_shape = arch["output_shape"]
        self.num_parameters = num_parameters

    def get_descriptor(self):
        # return a simple vector representation of the individual including all numerical features
        return [
            self.feature_shape[1],
            self.num_parameters,
        ]

    def get_named_descriptor(self):
        # return a simple vector representation of the individual including all numerical features
        named_descriptor = {
            "feature_shape": self.feature_shape[1],
            "num_parameters": self.num_parameters
        }
        # named_descriptor.update(recurse_count_nodes(self.arch, self.nodes))
        return named_descriptor

    def __repr__(self):
        return (
            f"Individual("
            f"accuracy={self.accuracy}, "
            f"feature_shape={self.feature_shape}, "
            f"num_parameters={millify(self.num_parameters)})"
        )


class Population(deque):
    def __init__(self, individuals):
        self.individuals = individuals

    def __repr__(self):
        return f"Population(individuals={self.individuals})"

    def __len__(self):
        return len(self.individuals)

    def __getitem__(self, idx):
        return self.individuals[idx]

    def __setitem__(self, idx, value):
        self.individuals[idx] = value

    def append(self, individual):
        self.individuals.append(individual)

    def popleft(self):
        individual = self.individuals.pop(0)
        individual.alive = False

    def max(self, key):
        return max(self.individuals, key=key)

    def sample(self, k):
        return choice(self.individuals, k=k)

    def extend(self, individuals):
        self.individuals.extend(individuals)

    def sort(self, key):
        self.individuals.sort(key=key)

    def __iter__(self):
        return iter(self.individuals)

    def __next__(self):
        return next(self.individuals)

    def __contains__(self, item):
        return item in self.individuals

    def index(self, item):
        return self.individuals.index(item)

    def remove(self, item):
        self.individuals.remove(item)

    def tournament_selection(self, k, key):
        return max(sample(self.individuals, k), key=key)

    def age(self):
        for individual in self.individuals:
            individual.age += 1

    def tolist(self):
        return self.individuals


class RegularisedEvolution:
    def __init__(
        self,
        search_space,
        evaluation_fn,
        history_size,
        population_size,
        tournament_sample_size,
        save_name,
        results_dir='results',
        continue_search=False,
        architecture_seed=None,  # list of architectures to start with
        architecture_seed_names=None,
        update_population=True, # if True, the population will be updated
        fitness="val_score"
    ):
        """Algorithm for regularized evolution (i.e. aging evolution).

        Follows "Algorithm 1" in Real et al. "Regularized Evolution for Image
        Classifier Architecture Search".

        Args:
        num_samples: the number of cycles the algorithm should run for.
        population_size: the number of individuals to keep in the population.
        sample_size: the number of individuals that should participate in each
            tournament.

        Returns:
        history: a list of `Model` instances, representing all the models computed
            during the evolution experiment.
        """
        self.search_space = search_space
        self.evaluation_fn = evaluation_fn
        self.history_size = history_size
        self.population_size = population_size
        self.tournament_sample_size = tournament_sample_size
        self.save_name = save_name
        self.results_dir = results_dir
        self.architecture_seed = architecture_seed or []
        self.architecture_seed_names = architecture_seed_names or []
        self.update_population = update_population
        self.fitness = fitness

        if continue_search:
            if exists(join(self.results_dir, self.save_name + ".pkl")):
                print(join(self.results_dir, self.save_name + ".pkl"))
                with open(join(self.results_dir, self.save_name + ".pkl"), "rb") as file:
                    self.history = Population(load(file))
                print(
                    f"Continuing search from previous results at {self.save_name}.",
                    flush=True,
                )
                # try:
                #     self.population = Population(
                #         [individual for individual in self.history if individual.alive]
                #     )
                #     print(f"Loaded {len(self.population)} alive individuals from previous search.", flush=True)
                # except:
                # print("No alive individuals in the population. Loading legacy way.", flush=True)
                if self.update_population:
                    self.population = Population(
                        self.history[-self.population_size:]
                    )
                else:
                    self.population = Population(
                        self.history[:self.population_size]
                    )
                print(
                    f"Loaded {len(self.population)} alive individuals from previous search.",
                    flush=True,
                )
            else:
                self.history = Population([])
                self.population = Population([])
                print(
                    f"No previous results found at {self.save_name}. Starting new search.",
                    flush=True,
                )
        else:
            self.population = Population([])
            self.history = Population([])

    def create_and_evaluate_individual(
        self, architecture, modules, id, parent_id
    ):
        best_model = self.evaluation_fn(architecture, modules)
        individual = Individual(id, parent_id, architecture)
        individual.accuracy = best_model.get("val_score", None)
        individual.num_parameters = sum([p.numel() for p in modules.parameters()])
        individual.fitness = best_model[self.fitness]
        individual.train_losses = best_model.get("train_losses", None)
        individual.val_scores = best_model.get("val_scores", None)
        individual.duration = best_model["duration"]
        individual.hpo_dict = {
            key: best_model[key]
            for key in ["lr", "momentum", "weight_decay", "epoch"]
        }
        return individual

    def new_individual(self, iteration, mode="sample"):
        id = iteration
        if mode == "seed":
            if len(self.architecture_seed) > 0:
                print(
                    f"Creating individual {len(self.history) + 1} from architecture seed",
                    flush=True,
                )
                pre_architecture = self.architecture_seed.pop(0)
                pre_architecture_name = self.architecture_seed_names.pop(0)
                try:
                    architecture = self.search_space.recurse_state(
                        pre_architecture,
                        input_shape=self.search_space.input_shape,
                        input_mode=self.search_space.input_mode,
                    )
                    parent_id = None
                except Exception as e:
                    print(
                        f"Error while creating individual from seed: {e}",
                        flush=True,
                    )
                    self.architecture_seed.append(pre_architecture)
                    self.architecture_seed_names.append(pre_architecture_name)
            else:
                print(
                    f"No more architectures in seed. Sampling individual {len(self.history) + 1}",
                    flush=True,
                )
                mode == "sample"
        if mode == "sample":
            architecture = self.search_space.sample()
            pre_architecture_name = None
            parent_id = None
        elif mode == "mutate":
            parent = self.population.tournament_selection(
                k=self.tournament_sample_size, key=lambda i: i.fitness
            )
            print("Parent:", parent.id, flush=True)
            # architecture, new_node, old_note = self.search_space.mutate(parent.arch)
            architecture = self.search_space.mutate(parent.arch)
            pre_architecture_name = None
            try:
                parent_id = parent.id
            except:
                # legacy version
                parent_id = None

        modules = self.search_space.compile(architecture)
        individual = self.create_and_evaluate_individual(
            architecture, modules, id, parent_id
        )
        individual.name = pre_architecture_name

        if mode == "mutate":
            individual.num_mutations = parent.num_mutations + 1
            # individual.new_node = new_node
            # individual.old_node = old_note

        del modules
        return individual

    def search(self):
        """Perform regularised evolution"""
        print("############################################")
        if self.update_population:
            print("Started searching with Regularised Evolution")
        else:
            print("Started searching with Random Mutation")
        print("############################################")

        # Initialize the population with random models.
        while len(self.population) < self.population_size:
            # sleep(3)
            print(f"\nTraining architecture {len(self.history) + 1}", flush=True)
            try:
                if len(self.architecture_seed) > 0:
                    population_seed = []
                    while len(self.architecture_seed) > 0:
                        individual = self.new_individual(
                            len(self.history), mode="seed"
                        )
                        print(individual)
                        population_seed.append(individual)

                    for i, individual in zip(range(self.population_size), cycle(population_seed)):
                        print(
                            f"Adding individual {len(self.history)} to population: {individual}"
                        )
                        clone = deepcopy(individual)
                        clone.id = i % len(population_seed)
                        self.population.append(clone)
                        self.history.append(clone)
                    print("Seed population created.")
                else:
                    start_time = time()
                    individual = self.new_individual(
                        len(self.history), mode="sample"
                    )
                    individual.full_duration = time() - start_time
                    print("Full duration:", individual.full_duration, flush=True)
                    
                    self.population.append(individual)
                    self.history.append(individual)
                    print(individual)
            except ArchitectureCompilationError as e:
                print(
                    f"ArchitectureCompilationError while creating the population at iteration {len(self.history) + 1}: {e}",
                    flush=True,
                )
            except SearchSpaceSamplingError as e:
                print(
                    f"SearchSpaceSamplingError while creating the population at iteration {len(self.history) + 1}: {e}",
                    flush=True,
                )
            except TimeoutError as e:
                print(
                    f"TimeoutError while creating the population at iteration {len(self.history) + 1}: {e}",
                    flush=True,
                )
            except Exception as e:
                print(
                    f"Error while creating the population at iteration {len(self.history) + 1}: {e}",
                    flush=True,
                )

            # Save history
            with open(join(self.results_dir, self.save_name + ".pkl"), "wb") as file: 
                dump(self.history.tolist(), file)
            
            # track memory usage
            gc.collect()
            torch.cuda.empty_cache()
            mem_usage()

        print(f"Created an initial population of {len(self.population)} architectures.")
        mem_usage()

        # Carry out evolution in cycles. Each cycle produces a model and removes
        # another.
        start_time = time()
        while len(self.history) < self.history_size:
            # Create and evaluate new individuals via mutation.
            print(f"\nTraining architecture {len(self.history) + 1}", flush=True)
            try:
                child = self.new_individual(len(self.history), mode="mutate")
                child.full_duration = time() - start_time
                print("Full duration:", child.duration, flush=True)

                torch.cuda.empty_cache()
                gc.collect()

                # check if the updated history can be saved
                history_ = deepcopy(self.history.individuals)
                history_.append(child)
                with open(join(self.results_dir, self.save_name + ".pkl"), "wb") as file:
                    dump(history_, file)

                if self.update_population:
                    self.population.append(child)
                self.history.append(child)
                print(child, flush=True)
                start_time = time()
            except Exception as e:
                print(e, flush=True)
                if "MemoryError" in str(e):
                    with open(join(self.results_dir, self.save_name + ".pkl"), "wb") as file:
                        dump(self.history.tolist(), file)
                    print(traceback.format_exc(), flush=True)
            # Age each induvidual in the population by 1
            self.population.age()
            if self.update_population:
                # kill oldest individuals
                while len(self.population) > self.population_size:
                    self.population.popleft()

            # track memory usage
            torch.cuda.empty_cache()
            gc.collect()
            memory_usage = mem_usage()

            # # Save history
            # try:
            #     with open(join("results", self.save_name + ".pkl"), "wb") as file:
            #         dump(self.history.tolist(), file)
            # except Exception as e:
            #     print(f"Error while saving history: {e}", flush=True)
            if memory_usage > 30:
                print("Memory usage exceeded the limit. Restarting run.")
                os.execv(sys.executable, ["python"] + sys.argv)

        return self.history
