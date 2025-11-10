import os
import sys
import time
import pickle
import random
import numpy as np
import math
from typing import Dict, List, Any, Optional, Tuple
from collections import Counter
from scipy.stats import beta as beta_dist
from dse import Explorer
from config import FLAGS
from os.path import join
from parameter import gen_key_from_design_point
from result import Result
from math import ceil
from torch_geometric.loader import DataLoader
from copy import deepcopy

class LatticeExplorer(Explorer):


    def __init__(self, path_kernel: str, kernel_name: str, path_graph: str,
                 run_dse: bool = True, prune_invalid: bool = False,
                 point: Optional[Dict[str, Any]] = None):

        

        super().__init__(path_kernel, kernel_name, path_graph, False, prune_invalid)
        

        if 'evaluate' not in self.config:
            self.config['evaluate'] = {}
        
        self.config['evaluate']['max-util'] = {
            'BRAM': 0.8,
            'DSP': 0.8,
            'LUT': 0.8,
            'FF': 0.8
        }
        self.max_exploration_points = self.max_explored_point

        self.initial_sampling_size = getattr(FLAGS, 'lattice_initial_samples', 50)
        self.sphere_radius = getattr(FLAGS, 'lattice_sphere_radius', 0.5)
        self.max_iterations = getattr(FLAGS, 'lattice_max_iterations', 50)
        self.timeout = getattr(FLAGS, 'lattice_timeout', 3600)
        self.quality_history = {} 

        self.adaptive_beta = True
        self.beta_alpha = 0.5
        self.beta_beta = 0.5
        self.beta_update_rate = 0.05
        

        self.exploration_strategies = [
            'pareto_based',
            'random_jump',
            'density_based',
        ]
        self.strategy_weights = [0.6, 0.2, 0.2]
        

        self._initialize_design_space_params()
        

        self.explored_configs = []
        self.pareto_frontier = []
        self.adrs_evolution = []
        self.max_distance = self._calculate_max_distance()
        

        self.config_performance = {}
        self.exploration_density = {}
        self.performance_gradient = {}
        

        self.iteration_history = []
        self.radius_history = []
        self.strategy_usage = Counter()
        

        self.reference_result = None
        

        

        if run_dse:
            self.run()
            self._save_results()
        else:
            if point is not None:
                results = self.get_results([point])
                if results and len(results) > 0:
                    attrs = vars(results[0])
                    self.log.info(', '.join("%s: %s" % item for item in attrs.items()))


    def _initialize_design_space_params(self):

        self.param_names = list(self.ds.keys())
        self.param_options = {}
        self.discretized_descriptor = []

        for param_name in self.param_names:

            options = self.gen_options({p: self.ds[p].default for p in self.param_names}, param_name)
            
            if not options:
                options = [1, 2, 4, 8, 16]
            

            types = set(type(opt) for opt in options)
            if len(types) > 1:

                try:
                    options = [float(opt) for opt in options]
                except (ValueError, TypeError):

                    print(f"Warning: Parameter {param_name} has mixed types in options")
            
            self.param_options[param_name] = options
            
            if len(options) > 1:
                if all(isinstance(opt, (int, float)) for opt in options):
                    step_size = (options[-1] - options[0]) / (len(options) - 1)
                else:
                    step_size = 1.0
            else:
                step_size = 1.0
            
            self.discretized_descriptor.append((options, step_size))

    def _calculate_max_distance(self) -> float:

        max_dist = 0
        for options, _ in self.discretized_descriptor:
            if len(options) > 1:
                if all(isinstance(opt, (int, float)) for opt in options):
                    max_dist += (options[-1] - options[0]) ** 2
                else:
                    max_dist += (len(options) - 1) ** 2
        return math.sqrt(max_dist)

    def _calculate_distance(self, config1: List[float], config2: List[float]) -> float:

        dist = 0
        for i in range(len(config1)):
            options, _ = self.discretized_descriptor[i]
            if len(options) > 1:

                val1, val2 = config1[i], config2[i]
                

                if type(val1) != type(val2):

                    try:
                        val1 = float(val1)
                        val2 = float(val2)
                    except (ValueError, TypeError):

                        try:
                            idx1 = options.index(val1) if val1 in options else 0
                            idx2 = options.index(val2) if val2 in options else 0
                            normalized_dist = (idx1 - idx2) / max(len(options) - 1, 1)
                            dist += normalized_dist **2
                            continue
                        except:
                            normalized_dist = 0
                            dist += normalized_dist** 2
                            continue
                

                if all(isinstance(opt, (int, float)) for opt in options):
                    range_val = options[-1] - options[0]
                    if range_val > 0:
                        normalized_dist = (val1 - val2) / range_val
                    else:
                        normalized_dist = 0
                else:
                    try:
                        idx1 = options.index(val1) if val1 in options else 0
                        idx2 = options.index(val2) if val2 in options else 0
                        normalized_dist = (idx1 - idx2) / max(len(options) - 1, 1)
                    except:
                        normalized_dist = 0
                
                dist += normalized_dist **2
        return math.sqrt(dist)


    def _config_to_point(self, config: List[float]) -> Dict[str, Any]:

        point = {}
        for i, param_name in enumerate(self.param_names):
            point[param_name] = config[i]
        return point
    

    def _point_to_config(self, point: Dict[str, Any]) -> List[float]:

        config = []
        for param_name in self.param_names:
            config.append(point[param_name])
        return config

    def _adaptive_beta_sampling(self, n_samples: int) -> List[List[float]]:

        samples = []
        
        for _ in range(n_samples):
            config = []
            for i, (options, _) in enumerate(self.discretized_descriptor):
                beta_value = np.random.beta(self.beta_alpha, self.beta_beta)
                
                if i in self.performance_gradient:
                    gradient = self.performance_gradient[i]
                    beta_value = np.clip(beta_value + gradient * 0.1, 0, 1)
                
                idx = int(beta_value * (len(options) - 1))
                idx = min(idx, len(options) - 1)
                config.append(options[idx])
            
            samples.append(config)
        
        return samples

    

    def _select_exploration_strategy(self) -> str:

        strategy = np.random.choice(
            self.exploration_strategies,
            p=self.strategy_weights
        )
        self.strategy_usage[strategy] += 1
        return strategy

    def _explore_with_strategy(self, strategy: str) -> Optional[List[float]]:

        if strategy == 'pareto_based':
            return self._pareto_based_exploration()
        elif strategy == 'random_jump':
            return self._random_jump_exploration()
        elif strategy == 'density_based':
            return self._density_based_exploration()
        elif strategy == 'gradient_based':
            return self._gradient_based_exploration()
        else:
            return None

    def _pareto_based_exploration(self) -> Optional[List[float]]:

        if not self.pareto_frontier:
            return None
        
        config = random.choice(self.pareto_frontier)
        
        return self._perturb_config(list(config.values()))

    def _random_jump_exploration(self) -> Optional[List[float]]:

        config = []
        for options, _ in self.discretized_descriptor:
            if np.random.random() < 0.3:
                choice = random.choice([options[0], options[-1]])
            else:
                choice = random.choice(options)
            

            if hasattr(choice, 'item'):
                choice = choice.item()
            elif not isinstance(choice, (int, float)):
                choice = float(choice) if not isinstance(choice, str) else choice
            
            config.append(choice)
        
        if tuple(config) not in self.explored_configs:
            return config
        return self._perturb_config(config)

    def _density_based_exploration(self) -> Optional[List[float]]:

        if len(self.explored_configs) < 10:
            return self._random_jump_exploration()
        
        candidates = []
        for _ in range(20):
            config = []
            for options, _ in self.discretized_descriptor:
                config.append(random.choice(options))
            candidates.append(config)
        
        min_distances = []
        for candidate in candidates:
            min_dist = float('inf')
            for explored in self.explored_configs:
                dist = self._calculate_distance(candidate, list(explored))
                min_dist = min(min_dist, dist)
            min_distances.append(min_dist)
        
        best_idx = np.argmax(min_distances)
        return candidates[best_idx]

    def _gradient_based_exploration(self) -> Optional[List[float]]:

        
        config = random.choice(self.pareto_frontier)
        

        improved_config = []
        for val in config:
            if hasattr(val, 'item'):
                improved_config.append(val.item())
            elif isinstance(val, (int, float)):
                improved_config.append(val)
            else:
                improved_config.append(val)
        for dim_idx in range(len(config)):
            options, _ = self.discretized_descriptor[dim_idx]
            current_val = config[dim_idx]
            current_idx = options.index(current_val) if current_val in options else 0
            
            improvements = []
            for direction in [-1, 1]:
                new_idx = current_idx + direction
                if 0 <= new_idx < len(options):
                    test_config = config.copy()
                    test_config[dim_idx] = options[new_idx]
                    
                    config_tuple = tuple(test_config)
                    if config_tuple in self.config_performance:
                        perf = self.config_performance[config_tuple]
                        if perf != float('inf'):
                            improvements.append((options[new_idx], perf))
            
            if improvements:
                best_val = min(improvements, key=lambda x: x[1])[0]
                improved_config[dim_idx] = best_val

        return improved_config

    def _perturb_config(self, config: List[float], num_changes: int = None) -> List[float]:

        if num_changes is None:
            num_changes = random.randint(1, max(1, len(config) // 3))
        
        new_config = config.copy()
        dimensions = random.sample(range(len(config)), num_changes)
        
        for dim_idx in dimensions:
            options, _ = self.discretized_descriptor[dim_idx]
            current_val = config[dim_idx]
            
            try:
                current_idx = options.index(current_val) if current_val in options else 0
            except:
                current_idx = 0
                
            std = len(options) * 0.15
            offset = int(np.random.normal(0, std))
            new_idx = int(np.clip(current_idx + offset, 0, len(options) - 1))
            

            new_val = options[new_idx]
            if hasattr(new_val, 'item'):
                new_val = new_val.item()
            
            new_config[dim_idx] = new_val
        
        return new_config

    
    def _save_results(self):

        import os
        os.makedirs('/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/Best_result/lattice', exist_ok=True)
        
        
        
        self.log.info('Best Results Found:')
        i = 1
        
        with open(join('/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/Best_result/lattice', 
                      f'{self.kernel_name}.pickle'), 'wb') as handle:
            pickle.dump(self.best_results_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
        with open(join('/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/src/quality/lattice_quality_history', 
                      f'{self.kernel_name}.pickle'), 'wb') as handle:
            pickle.dump(self.quality_history, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
        
        for _, result in sorted(self.best_results_dict.items()):
            attrs = vars(result)
            self.log.info(f'Design {i}')
            self.log.info(', '.join("%s: %s" % item for item in attrs.items()))
            i += 1
        

        

    

    def get_config_dafault_options(self):

        defaults_dict = {key: self.ds[key].default for key in self.ordered_pids}
        config_options = {}
        config_cond = {}
        for key in self.ordered_pids:
            if self.ds[key].deps:
                value = self.ds[key].option_expr.split('if')
                config_options[key] = eval(value[0] + ']')
                config_cond[key] = value[1][:-1]
            else:
                config_options[key] = eval(self.ds[key].option_expr)
                config_cond[key] = ''
        for i, j in config_options.items():
            if '' in j:
                j.remove('')
        return defaults_dict, config_options, config_cond

    def trans_config(self, samples):
        defaults_dict, _, _ = self.get_config_dafault_options()
        key_inx = list(defaults_dict.keys())
        cand = []
        for i in samples:
            temp = deepcopy(defaults_dict)
            for inx, val in enumerate(i):
                if hasattr(val, 'item'):
                    val = val.item()
                temp[key_inx[inx]] = val
            cand.append(temp)
        return cand
    def _track_quality_history(self):


        current_qualities = []
        for (quality, point_key) in self.best_results_dict.keys():
            current_qualities.append(quality)
        

        current_qualities.sort()
        

        self.quality_history[self.explored_point] = current_qualities
        
        return current_qualities
    def run(self) -> None:


        
        timer = time.time()
        
        try:


            
            samples = []
            

            beta_samples = self._adaptive_beta_sampling(self.initial_sampling_size // 2)
            samples.extend(beta_samples)
            

            for _ in range(self.initial_sampling_size // 4):
                config = []
                for options, _ in self.discretized_descriptor:
                    config.append(random.choice(options))
                samples.append(config)
            

            for _ in range(self.initial_sampling_size // 4):
                config = []
                for options, _ in self.discretized_descriptor:
                    if random.random() < 0.5:
                        config.append(options[0])
                    else:
                        config.append(options[-1])
                samples.append(config)
            

            cand = self.trans_config(samples)
            r = self.get_results(cand)
            for i in r:
                self.update_best(i)
                self.explored_point += 1
                self._track_quality_history()
                
            
            self.pareto_frontier = [i.point for i in self.best_results_dict.values()]
            iteration = 0

            while iteration < self.max_iterations and self.explored_point <= self.max_explored_point:
                if (time.time() - timer) >= self.timeout:

                    break
                if self.explored_point >= self.max_exploration_points:

                    break
                self.log.info(f"\n--- iteration +1  {iteration + 1}/{self.max_iterations} ---")
                

                strategy = self._select_exploration_strategy()

                

                nums = 0
                new_config = []
                while nums <= 30 and nums <= self.ds_size:
                    new_config.append(self._explore_with_strategy(strategy))
                    nums += 1
                if len(new_config):
                    new_cand = self.trans_config(new_config)
                    r = self.get_results(new_cand)
                    for i in r:
                        self.update_best(i)
                        self.explored_point += 1
                        self._track_quality_history()
                        if self.explored_point >= self.max_exploration_points:

                            break
                        
                    
                    self.pareto_frontier = [i.point for i in self.best_results_dict.values()]

                iteration += 1
            



        except Exception as e:

            raise
