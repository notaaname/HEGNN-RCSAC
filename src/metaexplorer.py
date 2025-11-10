import sys
import os
import time
import numpy as np
from typing import Dict, List, Any, Tuple, Optional, Union
import torch
from collections import deque, Counter
import matplotlib.pyplot as plt
from datetime import datetime
from dse import Explorer
from utils import get_root_path
from config import FLAGS
from result import Result
from parameter import gen_key_from_design_point
from os.path import join
import pickle
import json
import random

class MetaheuristicExplorer(Explorer):
    """集成NSGA-II、SA和ACO的元启发式算法探索器 - 优化版本"""
    
    def __init__(self, path_kernel: str, kernel_name: str, path_graph: str,
                 run_dse: bool = True, prune_invalid: bool = False,
                 point: Optional[Dict[str, Any]] = None, algorithm: str = 'nsga2'):
        """
        初始化元启发式探索器
        
        Args:
            algorithm: 选择的算法 - 'nsga2', 'sa', 或 'aco'
        """
        self.algorithm = algorithm.lower()
        
         
        super().__init__(path_kernel, kernel_name, path_graph, False, prune_invalid)
        
         
        if 'evaluate' not in self.config:
            self.config['evaluate'] = {}
        
        self.config['evaluate']['max-util'] = {
            'BRAM': 0.8,
            'DSP': 0.8,
            'LUT': 0.8,
            'FF': 0.8
        }
        
         
        self.resource_weights = {
            'util-LUT': 0.25,
            'util-FF': 0.25,
            'util-DSP': 0.25,
            'util-BRAM': 0.25
        }
        
         
        self._initialize_algorithm_components()
        
         
        self.timeout = getattr(FLAGS, f'{algorithm}_timeout', 3600)
        self.quality_history = {}
         
        self.performance_history = []
        self.best_performance_history = []
        self.pareto_front_history = []   
        
        self.log.info(f"初始化{algorithm.upper()}探索器: {kernel_name}")
        self.log.info(f"设计空间大小: {self.ds_size}")
        self.log.info(f"资源约束: 所有资源类型上限为80%")
        self.log.info(f"资源权重: 同等对待所有资源类型(各25%)")
        
         
        if run_dse:
            self.run()
            self._save_results()
        else:
            if point is not None:
                results = self.get_results([point])   
                if results and len(results) > 0:
                    attrs = vars(results[0])
                    self.log.info(', '.join("%s: %s" % item for item in attrs.items()))
    
    def _initialize_algorithm_components(self):
        """初始化算法特定的组件"""
        self.param_names = list(self.ds.keys())   
        self.param_options = {}
        
         
        for param_name in self.param_names:
            default_point = {p: self.ds[p].default for p in self.param_names}
            options = self.gen_options(default_point, param_name)
            
            if not options:
                options = [1, 2, 4, 8, 16]
            
            self.param_options[param_name] = options
            
        if self.algorithm == 'nsga2':
             
            self.population_size = getattr(FLAGS, 'ga_population_size', 15)
            self.mutation_rate = getattr(FLAGS, 'ga_mutation_rate', 0.02)
            self.crossover_rate = getattr(FLAGS, 'ga_crossover_rate', 0.7)
            self.max_generations = getattr(FLAGS, 'ga_max_generations', 10000)
            self.tournament_size = getattr(FLAGS, 'ga_tournament_size', 3)
            self.elite_size = getattr(FLAGS, 'ga_elite_size', 5)
            
             
            self.perf_weight = getattr(FLAGS, 'ga_perf_weight', 0.5)   
            self.area_weight = getattr(FLAGS, 'ga_area_weight', 0.5)   
            
        elif self.algorithm == 'sa':
             
            self.initial_temp = getattr(FLAGS, 'sa_initial_temp', 100.0)
            self.min_temp = getattr(FLAGS, 'sa_final_temp', 0.1)
            self.final_temp = self.min_temp
            self.cooling_rate = getattr(FLAGS, 'sa_cooling_rate', 0.95)
            self.iterations_per_temp = getattr(FLAGS, 'sa_inner_loop', 50)
            self.inner_loop_length = self.iterations_per_temp
            self.max_iterations = getattr(FLAGS, 'sa_max_iterations', 10000)
            self.adaptive_cooling = getattr(FLAGS, 'sa_adaptive_cooling', True)
            self.reheat_threshold = getattr(FLAGS, 'sa_reheat_threshold', 100)
            
        elif self.algorithm == 'aco':
             
            self.num_ants = getattr(FLAGS, 'aco_num_ants', 30)
            self.evaporation_rate = getattr(FLAGS, 'aco_evaporation_rate', 0.1)
            self.alpha = getattr(FLAGS, 'aco_alpha', 1.0)
            self.beta = getattr(FLAGS, 'aco_beta', 2.0)
            self.max_iterations = getattr(FLAGS, 'aco_max_iterations', 10000)
            self.pheromone_init = 0.1
            self._initialize_pheromone_matrix()
    def _track_quality_history(self):
        """记录当前self.best_results_dict中所有的quality值"""
         
        current_qualities = []
        for (quality, point_key) in self.best_results_dict.keys():
            current_qualities.append(quality)
        
         
        current_qualities.sort()
        
         
        self.quality_history[self.explored_point] = current_qualities
        
        return current_qualities
    def _normalize_point(self, point: Dict[str, Any]) -> Dict[str, Any]:
        """标准化设计点，确保所有值都是Python原生类型"""
        normalized = {}
        for key, value in point.items():
            if hasattr(value, 'cpu'):   
                if value.dim() == 0:
                    normalized[key] = value.item()
                else:
                    normalized[key] = value.cpu().numpy().tolist()
            elif isinstance(value, np.integer):
                normalized[key] = int(value)
            elif isinstance(value, np.floating):
                normalized[key] = float(value)
            elif isinstance(value, np.ndarray):
                normalized[key] = value.tolist()
            else:
                normalized[key] = value
        return normalized
    
    def run(self) -> None:
        """运行选定的算法"""
        if self.algorithm == 'nsga2':
            self._run_nsga2()
        elif self.algorithm == 'sa':
            self._run_sa()
        elif self.algorithm == 'aco':
            self._run_aco()
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")
    
    def _run_nsga2(self):   
        """运行遗传算法（平衡面积和延迟）"""
        self.log.info("="*50)
        self.log.info(f"开始GA设计空间探索: {self.kernel_name}")
        self.log.info(f"优化目标: 平衡延迟(权重{self.perf_weight})和面积(权重{self.area_weight})")
        self.log.info("="*50)
        
        timer = time.time()
        
         
        population = self._initialize_population()
        
         
        best_individual = None
        best_fitness = -float('inf')
        
        for generation in range(self.max_generations):
            if (time.time() - timer) >= self.timeout:
                self.log.info(f"达到超时限制 {self.timeout}秒，停止探索")
                break
            if self.explored_point >= self.max_explored_point:
                self.log.info(f"超过设定的探索点数，停止探索")
                break
            self.log.info(f"\n--- 代数 {generation + 1}/{self.max_generations} ---")
            
             
            fitness_scores, results_list = self._evaluate_population(population)
            
             
            self.explored_point += len(population)
            
             
            generation_best_idx = np.argmax(fitness_scores)
            if fitness_scores[generation_best_idx] > best_fitness:
                best_fitness = fitness_scores[generation_best_idx]
                best_individual = population[generation_best_idx].copy()
                self.log.info(f"🎯 发现新的最佳解: 适应度={best_fitness:.4f}")
            
             
            avg_fitness = np.mean(fitness_scores)
            valid_count = sum(1 for score in fitness_scores if score > 0)
            
            self.log.info(f"种群统计:")
            self.log.info(f"  最佳适应度: {best_fitness:.4f}")
            self.log.info(f"  平均适应度: {avg_fitness:.4f}")
            self.log.info(f"  有效解个数: {valid_count}/{len(population)}")
            self.log.info(f"  已探索点数: {self.explored_point}")
            
             
            self._display_top_solutions(population, fitness_scores, results_list, top_k=3)
            
             
            self.performance_history.append(best_fitness)
            if self.best_result:
                self.best_performance_history.append(self.best_result.perf)
            
             
            if generation < self.max_generations - 1:
                 
                population = self._ga_selection_and_reproduction(
                    population, fitness_scores
                )
        
         
        self.log.info("\n" + "="*50)
        self.log.info("GA探索完成!")
        self.log.info(f"  总代数: {generation + 1}")
        self.log.info(f"  探索点数: {self.explored_point}")
        self.log.info(f"  最佳适应度: {best_fitness:.4f}")
    
    def _initialize_population(self) -> List[Dict[str, Any]]:
        """简单初始化种群"""
        population = []
        
        for i in range(self.population_size):
            individual = {}
            for param_name in self.param_names:
                options = self.param_options[param_name]
                if options:
                     
                    if i < self.population_size // 3:
                         
                        idx = np.random.randint(0, max(1, len(options) // 2))
                    elif i < 2 * self.population_size // 3:
                         
                        idx = np.random.randint(0, len(options))
                    else:
                         
                        idx = np.random.randint(len(options) // 2, len(options))
                    
                    individual[param_name] = options[idx]
                else:
                    individual[param_name] = 1
            
            population.append(self._normalize_point(individual))
        
         
        np.random.shuffle(population)
        
        return population
    def _evaluate_population(self, population: List[Dict]) -> Tuple[List[float], List[Result]]:
        """评估种群的适应度（平衡延迟和面积）"""
        results = self.get_results(population)
        fitness_scores = []
        
        for result in results:
             
            self.update_best(result)
            
             
            fitness = self._calculate_balanced_fitness(result)
            fitness_scores.append(fitness)
        
        return fitness_scores, results
    def _calculate_balanced_fitness(self, result: Result) -> float:
        """计算平衡面积和延迟的适应度"""
        if not result.valid:
            return 0.0
        
         
        if not self._check_resource_constraints(result):
            return 0.0
        
         
        if result.perf <= 0 or result.perf == float('inf'):
            perf_score = 0.0
        else:
             
            perf_score = 1.0 / result.perf
             
             
        
         
        if hasattr(result, 'res_util') and result.res_util:
            area = self._compute_area_from_res_util(result.res_util)
             
            area_score = 1.0 - area
        else:
            area_score = 0.5   
        
         
        combined_fitness = self.perf_weight * perf_score + self.area_weight * area_score
        return combined_fitness
    def _ga_selection_and_reproduction(self, population: List[Dict], 
                                  fitness_scores: List[float]) -> List[Dict]:
        """GA选择和繁殖过程"""
        new_population = []
        
         
        elite_indices = np.argsort(fitness_scores)[-self.elite_size:]
        for idx in elite_indices:
            new_population.append(population[idx].copy())
        
         
        while len(new_population) < self.population_size:
             
            parent1 = self._tournament_selection(population, fitness_scores)
            parent2 = self._tournament_selection(population, fitness_scores)
            
             
            if np.random.random() < self.crossover_rate:
                child1, child2 = self._sbx_crossover(parent1, parent2)
            else:
                child1, child2 = parent1.copy(), parent2.copy()
            
             
            child1 = self._polynomial_mutation(child1)
            child2 = self._polynomial_mutation(child2)
            
            new_population.append(child1)
            if len(new_population) < self.population_size:
                new_population.append(child2)
        
        return new_population[:self.population_size]
    def _sbx_crossover(self, parent1: Dict, parent2: Dict) -> Tuple[Dict, Dict]:
        """模拟二进制交叉（SBX）"""
        child1, child2 = {}, {}
        eta = 20   
        
        for param in self.param_names:
            if np.random.random() < 0.5:
                 
                options = self.param_options[param]
                if len(options) > 1:
                     
                    p1_idx = options.index(parent1[param]) if parent1[param] in options else 0
                    p2_idx = options.index(parent2[param]) if parent2[param] in options else 0
                    
                     
                    u = np.random.random()
                    if u <= 0.5:
                        beta = (2 * u) ** (1 / (eta + 1))
                    else:
                        beta = (1 / (2 * (1 - u))) ** (1 / (eta + 1))
                    
                     
                    c1_idx = int(0.5 * ((1 + beta) * p1_idx + (1 - beta) * p2_idx))
                    c2_idx = int(0.5 * ((1 - beta) * p1_idx + (1 + beta) * p2_idx))
                    
                     
                    c1_idx = max(0, min(c1_idx, len(options) - 1))
                    c2_idx = max(0, min(c2_idx, len(options) - 1))
                    
                    child1[param] = options[c1_idx]
                    child2[param] = options[c2_idx]
                else:
                    child1[param] = parent1[param]
                    child2[param] = parent2[param]
            else:
                 
                child1[param] = parent1[param]
                child2[param] = parent2[param]
        
        return self._normalize_point(child1), self._normalize_point(child2)
    def _polynomial_mutation(self, individual: Dict) -> Dict:
        """多项式变异"""
        mutated = individual.copy()
        eta_m = 20   
        
        for param in self.param_names:
            if np.random.random() < self.mutation_rate:
                options = self.param_options[param]
                if len(options) > 1:
                    current_idx = options.index(mutated[param]) if mutated[param] in options else 0
                    
                     
                    u = np.random.random()
                    if u <= 0.5:
                        delta = (2 * u) ** (1 / (eta_m + 1)) - 1
                    else:
                        delta = 1 - (2 * (1 - u)) ** (1 / (eta_m + 1))
                    
                     
                    new_idx = int(current_idx + delta * (len(options) - 1))
                    new_idx = max(0, min(new_idx, len(options) - 1))
                    
                    mutated[param] = options[new_idx]
        
        return self._normalize_point(mutated)
    
    def _environmental_selection(self, population: List[Dict], objectives: List[List[float]], 
                                fronts: List[List[int]], crowding_distances: List[float], 
                                size: int) -> List[Dict]:
        """环境选择：选择下一代种群"""
        next_population = []
        
         
        for front in fronts:
            if len(next_population) + len(front) <= size:
                 
                for idx in front:
                    next_population.append(population[idx])
            else:
                 
                remaining = size - len(next_population)
                if remaining > 0:
                     
                    sorted_front = sorted(front, key=lambda x: crowding_distances[x], reverse=True)
                    for idx in sorted_front[:remaining]:
                        next_population.append(population[idx])
                break
        
        return next_population
    def _tournament_selection(self, population: List[Dict], 
                         fitness_scores: List[float]) -> Dict:
        """锦标赛选择"""
        if not population:
            raise ValueError("种群为空")
        
         
        actual_tournament_size = min(self.tournament_size, len(population))
        indices = np.random.choice(len(population), actual_tournament_size, replace=False)
        
         
        best_idx = indices[0]
        best_fitness = fitness_scores[indices[0]]
        
        for idx in indices[1:]:
            if fitness_scores[idx] > best_fitness:
                best_idx = idx
                best_fitness = fitness_scores[idx]
        
        return population[best_idx].copy()
    def _display_top_solutions(self, population: List[Dict], fitness_scores: List[float], 
                          results: List[Result], top_k: int = 3):
        """显示最佳的几个解"""
        sorted_indices = np.argsort(fitness_scores)[-top_k:][::-1]
        
        self.log.info(f"Top {top_k} 解:")
        for i, idx in enumerate(sorted_indices):
            if fitness_scores[idx] > 0:
                result = results[idx]
                area = self._compute_area_from_res_util(result.res_util) if hasattr(result, 'res_util') else 0
                self.log.info(f"  解 {i+1}: 适应度={fitness_scores[idx]:.4f}, "
                            f"延迟={result.perf:.2f}, 面积={area:.4f}")

    
    
    
    
    
    
     
    def _run_sa(self):
        """运行模拟退火算法"""
        self.log.info(f"开始SA设计空间探索: {self.kernel_name}")
        timer = time.time()
        
         
        current_solution = self._generate_random_point()
        current_result = self.get_results([current_solution])[0]
        self.update_best(current_result)
        current_fitness = self._calculate_fitness(current_result)
        self.explored_point += 1
        self._track_quality_history()
        
        best_solution = current_solution.copy()
        best_fitness = current_fitness
        
        temperature = self.initial_temp
        
        while temperature > self.min_temp:
            if (time.time() - timer) >= self.timeout:
                self.log.info(f"达到超时限制 {self.timeout}秒，停止探索")
                break
            if self.explored_point >= self.max_explored_point:
                self.log.info(f"超过设定的探索点数，停止探索")
                break
            self.log.info(f"\n--- 温度: {temperature:.2f} ---")
            
            accepted_count = 0
            
            for _ in range(self.iterations_per_temp):
                 
                neighbor = self._get_neighbor(current_solution)
                
                 
                neighbor_result = self.get_results([neighbor])[0]
                self.update_best(neighbor_result)
                neighbor_fitness = self._calculate_fitness(neighbor_result)
                self.explored_point += 1
                self._track_quality_history()
                
                 
                delta = neighbor_fitness - current_fitness
                
                if delta > 0 or np.random.random() < np.exp(delta / temperature):
                    current_solution = neighbor
                    current_fitness = neighbor_fitness
                    accepted_count += 1
                    
                    if current_fitness > best_fitness:
                        best_solution = current_solution.copy()
                        best_fitness = current_fitness
                        self.log.info(f"发现更好的解: 适应度 = {best_fitness:.4f}")
            
            self.performance_history.append(best_fitness)
            if self.best_result:
                self.best_performance_history.append(self.best_result.perf)
            
            self.log.info(f"接受率: {accepted_count}/{self.iterations_per_temp}")
            self.log.info(f"当前最佳适应度: {best_fitness:.4f}")
            self.log.info(f"已探索点数: {self.explored_point}")
            
             
            temperature *= self.cooling_rate
        
        self.log.info(f"\nSA探索完成！")
        self.log.info(f"探索点数: {self.explored_point}")
    
    def _run_aco(self):
        """运行蚁群算法"""
        self.log.info("="*50)
        self.log.info(f"开始ACO设计空间探索: {self.kernel_name}")
        self.log.info("="*50)
        
        timer = time.time()
        
         
        best_global_solution = None
        best_global_fitness = -float('inf')
        
        for iteration in range(self.max_iterations):
            if (time.time() - timer) >= self.timeout:
                self.log.info(f"达到超时限制 {self.timeout}秒，停止探索")
                break
            if self.explored_point >= self.max_explored_point:
                self.log.info(f"超过设定的探索点数，停止探索")
                break
            self.log.info(f"\n--- 迭代 {iteration + 1}/{self.max_iterations} ---")
            
             
            ant_solutions = []
            for ant_id in range(self.num_ants):
                solution = self._construct_ant_solution()
                ant_solutions.append(solution)
            
             
            results = self.get_results(ant_solutions)
            
            ant_fitness = []
            iteration_best_fitness = -float('inf')
            
            for i, result in enumerate(results):
                self.update_best(result)
                
                fitness = self._calculate_fitness(result)
                ant_fitness.append(fitness)
                
                self.explored_point += 1
                self._track_quality_history()
                
                if fitness > iteration_best_fitness:
                    iteration_best_fitness = fitness
                
                if fitness > best_global_fitness:
                    best_global_fitness = fitness
                    best_global_solution = ant_solutions[i].copy()
                    self.log.info(f"🎯 发现新的全局最优: 适应度={best_global_fitness:.4f}")
            
             
            self._update_pheromones(ant_solutions, ant_fitness)
            
             
            avg_fitness = np.mean(ant_fitness)
            
            self.performance_history.append(best_global_fitness)
            if self.best_result:
                self.best_performance_history.append(self.best_result.perf)
            
            self.log.info(f"蚂蚁统计:")
            self.log.info(f"  本次迭代最佳: {iteration_best_fitness:.4f}")
            self.log.info(f"  平均适应度: {avg_fitness:.4f}")
            self.log.info(f"  全局最佳: {best_global_fitness:.4f}")
            self.log.info(f"  已探索点数: {self.explored_point}")
            
            if iteration % 10 == 0:
                self._reinforce_best_path(best_global_solution)
        
        self.log.info("\n" + "="*50)
        self.log.info("ACO探索完成!")
        self.log.info(f"  探索点数: {self.explored_point}")
        self.log.info(f"  全局最佳适应度: {best_global_fitness:.4f}")
    
     
    def _generate_random_point(self):
        """生成随机点"""
        individual = {}
        for param_name in self.param_names:
            options = self.param_options[param_name]
            if options:
                individual[param_name] = np.random.choice(options)
            else:
                individual[param_name] = 1
        return self._normalize_point(individual)
    
    def _get_neighbor(self, solution: Dict[str, Any]) -> Dict[str, Any]:
        """获取邻域解"""
        neighbor = solution.copy()
        
        num_changes = np.random.choice([1, 2, 3], p=[0.6, 0.3, 0.1])
        params_to_change = np.random.choice(
            self.param_names, 
            size=min(num_changes, len(self.param_names)), 
            replace=False
        )
        
        for param in params_to_change:
            options = self.param_options[param]
            current_val = neighbor[param]
            
            if len(options) > 1:
                current_idx = options.index(current_val) if current_val in options else 0
                candidates = []
                
                if current_idx > 0:
                    candidates.append(current_idx - 1)
                if current_idx < len(options) - 1:
                    candidates.append(current_idx + 1)
                
                random_indices = np.random.choice(
                    len(options), 
                    size=min(3, len(options)), 
                    replace=False
                )
                candidates.extend(random_indices)
                candidates = [idx for idx in candidates if idx != current_idx]
                
                if candidates:
                    distances = [abs(idx - current_idx) for idx in candidates]
                    weights = [1.0 / (d + 1) for d in distances]
                    weights = np.array(weights) / sum(weights)
                    chosen_idx = np.random.choice(candidates, p=weights)
                    neighbor[param] = options[chosen_idx]
        
        return self._normalize_point(neighbor)
    
    def _initialize_pheromone_matrix(self):
        """初始化信息素矩阵"""
        self.pheromone = {}
        for param in self.param_names:
            options = self.param_options[param]
            self.pheromone[param] = {}
            for option in options:
                self.pheromone[param][option] = self.pheromone_init
    
    def _construct_ant_solution(self) -> Dict[str, Any]:
        """蚂蚁构建解决方案"""
        solution = {}
        
        for param in self.param_names:
            options = self.param_options[param]
            
            if not options:
                solution[param] = 1
                continue
            
            probabilities = []
            for option in options:
                pheromone = self.pheromone[param][option] ** self.alpha
                heuristic = self._get_heuristic_value(param, option) ** self.beta
                probabilities.append(pheromone * heuristic)
            
            total = sum(probabilities)
            if total > 0:
                probabilities = [p / total for p in probabilities]
            else:
                probabilities = [1.0 / len(options)] * len(options)
            
            selected_option = np.random.choice(options, p=probabilities)
            
            if isinstance(selected_option, np.integer):
                solution[param] = int(selected_option)
            elif isinstance(selected_option, np.floating):
                solution[param] = float(selected_option)
            else:
                solution[param] = selected_option
        
        return self._normalize_point(solution)
    
    def _get_heuristic_value(self, param: str, option: Any) -> float:
        """获取启发式值"""
        heuristic = 1.0
        
        if 'PARALLEL' in param.upper() or 'UNROLL' in param.upper():
            if isinstance(option, (int, float)) and option > 0:
                if (option & (option - 1)) == 0:
                    heuristic = 1.5
        
        elif 'TILE' in param.upper():
            options = self.param_options[param]
            if options:
                mid_value = sorted(options)[len(options) // 2]
                if option == mid_value:
                    heuristic = 1.2
        
        return heuristic
    
    def _update_pheromones(self, solutions: List[Dict], fitness_scores: List[float]):
        """更新信息素"""
        for param in self.param_names:
            for option in self.pheromone[param]:
                self.pheromone[param][option] *= (1 - self.evaporation_rate)
                self.pheromone[param][option] = max(self.pheromone[param][option], 0.001)
        
        avg_fitness = np.mean(fitness_scores)
        max_fitness = max(fitness_scores)
        
        for solution, fitness in zip(solutions, fitness_scores):
            if fitness > avg_fitness:
                deposit = (fitness / max_fitness) if max_fitness > 0 else 0.1
                
                for param, value in solution.items():
                    if param in self.pheromone and value in self.pheromone[param]:
                        self.pheromone[param][value] += deposit
                        self.pheromone[param][value] = min(self.pheromone[param][value], 10.0)
    
    def _reinforce_best_path(self, best_solution: Dict[str, Any]):
        """强化最佳路径"""
        if not best_solution:
            return
        
        extra_deposit = 1.0
        for param, value in best_solution.items():
            if param in self.pheromone and value in self.pheromone[param]:
                self.pheromone[param][value] += extra_deposit
                self.pheromone[param][value] = min(self.pheromone[param][value], 10.0)
    
    def _calculate_fitness(self, result: Result) -> float:
        """计算适应度 - 考虑资源约束"""
        if not result.valid:
            return 0.0
        
         
        if hasattr(result, 'res_util') and result.res_util:
            for resource_type in ['util-LUT', 'util-FF', 'util-DSP', 'util-BRAM']:
                if resource_type in result.res_util:
                    util = result.res_util[resource_type]
                     
                    if util > 1.0:
                        util = util / 100.0
                    if util > 0.8:   
                        return 0.0   
        
         
        if hasattr(self, 'GNNmodel'):
            return self.GNNmodel.perf_as_quality(result)
        
         
        if result.perf <= 0 or result.perf == float('inf'):
            return 0.0
        
        return 1.0 / result.perf
    
    def _compute_area_from_res_util(self, res_util: dict) -> float:
        """从资源利用率计算面积 - 使用统一权重"""
        area = 0.0
        total_weight = 0.0
        
        for key, weight in self.resource_weights.items():
            if key in res_util:
                value = res_util[key]
                if isinstance(value, (int, float)):
                    if value > 1.0:
                        value = value / 100.0
                    value = min(value, 0.8)   
                    area += value * weight
                    total_weight += weight
        
        if total_weight > 0:
            area /= total_weight
        else:
            area = 0.5
        
        return np.clip(area, 0.0, 0.8)
    
    def _check_resource_constraints(self, result: Result) -> bool:
        """检查资源约束"""
        if hasattr(result, 'res_util') and result.res_util:
            for resource_type in ['util-LUT', 'util-FF', 'util-DSP', 'util-BRAM']:
                if resource_type in result.res_util:
                    util = result.res_util[resource_type]
                    if util > 1.0:
                        util = util / 100.0
                    if util > 0.8:
                        return False
        return True
    
    def _save_results(self):
        """保存结果 - 简化版本"""
        import os
        
         
        if self.algorithm == 'nsga2':   
            save_dir = '/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/Best_result/ga'
        elif self.algorithm == 'sa':
            save_dir = '/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/Best_result/sa'
        elif self.algorithm == 'aco':
            save_dir = '/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/Best_result/aco'
        else:
            save_dir = f'/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/Best_result/{self.algorithm}'
        
        if self.algorithm == 'nsga2':   
            quality_dir = '/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/src/quality/ga_quality_history'
        elif self.algorithm == 'sa':
            quality_dir = '/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/src/quality/sa_quality_history'
        elif self.algorithm == 'aco':
            quality_dir = '/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/src/quality/aco_quality_history'
        else:
            quality_dir = f'/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/Best_result/{self.algorithm}'
        os.makedirs(save_dir, exist_ok=True)
        
         
        self.log.info('Best Results Found:')
        i = 1
        
        with open(join(save_dir, f'{self.kernel_name}.pickle'), 'wb') as handle:
            pickle.dump(self.best_results_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
        
        with open(join(quality_dir, f'{self.kernel_name}.pickle'), 'wb') as handle:
            pickle.dump(self.quality_history, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
        
        for _, result in sorted(self.best_results_dict.items()):
            attrs = vars(result)
            self.log.info(f'Design {i}')
            self.log.info(', '.join("%s: %s" % item for item in attrs.items()))
            i += 1
        
        self.log.info(f'\n{self.algorithm.upper()}探索统计:')
        self.log.info(f'  总探索点数: {self.explored_point}')
        self.log.info(f'  找到顶级设计: {len(self.best_results_dict)}')
        self.log.info(f'  性能权重: {self.perf_weight if hasattr(self, "perf_weight") else "N/A"}')
        self.log.info(f'  面积权重: {self.area_weight if hasattr(self, "area_weight") else "N/A"}')