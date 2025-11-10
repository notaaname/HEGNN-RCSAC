
import time
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
import torch
from collections import defaultdict
from a_Sac_Agent import SACAgent
from result import Result
from parameter import gen_key_from_design_point
from dse import Explorer
import pickle
from config import FLAGS
from os.path import join
from torch_geometric.loader import DataLoader
from copy import deepcopy
import random
class SimpleRewardShaper:

    
    def __init__(self, explorer=None):
        self.history = []
        self.best_area = 1.0
        self.last_result = None
        self.explorer = explorer
    
    def shape_reward(self, result: Result, is_new_point: bool, 
                    exploration_progress: float) -> float:
        

        perf_quality = result.perf
        area_quality = result.quality * 2 - perf_quality
        
        reward = 0.0
        
        
        reward += (100 - perf_quality) / 100 * 10
        reward -= (100 - area_quality) / 100 * 5
        

        self.last_result = result
        

        area = 1.0 / area_quality if area_quality > 0 else 1.0
        self.history.append({
            'latency': result.perf,
            'area': area,
            'perf_quality': perf_quality,
            'area_quality': area_quality,
            'reward': reward,
            'is_new': is_new_point
        })
        
        return reward





class SimplifiedSACExplorer(Explorer):

    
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
        

        self.device = FLAGS.device if hasattr(FLAGS, 'device') else \
                     ('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.R_bar = 0.0
        
        
        self.param_names = list(self.ds.keys())

        self.reward_shaper = SimpleRewardShaper()

        self._adjust_parameters_by_space_size()

        self._initialize_sac_components()
        

        self.quality_history = {}

        self.current_state = None
        self.episode_rewards = []
        self.q_value_history = []
        self.entropy_history = []
        

        self.epsilon = 0.5


        self.epsilon_min = 0.1
        

        self.timeout = getattr(FLAGS, 'sac_timeout', 60*60)
        

        
        if run_dse:
            self.run()
            self._save_results()
        else:
            if point is not None:
                results = self.get_results([point])
                if results and len(results) > 0:
                    attrs = vars(results[0])
                    self.log.info(', '.join("%s: %s" % item for item in attrs.items()))

    
    
    def _adjust_parameters_by_space_size(self):

        

        space_size = 1
        for pid in self.param_names:
            default_point = {p: self.ds[p].default for p in self.param_names}
            options = self.gen_options(default_point, pid)
            space_size *= len(options) if options else 1
        
        self.log.info(f"space_size: {space_size:,}")

        if space_size < 10000:

            self.max_steps_per_episode = 100
            self.max_episodes = self.max_explored_point // 10
            self.max_exploration_points = self.max_explored_point
            self.epsilon_decay = 0.995
            self.batch_size = 16
           
            
        elif 10000 < space_size < 100000:

            self.max_steps_per_episode = 100
            self.max_episodes = self.max_explored_point // 15
            self.max_exploration_points = self.max_explored_point
            self.epsilon_decay = 0.995
            self.batch_size = 32
            
            
        elif 100000 < space_size < 1000000:

            self.max_steps_per_episode = 100
            self.max_episodes = self.max_explored_point // 50
            self.max_exploration_points = self.max_explored_point
            self.epsilon_decay = 0.998
            self.batch_size = 32
            
            

        else:
            self.max_steps_per_episode = 100
            self.max_episodes = self.max_explored_point // 100
            self.max_exploration_points = self.max_explored_point
            self.epsilon_decay = 0.998
            self.batch_size = 64
            

        self.start_steps = self.max_exploration_points // 10
        self.buffer_size = self.max_explored_point//2

        self.update_every = max(1, self.batch_size // 16)
        self.update_after = self.start_steps // 2

        

        self.log.info(f"  - max_steps_per_episode: {self.max_steps_per_episode}")
        self.log.info(f"  - max_episodes: {self.max_episodes}")
        self.log.info(f"  - max_exploration_points: {self.max_exploration_points}")
        self.log.info(f"  - epsilon_decay: {self.epsilon_decay}")
        self.log.info(f"  - batch_size: {self.batch_size}")
        self.log.info(f"  - buffer_size: {self.buffer_size}")
        self.log.info(f"  - start_steps: {self.start_steps}")
        self.log.info(f"  - update_every: {self.update_every}")
        self.log.info(f"  - update_after: {self.update_after}")
        
    
    def _initialize_sac_components(self):

        
        self.action_dims = []
        self.param_options = {}

        defaults_dict, config_options, _  = self.get_config_dafault_options()
        self.param_options = config_options
        for i in self.param_options.values():
            self.action_dims.append(len(i))

        
        

        self.state_dim = (
            len(self.param_names) +
            4 +
            3 +
            4
        )
        

        self.sac_agent = SACAgent(
            state_dim=self.state_dim,
            action_dims=self.action_dims,
            device='cuda:0',
            actor_lr=3e-4,
            critic_lr=3e-4,
            alpha_lr=1e-3,
            gamma=0.99,
            tau=0.005,
            auto_entropy_tuning=True,
            buffer_size=int(self.buffer_size),
            batch_size=int(self.batch_size),
            start_steps=int(self.start_steps),
            update_every=self.update_every,
            update_after=self.update_after,
            use_prioritized_replay=True,
            R_bar = self.R_bar
        )
        
        self.log.info(f"action_dims :{self.action_dims}, state_dim: {self.state_dim}")


    def _generate_random_point(self):
        defaults_dict, config_options, config_cond = self.get_config_dafault_options()

        init_cand = []
        init_solution = {}
        for key, value in config_options.items():
            init_solution[key] = value[random.randint(0, len(value) - 1)]
        init_cand.append(init_solution)
        return init_cand

    
    
    def _normalize_value(self, value):

        if isinstance(value, np.integer):
            return int(value)
        elif isinstance(value, np.floating):
            return float(value)
        elif isinstance(value, (list, tuple)) and len(value) > 0:

            return self._normalize_value(value[0])
        else:
            return value

    def _create_state(self, point: Dict[str, Any], 
                     last_result: Optional[Result]) -> np.ndarray:

        state = []
        

        for param_name in self.param_names:
            value = point.get(param_name, 0)
            options = self.param_options[param_name]
            
            if value in options:
                normalized = options.index(value) / max(len(options) - 1, 1)
            else:
                normalized = 0.0
            
            if np.isnan(normalized) or np.isinf(normalized):
                normalized = 0.0
            state.append(normalized)
        

        if last_result and hasattr(last_result, 'res_util') and last_result.res_util:
            for key in ['util-BRAM', 'util-DSP', 'util-LUT', 'util-FF']:
                if key in last_result.res_util:
                    value = last_result.res_util[key]
                    if isinstance(value, (int, float)):
                        if np.isnan(value) or np.isinf(value):
                            value = 0.5
                        if value > 1.0:
                            value = value / 100.0
                        normalized_util = value / 0.8
                        state.append(np.clip(normalized_util, 0, 1))
                    else:
                        state.append(0.5)
                else:
                    state.append(0.5)
        else:
            state.extend([0.5] * 4)
        


        if self.best_result and hasattr(self.best_result, 'perf'):
            perf = self.best_result.perf
            if not np.isnan(perf) and not np.isinf(perf) and perf > 0:
                best_perf_norm = 1.0 / (1.0 + perf / 100.0)
            else:
                best_perf_norm = 0.0
        else:
            best_perf_norm = 0.0
        state.append(best_perf_norm)
        

        exploration_progress = min(self.explored_point / self.max_exploration_points, 1.0)
        state.append(exploration_progress)
        

        fill_ratio = len(self.key_perf_dict) / max(self.num_top_designs, 1)
        state.append(min(fill_ratio, 1.0))
        


        if hasattr(self.sac_agent, 'network'):
            try:
                alpha = self.sac_agent.network.alpha.item()
                if np.isnan(alpha) or np.isinf(alpha):
                    alpha = 0.2
                state.append(np.tanh(alpha))
            except:
                state.append(0.0)
        else:
            state.append(0.0)
        

        if self.entropy_history:
            ema = self._exponential_moving_average(self.entropy_history[-100:])
            if np.isnan(ema) or np.isinf(ema):
                ema = 0.0
            state.append(np.tanh(ema))
        else:
            state.append(0.0)
        

        if self.q_value_history:
            ema = self._exponential_moving_average(self.q_value_history[-100:])
            if np.isnan(ema) or np.isinf(ema):
                ema = 0.0
            state.append(np.tanh(ema / 10.0))
        else:
            state.append(0.0)
        

        if self.episode_rewards:
            recent_reward = np.mean(self.episode_rewards[-10:])
            if np.isnan(recent_reward) or np.isinf(recent_reward):
                recent_reward = 0.0
            state.append(np.tanh(recent_reward / 10.0))
        else:
            state.append(0.0)
        

        state_array = np.array(state, dtype=np.float32)
        

        if np.any(np.isnan(state_array)) or np.any(np.isinf(state_array)):
            print(f"Warning: NaN or Inf detected in state")
            state_array = np.nan_to_num(state_array, nan=0.0, posinf=1.0, neginf=-1.0)
        

        state_array = np.clip(state_array, -10.0, 10.0)
        
        return state_array
    
    def _exponential_moving_average(self, values: List[float], alpha: float = 0.1) -> float:

        if not values:
            return 0.0
        ema = values[0]
        for v in values[1:]:
            ema = alpha * v + (1 - alpha) * ema
        return ema
    
    def _action_indices_to_point(self, action_indices: List[int]) -> Dict[str, Any]:

        point = {}
        for i, param_name in enumerate(self.param_names):
            options = self.param_options[param_name]

            if hasattr(action_indices[i], 'item'):
                idx_value = action_indices[i].item()
            else:
                idx_value = int(action_indices[i])

            idx = min(idx_value, len(options) - 1)
            value = options[idx]
                

            if isinstance(value, np.integer):
                value = int(value)
            elif isinstance(value, np.floating):
                value = float(value)
                
            point[param_name] = value
        return point
    
    def get_config_dafault_options(self):
        defaults_dict = {key: self.ds[key].default for key in self.param_names}
        config_options = {}
        config_cond = {}
        for key in self.param_names:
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

    def _point_to_config(self, point: Dict[str, Any]) -> List[float]:

        config = []
        for param_name in self.param_names:

            val = point[param_name]

            if hasattr(val, 'item'):
                val = val.item()

            config.append(float(val))
        return config

    def _config_to_point(self, config: List[float]) -> Dict[str, Any]:

        point = {}
        for idx, param_name in enumerate(self.param_names):

            val = config[idx]

            default_val = self.ds[param_name].default
            if isinstance(default_val, int):
                val = int(round(val))
            elif isinstance(default_val, bool):
                val = bool(val)
            point[param_name] = val
        return point
    
    def _track_quality_history(self):


        current_qualities = []
        for (quality, point_key) in self.best_results_dict.keys():
            current_qualities.append(quality)
        

        current_qualities.sort()
        

        self.quality_history[self.explored_point] = current_qualities
        
        return current_qualities
        
    def run(self):

        self.log.info(f"rcsac start: {self.kernel_name}")
        
        timer = time.time()
        episode = 0
        

        initial_point = self._generate_random_point()
        r = self.get_results(initial_point)
        for i in r:
            self.update_best(i)
            self.explored_point += 1
            self._track_quality_history()
            

        initial_best_point = initial_point[0]
        self.current_state = self._create_state(initial_best_point, r[0] if r else None)
        

        if np.any(np.isnan(self.current_state)) or np.any(np.isinf(self.current_state)):
            self.log.warning("Initial state contains NaN/Inf, resetting")
            self.current_state = np.zeros(self.state_dim, dtype=np.float32)
        

        current_best_point = initial_point
        try:
            while episode < self.max_episodes and self.explored_point < self.max_exploration_points:
                if (time.time() - timer) >= self.timeout:
                    self.log.info(f"timeout: {self.timeout}s")
                    break
                
                episode_reward = 0
                episode_length = 0
                done = False

                exploration_phase = self.explored_point / self.max_exploration_points
                
                while not done and episode_length < self.max_steps_per_episode:
                    if (time.time() - timer) >= self.timeout:

                        done = True
                        break

                    if np.random.rand() < self.epsilon:
                        actions = [np.random.randint(0, dim) for dim in self.action_dims]
                        log_probs_b = [np.log(1.0 / dim) for dim in self.action_dims]
                    else:
                        actions, log_probs_b = self.sac_agent.select_action(
                                self.current_state,
                                evaluate=False
                        )


                    new_point = self._action_indices_to_point(actions)
                    is_new_point = True
                    if (time.time() - timer) >= self.timeout:

                        done = True
                        break

                    r = self.get_results([new_point])
                    
                    reward = 0.0
                    result_obj = None
                    
                    if r and len(r) > 0:
                        result_obj = r[0]
                        self.update_best(result_obj)

                        reward = self.reward_shaper.shape_reward(
                            result_obj,
                            is_new_point,
                            exploration_phase
                        )
                        self.explored_point += 1

                        self._track_quality_history()


                    next_state = self._create_state(new_point, result_obj)
                    

                    if np.any(np.isnan(next_state)) or np.any(np.isinf(next_state)):
                        self.log.warning("Next state contains NaN/Inf")
                        next_state = self.current_state.copy()


                    done = (episode_length >= self.max_steps_per_episode - 1)

                    self.sac_agent.store_transition(
                        self.current_state,
                        actions,
                        reward,
                        next_state,
                        done,
                        log_probs_b
                    )
                    

                    if self.explored_point > self.sac_agent.start_steps:
                        update_info = self.sac_agent.update()
                        if update_info:
                            q_value = update_info.get('q_value', 0)
                            entropy = update_info.get('entropy', 0)
                                
                            if not np.isnan(q_value) and not np.isinf(q_value):
                                self.q_value_history.append(q_value)
                            if not np.isnan(entropy) and not np.isinf(entropy):
                                self.entropy_history.append(entropy)
                    

                    self.current_state = next_state
                    episode_reward += reward
                    episode_length += 1
                    if (time.time() - timer) >= self.timeout:

                        break


                

                if not np.isnan(episode_reward) and not np.isinf(episode_reward):
                    self.episode_rewards.append(episode_reward)
                

                self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            

            self.log.log_info(f"\ncomplete！")
            self.log.info(f"explored: {self.explored_point} points")
            self.log.info(f"best points: {len(self.best_results_dict)} ")
            
        except Exception as e:
            self.log.error(f"failed: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def _save_results(self):

        import os
        
        
        
        
        self.log.info('Best Results Found:')
        i = 1
        
        with open(join('/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/Best_result/simple_sac', 
                      f'{self.kernel_name}.pickle'), 'wb') as handle:
            pickle.dump(self.best_results_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
        

        




        
        
        for _, result in sorted(self.best_results_dict.items()):
            attrs = vars(result)
            self.log.info(f'Design {i}')
            self.log.info(', '.join("%s: %s" % item for item in attrs.items()))
            i += 1
        

        