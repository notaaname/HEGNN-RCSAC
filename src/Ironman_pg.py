
import time
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR
from result import Result
from parameter import gen_key_from_design_point
from dse import Explorer
import pickle
from config import FLAGS
from os.path import join
from copy import deepcopy
import random
from collections import deque


class PolicyGradientNetwork(nn.Module):

    
    def __init__(self, num_inputs: int, num_actions_list: List[int], device: str = 'cuda:0'):
        super().__init__()
        self.device = device
        self.num_actions_list = num_actions_list
        

        num_hidden_1 = 128
        num_hidden_2 = 64
        

        self.fc1 = nn.Linear(num_inputs, num_hidden_1)
        self.fc2 = nn.Linear(num_hidden_1, num_hidden_1)
        self.fc3 = nn.Linear(num_hidden_1, num_hidden_2)
        

        self.action_heads = nn.ModuleList([
            nn.Linear(num_hidden_2, num_actions) 
            for num_actions in num_actions_list
        ])
        
        self.to(device)
    
    def forward(self, x):


        x = F.leaky_relu(self.fc1(x), negative_slope=0.3)
        x = F.leaky_relu(self.fc2(x), negative_slope=0.1)
        x = F.leaky_relu(self.fc3(x), negative_slope=0.005)
        

        action_probs = []
        for head in self.action_heads:
            probs = F.softmax(head(x), dim=-1)
            action_probs.append(probs)
        
        return action_probs


class PolicyGradientSACExplorer(Explorer):

    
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
        
        self.param_names = list(self.ds.keys())
        self.max_exploration_points = self.max_explored_point

        self.gamma = 0.95
        self.alpha = 0.002
        self.lambda0 = 0.996
        self.lr = 3e-4
        self.epsilon = 0.2
        self.epsilon_threshold = 1500
        self.quality_history = {} 

        self.solution_mark = dict()
        self.solution_set = dict()
        self.max_solutions_per_config = 5
        

        self.num_per_dsp = 2
        self._load_or_generate_dsp_targets()
        

        self._initialize_param_options()
        

        self._initialize_policy_network()
        

        self.action_probs_history = []
        self.action_probs_history_0 = []
        self.action_probs_history_1 = []
        self.action_history = []
        self.state_history = []
        self.rewards_history = []
        self.episode_rewards = []
        self.running_reward = 0
        

        self.max_episodes = getattr(FLAGS, 'pg_max_episodes', self.max_explored_point // 30)
        self.max_steps_per_episode = getattr(FLAGS, 'pg_max_steps', 50)
        self.timeout = getattr(FLAGS, 'pg_timeout', 60*60)
        

        self.p00 = [0.1, 0.9]
        

        
        if run_dse:
            self.run()
            self._save_results()
    
    def _load_or_generate_dsp_targets(self):

        try:

            with open('graph_index_dsp_target', 'rb') as fp:
                self.g_ind_dsp_tar = pickle.load(fp)
            self.total_trials = len(self.g_ind_dsp_tar)

        except:

            self.g_ind_dsp_tar = []
            for i in range(10):
                for dsp in [20, 40, 60, 80, 100]:
                    self.g_ind_dsp_tar.append([i, dsp])
            self.total_trials = len(self.g_ind_dsp_tar)

    
    def _initialize_param_options(self):

        self.action_dims = []
        self.param_options = {}
        
        defaults_dict, config_options, _ = self.get_config_dafault_options()
        self.param_options = config_options
        
        for param_name in self.param_names:
            options = config_options.get(param_name, [1, 2, 4, 8, 16, 32])
            self.action_dims.append(len(options))
    
    def _initialize_policy_network(self):


        self.num_inputs = 210
        

        self.policy_net = PolicyGradientNetwork(
            num_inputs=self.num_inputs,
            num_actions_list=self.action_dims,
            device=self.device
        )
        

        self.optimizer = Adam(self.policy_net.parameters(), lr=self.lr)

        self.lr_scheduler = ExponentialLR(
            optimizer=self.optimizer,
            gamma=0.995
        )
        

    
    def _create_state(self, point: Dict[str, Any], 
                     result: Optional[Result] = None,
                     dsp_target: int = 50,
                     non_assigned_counter: int = 0) -> torch.Tensor:
        """创建状态（210维）"""
        state = []
        

        for param_name in self.param_names:
            value = point.get(param_name, 0)
            options = self.param_options[param_name]
            
            if value in options:
                normalized = options.index(value) / max(len(options) - 1, 1)
            else:
                normalized = 0.0
            state.append(normalized)
        

        state.append(dsp_target / 100.0)
        state.append(non_assigned_counter / 100.0)
        

        if result and hasattr(result, 'perf'):
            perf_norm = 1.0 / (1.0 + result.perf / 10000.0)
        else:
            perf_norm = 0.5
        state.append(perf_norm)
        

        if result and hasattr(result, 'res_util'):
            for key in ['util-BRAM', 'util-DSP', 'util-LUT', 'util-FF']:
                util_value = result.res_util.get(key, 0.5)
                if isinstance(util_value, (int, float)):
                    util_value = np.clip(util_value, 0, 1)
                else:
                    util_value = 0.5
                state.append(util_value)
        else:
            state.extend([0.5] * 4)
        

        while len(state) < self.num_inputs:

            if self.episode_rewards:
                state.append(np.tanh(np.mean(self.episode_rewards[-10:]) / 10.0))
            else:
                state.append(0.0)
        

        state = state[:self.num_inputs]
        
        return torch.tensor(state, dtype=torch.float32, device=self.device)
    
    def _select_action(self, state: torch.Tensor, 
                      non_assigned_counter: int,
                      target_dsp: int) -> Tuple[List[int], List[float], List[float]]:
        """选择动作（Policy Gradient风格）"""
        actions = []
        probs_0 = []
        probs_1 = []
        
        with torch.no_grad():
            action_probs = self.policy_net(state.unsqueeze(0))
        
        for i, probs in enumerate(action_probs):
            probs = probs.squeeze()
            probs_np = probs.cpu().numpy()
            

            if np.random.rand() > (1 - self.epsilon):

                action = np.random.randint(0, len(probs))
                probs_0.append(np.clip(probs_np[action], 1e-15, 1.0))
            elif non_assigned_counter >= 2 * target_dsp + 20:

                if len(probs_np) == 2:
                    action = np.random.choice(2, p=self.p00)
                    probs_0.append(self.p00[action])
                else:
                    action = np.random.choice(len(probs_np), p=probs_np)
                    probs_0.append(probs_np[action])
            else:

                action = np.random.choice(len(probs_np), p=probs_np)
                probs_0.append(np.clip(probs_np[action], 1e-15, 1.0))
            
            probs_1.append(np.clip(probs_np[action], 1e-15, 1.0))
            actions.append(action)
        
        return actions, probs_0, probs_1
    
    def _compute_reward(self, result: Result, lut: float, dsp: float, cp: float) -> float:

        reward = 0.0
        

        reward += (100 - lut) / 100.0 * 10

        reward -= (100 - dsp) / 100.0 * 5
        

        reward += (100 - cp) / 100.0 * 10
        
        return reward
    
    def _update_solution_set(self, graph_index: int, dsp: int, lut: int, 
                            action_history: List[List[int]]):

        key = (graph_index, dsp)
        
        if key in self.solution_mark:
            if len(self.solution_mark[key]) == self.max_solutions_per_config:
                if lut < max(self.solution_mark[key]):
                    max_index = self.solution_mark[key].index(max(self.solution_mark[key]))
                    self.solution_mark[key].pop(max_index)
                    self.solution_set[key].pop(max_index)
                    self.solution_mark[key].append(lut)
                    self.solution_set[key].append(action_history.copy())
            else:
                self.solution_mark[key].append(lut)
                self.solution_set[key].append(action_history.copy())
        else:
            self.solution_mark[key] = [lut]
            self.solution_set[key] = [action_history.copy()]
    
    def _update_policy_network(self):

        if not self.rewards_history:
            return
        

        returns = []
        discounted_sum = 0
        for r in reversed(self.rewards_history):
            discounted_sum = r + self.gamma * discounted_sum
            returns.insert(0, discounted_sum)
        

        returns = torch.tensor(returns, dtype=torch.float32, device=self.device)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        

        policy_losses = []
        
        for i in range(len(self.state_history)):
            state = self.state_history[i]
            action_probs = self.policy_net(state.unsqueeze(0))
            
            log_prob = 0
            for j, action_idx in enumerate(self.action_history[i]):
                probs = action_probs[j].squeeze()
                if not torch.isnan(probs).any():
                    log_prob += torch.log(torch.clamp(probs[action_idx], min=1e-15))
                else:
                    log_prob += torch.log(torch.tensor(0.5, device=self.device))
            
            policy_losses.append(-log_prob * returns[i])
        

        loss = torch.stack(policy_losses).mean()
        
        self.optimizer.zero_grad()
        loss.backward()
        


        
        self.optimizer.step()
    def _reset_episode(self) -> torch.Tensor:


        init_point = self._generate_random_point()
        results = self.get_results(init_point)
        
        if results and len(results) > 0:
            self.update_best(results[0])
            return self._create_state(init_point[0], results[0])
        else:
            return self._create_state(init_point[0], None)
    
    def _track_quality_history(self):


        current_qualities = []
        for (quality, point_key) in self.best_results_dict.keys():
            current_qualities.append(quality)
        

        current_qualities.sort()
        

        self.quality_history[self.explored_point] = current_qualities
        
        return current_qualities
    def run(self):


        
        timer = time.time()
        episode = 0
        ff = 0
        episode_count = 0
        try:
            
            for i in range(int(self.max_episodes)):
                if (time.time() - timer) >= self.timeout:

                    break
                if self.explored_point >= self.max_exploration_points:
                    break

                ind = int(np.remainder(np.floor(i / self.num_per_dsp), self.total_trials))
                graph_index = int(self.g_ind_dsp_tar[ind][0])
                dsp_target = int(self.g_ind_dsp_tar[ind][1])



                state = self._reset_episode()

                episode_reward = 0
                non_assigned_counter = 0


                if i > self.epsilon_threshold and ff == 0:
                    self.epsilon = self.epsilon / 2
                    ff = 1


                for timestep in range(1, self.max_steps_per_episode):

                    actions, probs_0, probs_1 = self._select_action(
                        state, non_assigned_counter, dsp_target
                    )


                    self.state_history.append(state)
                    self.action_probs_history_0.extend(probs_0)
                    self.action_probs_history_1.extend(probs_1)
                    self.action_history.append(actions)


                    new_point = self._action_indices_to_point(actions)


                    results = self.get_results([new_point])

                    if results and len(results) > 0:
                        result = results[0]
                        self.update_best(result)


                        lut = result.res_util.get('util-LUT', 0.5) * 100 if hasattr(result, 'res_util') else 50
                        dsp = result.res_util.get('util-DSP', 0.5) * 100 if hasattr(result, 'res_util') else 50
                        cp = result.perf if hasattr(result, 'perf') else 10000


                        reward = self._compute_reward(result, lut, dsp, cp)
                        self.rewards_history.append(reward)
                        episode_reward += reward


                        self._update_solution_set(graph_index, int(dsp), int(lut),
                                                    self.action_history)


                        state = self._create_state(new_point, result, dsp_target,
                                                    non_assigned_counter)


                        non_assigned_counter += 1
                        self.explored_point += 1
                        self._track_quality_history()
                        if self.explored_point >= self.max_exploration_points:

                            break


                        self.log.debug(f"LUT: {lut:.1f}, DSP: {dsp:.1f}, CP: {cp}")


                        if timestep >= self.max_steps_per_episode - 1:
                            break
                    else:

                        reward = -1.0
                        self.rewards_history.append(reward)
                        episode_reward += reward
                        if self.explored_point >= self.max_exploration_points:
                            break
                        break


                self._update_policy_network()


                self.running_reward = 0.05 * episode_reward + 0.95 * self.running_reward


                self.action_probs_history.clear()
                self.action_probs_history_0.clear()
                self.action_probs_history_1.clear()
                self.action_history.clear()
                self.rewards_history.clear()
                self.state_history.clear()


                self.episode_rewards.append(episode_reward)
                episode_count += 1


                if episode_count % 10 == 0:
                    self.log.info(f"Running reward: {self.running_reward:.2f} at episode {episode_count}")

            


            
        except Exception as e:

            import traceback
            traceback.print_exc()
            raise
    
    def _generate_random_point(self):
        defaults_dict, config_options, config_cond = self.get_config_dafault_options()

        init_cand = []
        init_solution = {}
        for key, value in config_options.items():
            init_solution[key] = value[random.randint(0, len(value) - 1)]
        init_cand.append(init_solution)
        return init_cand
    
    def _action_indices_to_point(self, action_indices: List[int]) -> Dict[str, Any]:

        point = {}
        for i, param_name in enumerate(self.param_names):
            options = self.param_options[param_name]
            idx = min(action_indices[i], len(options) - 1)
            point[param_name] = options[idx]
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
    
    def _save_results(self):

        import os
        os.makedirs('/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/Best_result/policy_gradient', exist_ok=True)
        
        
        
        self.log.info('Best Results Found:')
        i = 1
        
        with open(join('/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/Best_result/policy_gradient', 
                      f'{self.kernel_name}.pickle'), 'wb') as handle:
            pickle.dump(self.best_results_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
        with open(join('/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/src/quality/policy_gradient_quality_history', 
                      f'{self.kernel_name}.pickle'), 'wb') as handle:
            pickle.dump(self.quality_history, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
        for _, result in sorted(self.best_results_dict.items()):
            attrs = vars(result)
            self.log.info(f'Design {i}')
            self.log.info(', '.join("%s: %s" % item for item in attrs.items()))
            i += 1
        
