
import time
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from collections import deque
from result import Result
from parameter import gen_key_from_design_point
from dse import Explorer
import pickle
from config import FLAGS
from os.path import join
from copy import deepcopy
import random


class ActorCriticNetwork(nn.Module):

    
    def __init__(self, state_dim: int, action_dims: List[int], device: str = 'cuda:0'):
        super().__init__()
        self.device = device
        self.action_dims = action_dims
        

        self.common_fc1 = nn.Linear(state_dim, 256)
        self.common_fc2 = nn.Linear(256, 256)
        self.common_fc3 = nn.Linear(256, 128)
        

        self.actor_heads = nn.ModuleList([
            nn.Linear(128, dim) for dim in action_dims
        ])
        

        self.critic = nn.Linear(128, 1)
        

        self.optimizer = Adam(self.parameters(), lr=1e-3)
        self.lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(
            self.optimizer, gamma=0.9
        )
        
        self.to(device)
    
    def forward(self, state):


        x = F.leaky_relu(self.common_fc1(state), 0.3)
        x = F.leaky_relu(self.common_fc2(x), 0.1)
        x = torch.tanh(self.common_fc3(x))
        

        action_probs = []
        for head in self.actor_heads:
            probs = F.softmax(head(x), dim=-1)
            action_probs.append(probs)
        

        value = self.critic(x)
        
        return action_probs, value


class IronmanProExplorer(Explorer):

    
    def __init__(self, path_kernel: str, kernel_name: str, path_graph: str,
                 run_dse: bool = True, prune_invalid: bool = False,
                 point: Optional[Dict[str, Any]] = None):

        

        super().__init__(path_kernel, kernel_name, path_graph, False, prune_invalid)
        

        self.device = FLAGS.device if hasattr(FLAGS, 'device') else \
                     ('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.param_names = list(self.ds.keys())
        

        self._initialize_param_options()
        self.max_exploration_points = self.max_explored_point

        self._initialize_network()
        

        self.gamma = 0.6
        self.epsilon = 0.5
        self.epsilon_decay_step = 1000
        self.huber_loss = nn.HuberLoss()
        self.quality_history = {} 

        self.action_probs_history = []
        self.action_probs_history_0 = []
        self.action_probs_history_1 = []
        self.action_history = []
        self.critic_value_history = []
        self.state_history = []
        self.rewards_history = []
        self.episode_rewards = []
        

        self.solution_mark = {}
        self.solution_set = {}
        

        self.max_episodes = getattr(FLAGS, 'ironman_max_episodes', self.max_explored_point // 30)
        self.max_steps_per_episode = getattr(FLAGS, 'ironman_max_steps', 100)
        self.timeout = getattr(FLAGS, 'ironman_timeout', 60*60)
        
        self.log.info(f"kernel_name: {kernel_name}")

        self.log.info(f"action_dims: {self.action_dims}")
        
        if run_dse:
            self.run()
            self._save_results()
    
    def _initialize_param_options(self):

        self.action_dims = []
        self.param_options = {}
        
        defaults_dict, config_options, _ = self.get_config_dafault_options()
        self.param_options = config_options
        
        for param_name in self.param_names:
            options = config_options[param_name]
            self.action_dims.append(len(options))
    
    def _initialize_network(self):


        self.state_dim = (
            len(self.param_names) +
            4 +
            3
        )
        

        self.ac_network = ActorCriticNetwork(
            state_dim=self.state_dim,
            action_dims=self.action_dims,
            device=self.device
        )
        
        self.log.info(f"state_dim: {self.state_dim}")
    
    def _create_state(self, point: Dict[str, Any], 
                     last_result: Optional[Result] = None) -> torch.Tensor:

        state = []
        

        for param_name in self.param_names:
            value = point.get(param_name, 0)
            options = self.param_options[param_name]
            
            if value in options:
                normalized = options.index(value) / max(len(options) - 1, 1)
            else:
                normalized = 0.0
            state.append(normalized)
        

        if last_result and hasattr(last_result, 'res_util'):
            for key in ['util-BRAM', 'util-DSP', 'util-LUT', 'util-FF']:
                if key in last_result.res_util:
                    value = last_result.res_util[key]
                    if isinstance(value, (int, float)):
                        state.append(min(value, 1.0))
                    else:
                        state.append(0.5)
                else:
                    state.append(0.5)
        else:
            state.extend([0.5] * 4)
        


        if self.best_result and hasattr(self.best_result, 'perf'):
            best_perf_norm = 1.0 / (1.0 + self.best_result.perf / 100.0)
        else:
            best_perf_norm = 0.0
        state.append(best_perf_norm)
        

        progress = min(self.explored_point / self.max_explored_point, 1.0)
        state.append(progress)
        

        design_ratio = len(self.key_perf_dict) / max(self.num_top_designs, 1)
        state.append(min(design_ratio, 1.0))
        
        return torch.tensor(state, dtype=torch.float32, device=self.device)
    

    def _select_action(self, state: torch.Tensor, epsilon: float) -> Tuple[List[int], List[float]]:

        actions = []
        probs_for_is = []
        
        with torch.no_grad():
            action_probs, _ = self.ac_network(state.unsqueeze(0))
        
        for i, probs in enumerate(action_probs):
            probs = probs.squeeze()
            

            if random.random() < epsilon:
                action = random.randint(0, len(probs) - 1)
            else:
                action = torch.argmax(probs).item()
            
            actions.append(action)
            probs_for_is.append(float(probs[action].item()))
        
        return actions, probs_for_is
    
    def _compute_reward(self, result: Result) -> float:

        if not result or not hasattr(result, 'valid') or not result.valid:
            return float(-1.0)
        
        reward = 0.0
        

        if hasattr(result, 'perf'):
            perf_reward = 1.0 / (1.0 + result.perf / 100.0)
            reward += perf_reward
        

        if hasattr(result, 'res_util'):
            util_penalty = 0.0
            for key in ['util-BRAM', 'util-DSP', 'util-LUT', 'util-FF']:
                if key in result.res_util:
                    value = result.res_util[key]
                    if isinstance(value, (int, float)) and value > 1.0:
                        util_penalty += (value - 1.0)
            reward -= util_penalty * 0.5
        
        return float(reward)
    

    def _update_network(self):

        if len(self.state_history) == 0:
            return
        

        discounted_returns = []
        G = 0.0
        
        for reward in reversed(self.rewards_history):
            G = float(reward) + self.gamma * G
            discounted_returns.insert(0, G)
        

        returns = torch.tensor(discounted_returns, dtype=torch.float32, device=self.device)
        

        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        

        states = torch.stack(self.state_history).to(dtype=torch.float32)
        
        with torch.no_grad():
            _, values = self.ac_network(states)
            values = values.squeeze().to(dtype=torch.float32)
        

        advantages = (returns - values).to(dtype=torch.float32)
        

        actor_losses = []
        critic_losses = []
        
        batch_start = 0
        for i, actions in enumerate(self.action_history):
            state = states[i:i+1]
            

            action_probs, value = self.ac_network(state)
            value = value.squeeze()
            

            for j, action_idx in enumerate(actions):
                probs = action_probs[j].squeeze()
                

                log_prob = torch.log(probs[action_idx] + 1e-10)
                

                prob_0 = float(self.action_probs_history_0[batch_start + j])
                prob_1 = float(self.action_probs_history_1[batch_start + j])
                is_weight = min(prob_1 / (prob_0 + 1e-10), 1.0)
                is_weight = torch.tensor(is_weight, dtype=torch.float32, device=self.device)
                

                actor_loss = -log_prob * advantages[i].detach() * is_weight
                actor_losses.append(actor_loss)
            
            batch_start += len(actions)
            

            critic_loss = self.huber_loss(value, returns[i].detach())
            critic_losses.append(critic_loss)
        

        total_loss = torch.stack([l.to(dtype=torch.float32) for l in actor_losses]).sum() + \
                    torch.stack([l.to(dtype=torch.float32) for l in critic_losses]).sum()
        

        self.ac_network.optimizer.zero_grad()
        total_loss.backward()
        

        torch.nn.utils.clip_grad_norm_(self.ac_network.parameters(), 1.0)
        
        self.ac_network.optimizer.step()
    
    def _actions_to_point(self, actions: List[int]) -> Dict[str, Any]:

        point = {}
        for i, param_name in enumerate(self.param_names):
            options = self.param_options[param_name]
            idx = min(actions[i], len(options) - 1)
            point[param_name] = options[idx]
        return point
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
        epsilon_reduced = False
        
        try:
            while self.explored_point < self.max_explored_point:
                if (time.time() - timer) >= self.timeout:
                    self.log.info(f"timeout :{self.timeout}")
                    break
                if self.explored_point >= self.max_exploration_points:
                    break

                state = self._reset_episode()
                episode_reward = 0
                

                if episode > self.epsilon_decay_step and not epsilon_reduced:
                    self.epsilon /= 2
                    epsilon_reduced = True
                    self.log.info(f"Epsilon: {self.epsilon}")
                
                for step in range(self.max_steps_per_episode):

                    actions, probs_0 = self._select_action(state, self.epsilon)
                    

                    self.action_probs_history_0.extend(probs_0)
                    

                    point = self._actions_to_point(actions)
                    results = self.get_results([point])
                    
                    if results and len(results) > 0:
                        result = results[0]
                        self.update_best(result)
                        reward = self._compute_reward(result)
                        self.explored_point += 1
                        self._track_quality_history()
                        if self.explored_point >= self.max_exploration_points:

                            break
                    else:
                        reward = -1.0
                        result = None
                    

                    self.state_history.append(state)
                    self.action_history.append(actions)
                    self.rewards_history.append(float(reward))
                    episode_reward += reward
                    

                    with torch.no_grad():
                        action_probs, _ = self.ac_network(state.unsqueeze(0))
                        probs_1 = [
                            probs.squeeze()[actions[i]].item() 
                            for i, probs in enumerate(action_probs)
                        ]
                    self.action_probs_history_1.extend(probs_1)
                    

                    state = self._create_state(point, result)
                    if self.explored_point >= self.max_exploration_points:
                        break

                    if step >= self.max_steps_per_episode - 1:
                        break
                

                self._update_network()
                

                self.action_probs_history.clear()
                self.action_probs_history_0.clear()
                self.action_probs_history_1.clear()
                self.action_history.clear()
                self.critic_value_history.clear()
                self.state_history.clear()
                self.rewards_history.clear()
                

                self.episode_rewards.append(episode_reward)
                

                if episode % 100 == 0:
                    self.log.info(f"Episode {episode}/{self.max_episodes}")
                    self.log.info(f"  explored_point: {self.explored_point}")
                    if self.best_result:
                        self.log.info(f"  perf: {self.best_result.perf}")
                    avg_reward = np.mean(self.episode_rewards[-10:]) if self.episode_rewards else 0

                

                if episode % 2000 == 0:
                    self.ac_network.lr_scheduler.step()
                
                episode += 1
            
            self.log.log_info(f"\ncomplete！")
            self.log.info(f"explored_point: {self.explored_point}")
            self.log.info(f"best design : {len(self.best_results_dict)} ")
            
        except Exception as e:

            import traceback
            traceback.print_exc()
            raise
    
    def _reset_episode(self) -> torch.Tensor:
        """重置episode并返回初始状态"""

        init_point = self._generate_random_point()
        results = self.get_results(init_point)
        
        if results and len(results) > 0:
            self.update_best(results[0])
            return self._create_state(init_point[0], results[0])
        else:
            return self._create_state(init_point[0], None)
    
    def _generate_random_point(self):
        defaults_dict, config_options, config_cond = self.get_config_dafault_options()

        init_cand = []
        init_solution = {}
        for key, value in config_options.items():
            init_solution[key] = value[random.randint(0, len(value) - 1)]
        init_cand.append(init_solution)
        return init_cand
    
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
        """保存结果"""
        import os
        os.makedirs('/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/Best_result/ironman_pro', exist_ok=True)
        
        
        
        self.log.info('Best Results Found:')
        i = 1
        
        with open(join('/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/Best_result/ironman_pro', 
                      f'{self.kernel_name}.pickle'), 'wb') as handle:
            pickle.dump(self.best_results_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
        with open(join('/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/src/quality/ironmanpro_quality_history', 
                      f'{self.kernel_name}.pickle'), 'wb') as handle:
            pickle.dump(self.quality_history, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
        for _, result in sorted(self.best_results_dict.items()):
            attrs = vars(result)
            self.log.info(f'Design {i}')
            self.log.info(', '.join("%s: %s" % item for item in attrs.items()))
            i += 1
        
