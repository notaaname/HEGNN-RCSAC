
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from collections import deque
import random

class ReplayBuffer:

    def __init__(self, capacity: int = 100000, device: str = 'cuda:0'):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.device = device
    
    def push(self, state, actions, reward, next_state, done,log_prob_b=None):
        self.buffer.append((state, actions, reward, next_state, done,log_prob_b))
    
    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        
        states, actions, rewards, next_states, dones,log_prob_b = zip(*batch)
        

        states = torch.FloatTensor(np.array(states)).to(self.device)
        

        actions_list = []
        for i in range(len(actions[0])):
            action_i = torch.LongTensor([a[i] for a in actions]).to(self.device)
            actions_list.append(action_i)
        
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        log_probs_b_processed = []
        for lp in log_prob_b:
            if lp is None:
                log_probs_b_processed.append(0.0)
            elif isinstance(lp, (list, tuple)):

                log_probs_b_processed.append(sum(lp))
            elif isinstance(lp, (int, float)):
                log_probs_b_processed.append(float(lp))
            else:
                try:
                    log_probs_b_processed.append(float(lp))
                except:
                    print(f"Warning: Cannot process log_prob_b: {lp}, using 0.0")
                    log_probs_b_processed.append(0.0)
        
        log_prob_b_tensor = torch.FloatTensor(log_probs_b_processed).unsqueeze(1).to(self.device)

        return states, actions_list, rewards, next_states, dones,log_prob_b_tensor
    
    def __len__(self):
        return len(self.buffer)

class PrioritizedReplayBuffer(ReplayBuffer):

    
    def __init__(self, capacity: int = 100000, alpha: float = 0.6, device: str = 'cpu'):
        super().__init__(capacity, device)
        self.priorities = deque(maxlen=capacity)
        self.alpha = alpha
        self.pos = 0
        self.beta = 0.4
        self.beta_increment = 0.001
    
    def push(self, state, actions, reward, next_state, done,log_prob_b):
        max_priority = max(self.priorities) if self.priorities else 1.0
        

        if np.isnan(max_priority) or np.isinf(max_priority):
            max_priority = 1.0
        
        super().push(state, actions, reward, next_state, done,log_prob_b)
        self.priorities.append(max_priority)
    
    def sample(self, batch_size: int):
        if len(self.buffer) == self.capacity:
            priorities = np.array(self.priorities)
        else:
            priorities = np.array(list(self.priorities))
        

        priorities = np.nan_to_num(priorities, nan=1.0, posinf=1000.0, neginf=0.1)
        priorities = np.maximum(priorities, 1e-6)
        

        probs = priorities ** self.alpha
        probs = probs / probs.sum()
        

        if np.any(np.isnan(probs)):
            print("Warning: NaN in sampling probabilities, using uniform sampling")
            probs = np.ones(len(self.buffer)) / len(self.buffer)
        

        try:
            indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        except ValueError as e:
            print(f"Sampling error: {e}, using uniform sampling")
            indices = np.random.choice(len(self.buffer), batch_size)
        
        samples = [self.buffer[idx] for idx in indices]
        

        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-self.beta)
        weights = weights / weights.max()
        weights = np.nan_to_num(weights, nan=1.0)
        weights = torch.FloatTensor(weights).unsqueeze(1).to(self.device)
        

        self.beta = min(1.0, self.beta + self.beta_increment)
        
        batch = list(zip(*samples))
        states = torch.FloatTensor(np.array(batch[0])).to(self.device)
        
        actions_list = []
        for i in range(len(batch[1][0])):
            action_i = torch.LongTensor([a[i] for a in batch[1]]).to(self.device)
            actions_list.append(action_i)
        
        rewards = torch.FloatTensor(batch[2]).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array(batch[3])).to(self.device)
        dones = torch.FloatTensor(batch[4]).unsqueeze(1).to(self.device)

        log_probs_b = batch[5]
        

        log_probs_b_processed = []
        for lp in log_probs_b:
            if lp is None:

                log_probs_b_processed.append(0.0)
            elif isinstance(lp, (list, tuple)):

                log_probs_b_processed.append(sum(lp))
            elif isinstance(lp, (int, float)):

                log_probs_b_processed.append(float(lp))
            else:

                try:
                    log_probs_b_processed.append(float(lp))
                except:
                    print(f"Warning: Cannot process log_prob_b: {lp}, using 0.0")
                    log_probs_b_processed.append(0.0)
        

        log_prob_b = torch.FloatTensor(log_probs_b_processed).unsqueeze(1).to(self.device)

        return states, actions_list, rewards, next_states, dones, weights, indices,log_prob_b
    
    def update_priorities(self, indices, errors):
        for idx, error in zip(indices, errors):
            error = float(error)

            if np.isnan(error) or np.isinf(error):
                error = 1.0
            priority = (abs(error) + 1e-6) ** self.alpha
            priority = np.clip(priority, 1e-6, 1000.0)
            self.priorities[idx] = priority

class SACAgent:

    
    def __init__(self,
                 state_dim: int,
                 action_dims: List[int],
                 device: str = 'cuda:0',

                 actor_lr: float = 3e-4,
                 critic_lr: float = 3e-4,
                 alpha_lr: float = 3e-4,

                 gamma: float = 0.99,
                 tau: float = 0.005,
                 alpha: float = 0.2,
                 auto_entropy_tuning: bool = True,

                 buffer_size: int = 100000,
                 batch_size: int = 256,

                 start_steps: int = 1000,
                 update_every: int = 1,
                 update_after: int = 1000,
                 use_prioritized_replay: bool = True,
                 R_bar: float = 0.0,
                 eta: float =0.0625
                  ):
        self.critic_lr = critic_lr
        self.device = device
        self.action_dims = action_dims
        self.num_params = len(action_dims)
        self.R_bar = R_bar
        self.eta = eta
        self.alpha = alpha

        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.start_steps = start_steps
        self.update_every = update_every
        self.update_after = update_after
        

        from a_SAC_Network_Ver import SACNetwork
        

        self.network = SACNetwork(
            state_dim=state_dim,
            action_dims=action_dims,
            device=device
        )
        

        self.actor_optimizer = optim.Adam(
            list(self.network.actor['shared'].parameters()) + 
            list(self.network.actor['heads'].parameters()),
            lr=actor_lr
        )
        
        self.q1_optimizer = optim.Adam(self.network.q1.parameters(), lr=critic_lr)
        self.q2_optimizer = optim.Adam(self.network.q2.parameters(), lr=critic_lr)
        

        self.auto_entropy_tuning = auto_entropy_tuning
        if auto_entropy_tuning:

            self.target_entropy = -sum(np.log(dim) for dim in action_dims)
            self.alpha_optimizer = optim.Adam([self.network.log_alpha], lr=alpha_lr)
        else:
            self.network.log_alpha.data = torch.tensor(np.log(alpha))
        

        if use_prioritized_replay:
            self.replay_buffer = PrioritizedReplayBuffer(buffer_size, device=device)
        else:
            self.replay_buffer = ReplayBuffer(buffer_size, device=device)
        self.use_prioritized_replay = use_prioritized_replay
        

        self.total_steps = 0
        self.updates = 0
        self.training_stats = {
            'actor_loss': [],
            'q1_loss': [],
            'q2_loss': [],
            'alpha_loss': [],
            'alpha': [],
            'q_values': [],
            'entropy': []
        }
    
    def select_action(self, state: np.ndarray, evaluate: bool = False) -> Tuple[List[int], Optional[List[float]]]:


        if self.total_steps < self.start_steps and not evaluate:
            actions = [np.random.randint(0, dim) for dim in self.action_dims]
            return actions, None
        

        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            actions, log_probs_b = self.network.sample_action(state_tensor, deterministic=evaluate)
            
            actions = [a.item() if a.dim() == 0 else a.squeeze().item() for a in actions]
            
            if not evaluate:
                log_probs_b = [lp.item() if lp.dim() == 0 else lp.squeeze().item() for lp in log_probs_b]
                return actions, log_probs_b
            else:
                return actions, None
    
    def store_transition(self, state, actions, reward, next_state, done,log_probs_b):

        self.replay_buffer.push(state, actions, reward, next_state, done,log_probs_b)
        self.total_steps += 1


    def update(self):

        if len(self.replay_buffer) < self.batch_size:
            return None
        
        if self.total_steps < self.update_after:
            return None
        
        if self.total_steps % self.update_every != 0:
            return None
        

        if self.use_prioritized_replay:
            states, actions, rewards, next_states, dones, weights, indices, log_prob_b = \
                self.replay_buffer.sample(self.batch_size)
        else:
            states, actions, rewards, next_states, dones, log_prob_b = \
                self.replay_buffer.sample(self.batch_size)
            weights = torch.ones_like(rewards)
        



        with torch.no_grad():

            next_action_probs, next_log_probs = self.network.forward_actor(next_states)
            



            next_q = self.network.compute_expected_q_vectorized(
                next_states, 
                next_action_probs, 
                use_target=True
            )
            

            entropy = self.network.compute_entropy(next_action_probs)
            

            if entropy.dim() == 0:
                entropy_expanded = entropy.unsqueeze(0).expand(self.batch_size, 1)
            elif entropy.dim() == 1:
                entropy_expanded = entropy.unsqueeze(1)
            else:
                entropy_expanded = entropy
            

            target_q = rewards + (1 - dones) * self.gamma * (next_q + self.network.alpha * entropy_expanded)


        current_q1, current_q2 = self.network.forward_q(states, actions)
        

        td_errors = (current_q1 - target_q).abs().detach().cpu().numpy()
        

        _, log_prob_pi_current = self.network.sample_action(states)
        if isinstance(log_prob_pi_current, list):
            log_prob_pi_sum = torch.stack(log_prob_pi_current).sum(dim=0)
            if log_prob_pi_sum.dim() == 1:
                log_prob_pi_sum = log_prob_pi_sum.unsqueeze(1)
        else:
            log_prob_pi_sum = log_prob_pi_current
            if log_prob_pi_sum.dim() == 1:
                log_prob_pi_sum = log_prob_pi_sum.unsqueeze(1)
        
        rho_t = torch.exp(log_prob_pi_sum - log_prob_b)
        rho_t = torch.clamp(rho_t, 0.1, 10.0)
        

        mean_delta_t = td_errors.mean().item()
        mean_rho_t = rho_t.mean().item()
        self.R_bar += self.eta * mean_rho_t * mean_delta_t
        self.R_bar = np.clip(self.R_bar, -50.0, 50.0)
        

        q1_loss = (weights * F.mse_loss(current_q1, target_q, reduction='none')).mean()
        q2_loss = (weights * F.mse_loss(current_q2, target_q, reduction='none')).mean()
        

        self.q1_optimizer.zero_grad()
        q1_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.q1.parameters(), 1.0)
        self.q1_optimizer.step()
        
        self.q2_optimizer.zero_grad()
        q2_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.q2.parameters(), 1.0)
        self.q2_optimizer.step()
        



        action_probs, action_log_probs = self.network.forward_actor(states)
        



        expected_q = self.network.compute_expected_q_for_actor(states, action_probs)
        

        entropy = self.network.compute_entropy(action_probs)
        

        if entropy.dim() == 0:
            entropy_expanded = entropy.unsqueeze(0).expand(self.batch_size, 1)
        elif entropy.dim() == 1:
            entropy_expanded = entropy.unsqueeze(1)
        else:
            entropy_expanded = entropy
        
        actor_loss = -(expected_q + self.network.alpha * entropy_expanded).mean()
        

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.network.actor['shared'].parameters()) + 
            list(self.network.actor['heads'].parameters()), 
            1.0
        )
        self.actor_optimizer.step()
        



        alpha_loss = None
        if self.auto_entropy_tuning:
            if entropy.dim() == 0:
                entropy_for_alpha = entropy
            else:
                entropy_for_alpha = entropy.mean()
            
            alpha_loss = -(self.network.log_alpha * (entropy_for_alpha + self.target_entropy).detach()).mean()
            
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
        



        self.network.update_target_networks(self.tau)
        

        if self.use_prioritized_replay:
            self.replay_buffer.update_priorities(indices, td_errors.flatten())
        

        self.updates += 1
        self.training_stats['actor_loss'].append(actor_loss.item())
        self.training_stats['q1_loss'].append(q1_loss.item())
        self.training_stats['q2_loss'].append(q2_loss.item())
        if alpha_loss is not None:
            self.training_stats['alpha_loss'].append(alpha_loss.item())
        self.training_stats['alpha'].append(self.network.alpha.item())
        self.training_stats['q_values'].append(current_q1.mean().item())
        
        if entropy.dim() == 0:
            entropy_value = entropy.item()
        else:
            entropy_value = entropy.mean().item()
        self.training_stats['entropy'].append(entropy_value)
        

        if self.updates % 100 == 0:
            print(f"Update {self.updates}:")
            print(f"  Buffer size: {len(self.replay_buffer)}")
            print(f"  Alpha: {self.network.alpha.item():.4f}")
            print(f"  Entropy: {entropy_value:.4f}")
            print(f"  Q-value: {current_q1.mean().item():.2f}")
        
        return {
            'actor_loss': actor_loss.item(),
            'q1_loss': q1_loss.item(),
            'q2_loss': q2_loss.item(),
            'alpha': self.network.alpha.item(),
            'entropy': entropy_value,
            'q_value': current_q1.mean().item()
        }






        


        


        








        






            
















                    



                    



                

            


            


            








            



        


        








            




















        





        




        




        















                



                



        

        


        







        

        









        










            

            



        




        



        









        






        







        








    
    def save_model(self, path: str):
        """保存模型"""
        torch.save({
            'network_state': self.network.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'q1_optimizer': self.q1_optimizer.state_dict(),
            'q2_optimizer': self.q2_optimizer.state_dict(),
            'alpha_optimizer': self.alpha_optimizer.state_dict() if self.auto_entropy_tuning else None,
            'total_steps': self.total_steps,
            'updates': self.updates,
            'training_stats': self.training_stats
        }, path)
    
    def load_model(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint['network_state'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.q1_optimizer.load_state_dict(checkpoint['q1_optimizer'])
        self.q2_optimizer.load_state_dict(checkpoint['q2_optimizer'])
        if self.auto_entropy_tuning and checkpoint['alpha_optimizer']:
            self.alpha_optimizer.load_state_dict(checkpoint['alpha_optimizer'])
        self.total_steps = checkpoint['total_steps']
        self.updates = checkpoint['updates']
        self.training_stats = checkpoint['training_stats']