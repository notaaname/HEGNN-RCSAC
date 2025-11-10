
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Optional, Tuple, Any

class SACNetwork(nn.Module):

    
    def __init__(self, 
                 state_dim: int, 
                 action_dims: List[int],
                 hidden_dim: int = 256,
                 num_layers: int = 3,
                 device: str = 'cuda:0'):
        super(SACNetwork, self).__init__()
        
        self.state_dim = state_dim
        self.action_dims = action_dims
        self.num_params = len(action_dims)
        self.device = device
        

        self.actor = self._build_actor(state_dim, action_dims, hidden_dim, num_layers)
        

        self.q1 = self._build_q_network(state_dim, action_dims, hidden_dim, num_layers)
        self.q2 = self._build_q_network(state_dim, action_dims, hidden_dim, num_layers)
        

        self.q1_target = self._build_q_network(state_dim, action_dims, hidden_dim, num_layers)
        self.q2_target = self._build_q_network(state_dim, action_dims, hidden_dim, num_layers)
        
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        
        self.log_alpha = nn.Parameter(torch.zeros(1, requires_grad=True))
        
        self._initialize_weights()
        self.to(device)
    
    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.5)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
    
    def _build_actor(self, state_dim, action_dims, hidden_dim, num_layers):
        layers = []
        input_dim = state_dim
        
        for i in range(num_layers - 1):
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.Dropout(0.1))
            input_dim = hidden_dim
        
        shared = nn.Sequential(*layers)
        heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, action_dim)
            ) for action_dim in action_dims
        ])
        
        return nn.ModuleDict({'shared': shared, 'heads': heads})
    
    def _build_q_network(self, state_dim, action_dims, hidden_dim, num_layers):
        input_dim = state_dim + sum(action_dims)
        
        layers = []
        for i in range(num_layers - 1):
            layers.append(nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.LayerNorm(hidden_dim))
            input_dim = hidden_dim
        
        layers.append(nn.Linear(hidden_dim, 1))
        return nn.Sequential(*layers)
    
    def forward_actor(self, state):
        if state.dim() == 1:
            state = state.unsqueeze(0)
        
        if torch.isnan(state).any() or torch.isinf(state).any():
            state = torch.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0)
        
        features = self.actor['shared'](state)
        
        if torch.isnan(features).any() or torch.isinf(features).any():
            features = torch.randn_like(features) * 0.01
        
        action_probs = []
        action_log_probs = []
        
        for head in self.actor['heads']:
            logits = head(features)
            logits = torch.clamp(logits, min=-10, max=10)
            logits_max = logits.max(dim=-1, keepdim=True)[0]
            logits_stable = logits - logits_max
            
            if torch.isnan(logits_stable).any() or torch.isinf(logits_stable).any():
                batch_size = logits.shape[0]
                action_dim = logits.shape[-1]
                probs = torch.ones(batch_size, action_dim).to(self.device) / action_dim
                log_probs = torch.log(probs)
            else:
                probs = F.softmax(logits_stable, dim=-1)
                log_probs = F.log_softmax(logits_stable, dim=-1)
                probs = torch.clamp(probs, min=1e-8, max=1.0)
                probs = probs / probs.sum(dim=-1, keepdim=True)
                
                if torch.isnan(probs).any():
                    batch_size = probs.shape[0]
                    action_dim = probs.shape[-1]
                    probs = torch.ones(batch_size, action_dim).to(self.device) / action_dim
                    log_probs = torch.log(probs)
            
            action_probs.append(probs)
            action_log_probs.append(log_probs)
        
        return action_probs, action_log_probs
    
    def forward_q(self, state, actions):
        if state.dim() == 1:
            state = state.unsqueeze(0)
        
        action_one_hot = []
        for i, action in enumerate(actions):
            if action.dim() == 0:
                action = action.unsqueeze(0)
            one_hot = F.one_hot(action.long(), num_classes=self.action_dims[i]).float()
            action_one_hot.append(one_hot)
        
        if action_one_hot[0].dim() == 1:
            action_concat = torch.cat(action_one_hot, dim=-1).unsqueeze(0)
        else:
            action_concat = torch.cat(action_one_hot, dim=-1)
        
        sa = torch.cat([state, action_concat], dim=-1)
        q1 = self.q1(sa)
        q2 = self.q2(sa)
        
        return q1, q2
    
    def forward_q_target(self, state, actions):
        if state.dim() == 1:
            state = state.unsqueeze(0)
        
        action_one_hot = []
        for i, action in enumerate(actions):
            if action.dim() == 0:
                action = action.unsqueeze(0)
            one_hot = F.one_hot(action.long(), num_classes=self.action_dims[i]).float()
            action_one_hot.append(one_hot)
        
        if action_one_hot[0].dim() == 1:
            action_concat = torch.cat(action_one_hot, dim=-1).unsqueeze(0)
        else:
            action_concat = torch.cat(action_one_hot, dim=-1)
        
        sa = torch.cat([state, action_concat], dim=-1)
        
        with torch.no_grad():
            q1_target = self.q1_target(sa)
            q2_target = self.q2_target(sa)
        
        return q1_target, q2_target
    

    
    def compute_expected_q_for_critic(self, states, action_probs, use_target=False):

        batch_size = states.shape[0]
        

        deterministic_actions = [torch.argmax(probs, dim=-1) for probs in action_probs]
        
        q_net_1 = self.q1_target if use_target else self.q1
        q_net_2 = self.q2_target if use_target else self.q2
        
        expected_q_list = []
        
        for param_idx in range(self.num_params):
            action_dim = self.action_dims[param_idx]
            

            q_values_for_actions = []
            
            for action_idx in range(action_dim):

                actions_temp = []
                for i in range(self.num_params):
                    if i == param_idx:

                        actions_temp.append(
                            torch.full((batch_size,), action_idx, dtype=torch.long).to(self.device)
                        )
                    else:

                        actions_temp.append(deterministic_actions[i])
                

                if use_target:
                    with torch.no_grad():
                        q1, q2 = self.forward_q_target(states, actions_temp)
                else:
                    q1 = q_net_1(self._prepare_sa(states, actions_temp))
                    q2 = q_net_2(self._prepare_sa(states, actions_temp))
                
                min_q = torch.min(q1, q2)
                q_values_for_actions.append(min_q)
            

            q_values_all = torch.cat(q_values_for_actions, dim=-1)
            

            probs = action_probs[param_idx]
            expected_q = (probs * q_values_all).sum(dim=-1, keepdim=True)
            expected_q_list.append(expected_q)
        

        final_expected_q = torch.stack(expected_q_list).mean(dim=0)
        return final_expected_q
    
    def _prepare_sa(self, state, actions):

        action_one_hot = []
        for i, action in enumerate(actions):
            if action.dim() == 0:
                action = action.unsqueeze(0)
            one_hot = F.one_hot(action.long(), num_classes=self.action_dims[i]).float()
            action_one_hot.append(one_hot)
        
        if action_one_hot[0].dim() == 1:
            action_concat = torch.cat(action_one_hot, dim=-1).unsqueeze(0)
        else:
            action_concat = torch.cat(action_one_hot, dim=-1)
        
        sa = torch.cat([state, action_concat], dim=-1)
        return sa
    
    def compute_expected_q_for_actor(self, states, action_probs):

        return self.compute_expected_q_for_critic(states, action_probs, use_target=False)
    

    def compute_expected_q_vectorized(self, states, action_probs, use_target=False):

        return self.compute_expected_q_for_critic(states, action_probs, use_target)
    

    
    def sample_action(self, state, deterministic=False):
        action_probs, action_log_probs = self.forward_actor(state)
        
        actions = []
        log_probs = []
        
        for i, probs in enumerate(action_probs):
            if deterministic:
                action = torch.argmax(probs, dim=-1)
            else:
                try:
                    dist = torch.distributions.Categorical(probs)
                    action = dist.sample()
                except ValueError as e:
                    action = torch.argmax(probs, dim=-1)
            
            if action.dim() == 0:
                log_prob = action_log_probs[i][action]
            else:
                log_prob = action_log_probs[i].gather(-1, action.unsqueeze(-1)).squeeze(-1)
            
            actions.append(action)
            log_probs.append(log_prob)
        
        return actions, log_probs
    
    def compute_entropy(self, action_probs):
        total_entropy = 0
        
        for probs in action_probs:
            safe_probs = torch.clamp(probs, min=1e-8)
            dist_entropy = -(safe_probs * torch.log(safe_probs)).sum(dim=-1)
            total_entropy += dist_entropy.mean()
        
        avg_entropy = total_entropy / len(action_probs)
        
        if avg_entropy.dim() > 0:
            avg_entropy = avg_entropy.squeeze()
        
        return avg_entropy
    
    def update_target_networks(self, tau=0.005):
        for param, target_param in zip(self.q1.parameters(), self.q1_target.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
        
        for param, target_param in zip(self.q2.parameters(), self.q2_target.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
    
    @property
    def alpha(self):
        return self.log_alpha.exp()