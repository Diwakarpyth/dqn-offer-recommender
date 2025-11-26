import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from src.models.networks import ActorSAC, SoftQNetwork

class SACAgent:
    """
    Soft Actor-Critic (SAC) Agent.
    
    Implements the SAC algorithm, an off-policy actor-critic method with maximum entropy reinforcement learning.
    Suitable for continuous action spaces.
    """
    def __init__(self, obs_dim, action_dim, cfg, device):
        """
        Initializes the SAC Agent.
        
        Args:
            obs_dim (int): Dimension of the observation space.
            action_dim (int): Dimension of the action space.
            cfg (DictConfig): Configuration object containing hyperparameters.
            device (torch.device): Device to run the agent on.
        """
        self.cfg = cfg
        self.device = device
        
        # Actor network (Policy)
        self.actor = ActorSAC(obs_dim, action_dim).to(device)
        
        # Critic networks (Double Q-learning)
        self.qf1 = SoftQNetwork(obs_dim, action_dim).to(device)
        self.qf2 = SoftQNetwork(obs_dim, action_dim).to(device)
        self.qf1_target = SoftQNetwork(obs_dim, action_dim).to(device)
        self.qf2_target = SoftQNetwork(obs_dim, action_dim).to(device)
        
        self.qf1_target.load_state_dict(self.qf1.state_dict())
        self.qf2_target.load_state_dict(self.qf2.state_dict())
        
        self.q_optimizer = optim.Adam(list(self.qf1.parameters()) + list(self.qf2.parameters()), lr=cfg.algo.sac.lr)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=cfg.algo.sac.lr)
        
        # Automatic entropy tuning
        if cfg.algo.sac.ent_coef == "auto":
            self.target_entropy = -torch.prod(torch.Tensor((action_dim,)).to(device)).item()
            self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
            self.alpha = self.log_alpha.exp().item()
            self.a_optimizer = optim.Adam([self.log_alpha], lr=cfg.algo.sac.lr)
        else:
            self.alpha = float(cfg.algo.sac.ent_coef)
            self.a_optimizer = None

    def select_action(self, obs, eval_mode=False):
        """
        Selects an action given the current observation.
        
        Args:
            obs: Current observation.
            eval_mode: If True, returns the mean action (deterministic).
            
        Returns:
            np.array: The selected action.
        """
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            action, _, _ = self.actor.get_action(obs_t)
            return action.cpu().numpy()[0]

    def update(self, replay_buffer, batch_size):
        """
        Updates the Actor and Critic networks.
        
        Args:
            replay_buffer: Experience replay buffer.
            batch_size: Number of samples for the update.
            
        Returns:
            float: The combined Q-function loss.
        """
        if replay_buffer.size < batch_size:
            return None
            
        batch = replay_buffer.sample(batch_size)
        obs, actions, rewards, next_obs, dones, weights, indices = batch
        
        # 1. Critic Update (Q-functions)
        with torch.no_grad():
            # Sample next action and log prob from policy
            next_state_actions, next_state_log_pi, _ = self.actor.get_action(next_obs)
            # Compute target Q-values
            qf1_next_target = self.qf1_target(next_obs, next_state_actions)
            qf2_next_target = self.qf2_target(next_obs, next_state_actions)
            # Soft Q-target: min(Q1, Q2) - alpha * log_pi
            min_qf_next_target = torch.min(qf1_next_target, qf2_next_target) - self.alpha * next_state_log_pi
            next_q_value = rewards.flatten() + (1 - dones.flatten()) * self.cfg.env.gamma * (min_qf_next_target.view(-1))

        qf1_a_values = self.qf1(obs, actions).view(-1)
        qf2_a_values = self.qf2(obs, actions).view(-1)
        
        qf1_loss = F.mse_loss(qf1_a_values, next_q_value)
        qf2_loss = F.mse_loss(qf2_a_values, next_q_value)
        qf_loss = qf1_loss + qf2_loss

        self.q_optimizer.zero_grad()
        qf_loss.backward()
        self.q_optimizer.step()

        # 2. Actor Update (Policy)
        pi, log_pi, _ = self.actor.get_action(obs)
        qf1_pi = self.qf1(obs, pi)
        qf2_pi = self.qf2(obs, pi)
        min_qf_pi = torch.min(qf1_pi, qf2_pi)
        # Maximize: E[Q(s,a) - alpha * log(pi(a|s))]
        actor_loss = ((self.alpha * log_pi) - min_qf_pi).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # 3. Alpha Update (Automatic Entropy Tuning)
        if self.a_optimizer is not None:
            with torch.no_grad():
                _, log_pi, _ = self.actor.get_action(obs)
            alpha_loss = (-self.log_alpha.exp() * (log_pi + self.target_entropy)).mean()

            self.a_optimizer.zero_grad()
            alpha_loss.backward()
            self.a_optimizer.step()
            self.alpha = self.log_alpha.exp().item()

        # 4. Soft Update Targets
        for param, target_param in zip(self.qf1.parameters(), self.qf1_target.parameters()):
            target_param.data.copy_(self.cfg.algo.sac.tau * param.data + (1 - self.cfg.algo.sac.tau) * target_param.data)
        for param, target_param in zip(self.qf2.parameters(), self.qf2_target.parameters()):
            target_param.data.copy_(self.cfg.algo.sac.tau * param.data + (1 - self.cfg.algo.sac.tau) * target_param.data)
            
        return qf_loss.item()
