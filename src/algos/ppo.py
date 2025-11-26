import torch
import torch.nn as nn
import torch.optim as optim
from src.models.networks import ActorCritic

class PPOAgent:
    """
    Proximal Policy Optimization (PPO) Agent.
    
    Implements the PPO-Clip algorithm for stable policy optimization.
    Uses an Actor-Critic network to estimate both the policy and value function.
    """
    def __init__(self, obs_dim, action_dim, cfg, device):
        """
        Initializes the PPO Agent.
        
        Args:
            obs_dim (int): Dimension of the observation space.
            action_dim (int): Dimension of the action space.
            cfg (DictConfig): Configuration object containing hyperparameters.
            device (torch.device): Device to run the agent on.
        """
        self.cfg = cfg
        self.device = device
        self.agent = ActorCritic(obs_dim, action_dim).to(device)
        self.optimizer = optim.AdamW(self.agent.parameters(), lr=cfg.algo.ppo.lr, eps=1e-5)

    def get_action_and_value(self, obs, action=None):
        """
        Selects an action and estimates its value.
        
        Args:
            obs: Current observation.
            action: Optional action to evaluate (used during training).
            
        Returns:
            tuple: (action, log_prob, entropy, value)
        """
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if len(obs_t.shape) == 1:
            obs_t = obs_t.unsqueeze(0)
        return self.agent.get_action_and_value(obs_t, action)

    def update(self, batch):
        """
        Updates the Actor-Critic network using a batch of collected experience.
        
        Performs multiple epochs of optimization on the batch using PPO's clipped objective.
        
        Args:
            batch (tuple): A batch of (obs, actions, logprobs, advantages, returns, values).
            
        Returns:
            float: The final loss value.
        """
        # Unpack batch (assumes flattened batch from storage)
        obs, actions, logprobs, advantages, returns, values = batch
        
        # Optimization epochs
        clip_fracs = []
        for epoch in range(self.cfg.algo.ppo.n_epochs):
            # Get new probabilities and values for the sampled batch
            _, newlogprob, entropy, newvalue = self.agent.get_action_and_value(obs, actions)
            
            # Calculate probability ratio (pi_new / pi_old)
            logratio = newlogprob - logprobs
            ratio = logratio.exp()

            with torch.no_grad():
                # calculate approx_kl http://joschu.net/blog/kl-approx.html
                # Useful for tracking policy divergence
                old_approx_kl = (-logratio).mean()
                approx_kl = ((ratio - 1) - logratio).mean()
                clip_fracs += [((ratio - 1.0).abs() > self.cfg.algo.ppo.clip_range).float().mean().item()]

            # Normalize advantages for training stability
            mb_advantages = advantages
            if True: # Normalize advantages
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

            # Policy loss (Clipped Surrogate Objective)
            pg_loss1 = -mb_advantages * ratio
            pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - self.cfg.algo.ppo.clip_range, 1 + self.cfg.algo.ppo.clip_range)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()

            # Value loss (Clipped to prevent large updates)
            newvalue = newvalue.view(-1)
            v_loss_unclipped = (newvalue - returns) ** 2
            v_clipped = values + torch.clamp(
                newvalue - values,
                -self.cfg.algo.ppo.clip_range,
                self.cfg.algo.ppo.clip_range,
            )
            v_loss_clipped = (v_clipped - returns) ** 2
            v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
            v_loss = 0.5 * v_loss_max.mean()

            # Entropy loss (Bonus for exploration)
            entropy_loss = entropy.mean()
            
            # Total loss
            loss = pg_loss - self.cfg.algo.ppo.ent_coef * entropy_loss + v_loss * self.cfg.algo.ppo.vf_coef

            # Optimize
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.agent.parameters(), self.cfg.algo.ppo.max_grad_norm)
            self.optimizer.step()
            
        return loss.item()
