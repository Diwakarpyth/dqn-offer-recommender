import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from src.models.networks import DuelingDQN

class DQNAgent:
    """
    DQN Agent implementing Double DQN and Dueling DQN architectures.
    
    Attributes:
        q_network (nn.Module): The online Q-network used for action selection.
        target_network (nn.Module): The target Q-network used for stable Q-value targets.
        optimizer (torch.optim): Optimizer for training the Q-network.
    """
    def __init__(self, obs_dim, action_dim, cfg, device):
        """
        Initializes the DQN Agent.
        
        Args:
            obs_dim (int): Dimension of the observation space.
            action_dim (int): Dimension of the action space.
            cfg (DictConfig): Configuration object containing hyperparameters.
            device (torch.device): Device to run the agent on (CPU/GPU).
        """
        self.cfg = cfg
        self.device = device
        self.action_dim = action_dim
        
        # Initialize Online and Target Networks
        # Dueling DQN architecture is used for better value estimation
        self.q_network = DuelingDQN(obs_dim, action_dim).to(device)
        self.target_network = DuelingDQN(obs_dim, action_dim).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        self.optimizer = optim.AdamW(self.q_network.parameters(), lr=cfg.algo.dqn.lr)
        
        # Epsilon-Greedy Exploration Parameters
        self.steps_done = 0
        self.eps_start = cfg.algo.dqn.exploration_fraction
        self.eps_end = cfg.algo.dqn.exploration_final_eps
        self.eps_decay = 10000 # Decay over N steps

    def select_action(self, obs, eval_mode=False):
        """
        Selects an action using an Epsilon-Greedy strategy.
        
        Args:
            obs: The current observation (state).
            eval_mode: If True, disables exploration (epsilon=0).
            
        Returns:
            int: The selected action index.
        """
        sample = np.random.random()
        
        # Calculate current epsilon threshold with exponential decay
        eps_threshold = self.eps_end + (self.eps_start - self.eps_end) * \
            np.exp(-1. * self.steps_done / self.eps_decay)
        
        if eval_mode:
            eps_threshold = 0.0
            
        self.steps_done += 1
        
        # Epsilon-Greedy Logic:
        # If random sample > epsilon, exploit (choose best action).
        # Otherwise, explore (choose random action).
        if sample > eps_threshold:
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                q_values = self.q_network(obs_t)
                return q_values.argmax(dim=1).item()
        else:
            return np.random.randint(self.action_dim)

    def update(self, replay_buffer, batch_size):
        """
        Updates the Q-Network using a batch of transitions from the replay buffer.
        Implements Double DQN and Prioritized Experience Replay (PER) updates.
        
        Args:
            replay_buffer: The experience replay buffer.
            batch_size: Number of samples to use for the update.
            
        Returns:
            float: The loss value (or None if buffer is not ready).
        """
        if replay_buffer.size < batch_size:
            return None
            
        # 1. Sample a batch of transitions
        batch = replay_buffer.sample(batch_size)
        obs, actions, rewards, next_obs, dones, weights, indices = batch
        
        # Check for NaNs in batch
        if torch.isnan(obs).any() or torch.isnan(next_obs).any() or torch.isnan(rewards).any():
             import logging
             logger = logging.getLogger(__name__)
             logger.warning("NaN detected in sampled batch. Skipping update.")
             return None

        # 2. Compute Target Q-Values (Double DQN)
        # Target = Reward + Gamma * Q_target(next_state, argmax Q_online(next_state))
        with torch.no_grad():
            # Select best action for next state using Online Network (decouples selection from evaluation)
            next_actions = self.q_network(next_obs).argmax(dim=1, keepdim=True)
            # Evaluate that action using Target Network
            next_q_values = self.target_network(next_obs).gather(1, next_actions).squeeze(1)
            # Compute final Target Q value
            target_q = rewards + (1 - dones) * self.cfg.env.gamma * next_q_values
            
        # 3. Compute Current Q-Values
        # Q_online(state, action)
        current_q = self.q_network(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # 4. Compute Loss
        # We use Huber Loss (Smooth L1) weighted by importance sampling weights from PER
        loss = (weights * F.smooth_l1_loss(current_q, target_q, reduction='none')).mean()
        
        if torch.isnan(loss):
            import logging
            logger = logging.getLogger(__name__)
            if torch.isnan(current_q).any():
                logger.warning("NaN detected in current_q values")
            if torch.isnan(target_q).any():
                logger.warning("NaN detected in target_q values")
            if torch.isnan(weights).any():
                logger.warning("NaN detected in importance sampling weights")
            
            # Log observation stats to debug input scaling
            logger.warning(f"Obs stats: Min={obs.min().item():.4f}, Max={obs.max().item():.4f}, Mean={obs.mean().item():.4f}, Std={obs.std().item():.4f}")
            logger.warning(f"Target Q stats: Min={target_q.min().item():.4f}, Max={target_q.max().item():.4f}, Mean={target_q.mean().item():.4f}")
            
            logger.warning(f"NaN loss detected at step {self.steps_done}. Skipping optimization.")
            return None
            
        if loss.item() == 0.0:
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"Zero loss detected at step {self.steps_done}. current_q_mean={current_q.mean().item():.6f}, target_q_mean={target_q.mean().item():.6f}")
        
        # 5. Optimize
        self.optimizer.zero_grad()
        loss.backward()
        
        # Efficient NaN/Inf check using clip_grad_norm_
        # This computes the norm over all gradients. If any is NaN/Inf, the total norm will be NaN/Inf.
        total_norm = torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 0.5)
        
        if torch.isnan(total_norm) or torch.isinf(total_norm):
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"NaN/Inf gradients detected (norm={total_norm.item()}) at step {self.steps_done}. Skipping optimization step.")
            self.optimizer.zero_grad() # Clear gradients
            return None

        self.optimizer.step()
        
        # 6. Update Priorities in Buffer
        # New priority is proportional to the TD-error
        td_errors = (target_q - current_q).abs().detach().cpu().numpy()
        # Sanitize TD errors
        if np.isnan(td_errors).any() or np.isinf(td_errors).any():
             td_errors = np.nan_to_num(td_errors, nan=0.0, posinf=1.0, neginf=0.0)
             
        replay_buffer.update_priorities(indices, td_errors + 1e-6)
        
        return loss.item()

    def update_target_network(self):
        """
        Hard update: Copies weights from Online Network to Target Network.
        Should be called periodically (e.g., every N steps).
        """
        self.target_network.load_state_dict(self.q_network.state_dict())

    def save(self, path):
        """Saves the model state dictionary only (for final model)."""
        torch.save(self.q_network.state_dict(), path)
    
    def save_checkpoint(self, path, total_steps=0, episode_num=0):
        """Saves complete training state for incremental training.
        
        Args:
            path: Path to save checkpoint
            total_steps: Total training steps so far
            episode_num: Total episodes completed
        """
        # Calculate current epsilon value using the same formula as select_action
        epsilon = self.eps_end + (self.eps_start - self.eps_end) * \
            np.exp(-1. * self.steps_done / self.eps_decay)
        
        # Check for NaNs in weights before saving
        for name, param in self.q_network.named_parameters():
            if torch.isnan(param).any() or torch.isinf(param).any():
                import logging
                logger = logging.getLogger(__name__)
                logger.error(f"NaN/Inf detected in model weights ({name}) during save. Aborting checkpoint save to prevent corruption.")
                return

        checkpoint = {
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': epsilon,  # Computed epsilon value
            'steps_done': self.steps_done,  # Save the actual attribute
            'total_steps': total_steps,
            'episode_num': episode_num
        }
        torch.save(checkpoint, path)

    def load(self, path):
        """Loads the model state dictionary only."""
        loaded = torch.load(path, map_location=self.device, weights_only=False)
        
        # Check if it's a TorchScript model (incompatible) or state dict
        if isinstance(loaded, dict):
            self.q_network.load_state_dict(loaded)
            self.target_network.load_state_dict(self.q_network.state_dict())
        else:
            # It's a TorchScript model - skip loading and warn
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"Skipping incompatible TorchScript model at {path}. Starting fresh.")
    
    def load_checkpoint(self, path):
        """Loads complete training state for incremental training.
        
        Returns:
            dict: Training state containing total_steps and episode_num
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        # Handle both old format (just state_dict) and new format (checkpoint dict)
        if isinstance(checkpoint, dict) and 'q_network_state_dict' in checkpoint:
            # New checkpoint format
            self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
            self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.steps_done = checkpoint.get('steps_done', 0)  # Restore steps_done
            return {
                'total_steps': checkpoint.get('total_steps', 0),
                'episode_num': checkpoint.get('episode_num', 0)
            }
        else:
            # Old format (just state_dict) - load model only
            self.q_network.load_state_dict(checkpoint)
            self.target_network.load_state_dict(self.q_network.state_dict())
            return {'total_steps': 0, 'episode_num': 0}
