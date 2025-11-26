import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    """
    Initializes a layer with orthogonal initialization for weights and constant initialization for bias.
    
    Args:
        layer (nn.Module): The layer to initialize.
        std (float): Standard deviation for orthogonal initialization.
        bias_const (float): Constant value for bias initialization.
        
    Returns:
        nn.Module: The initialized layer.
    """
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

class DuelingDQN(nn.Module):
    """
    Dueling DQN architecture.
    Separates the estimation of state value V(s) and advantage A(s, a).
    Q(s, a) = V(s) + (A(s, a) - mean(A(s, a)))
    """
    def __init__(self, obs_dim, action_dim, hidden_dim=256):
        super(DuelingDQN, self).__init__()
        
        # Shared feature extractor
        self.feature_layer = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU()
        )
        
        # Value stream: Estimates V(s)
        self.value_stream = nn.Sequential(
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, 1))
        )
        
        # Advantage stream: Estimates A(s, a)
        self.advantage_stream = nn.Sequential(
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, action_dim))
        )

    def forward(self, x):
        features = self.feature_layer(x)
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        
        # Combine Value and Advantage to get Q-values
        # Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        # Subtracting mean advantage for stability (identifiability)
        q_vals = values + (advantages - advantages.mean(dim=1, keepdim=True))
        return q_vals

class ActorCritic(nn.Module):
    """
    Actor-Critic architecture for PPO/A2C.
    Contains both a policy network (Actor) and a value network (Critic).
    """
    def __init__(self, obs_dim, action_dim, hidden_dim=256, continuous=False):
        super(ActorCritic, self).__init__()
        self.continuous = continuous
        
        # Critic: Estimates V(s)
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )
        
        # Actor: Estimates policy pi(a|s)
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, action_dim), std=0.01),
        )
        
        # Learnable log standard deviation for continuous action spaces
        if self.continuous:
            self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim))

    def get_value(self, x):
        """Returns the value estimation for the given state."""
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        """
        Returns action, log probability, entropy, and value for the given state.
        If action is provided, calculates log prob and entropy for that action.
        """
        logits = self.actor_mean(x)
        if self.continuous:
            action_logstd = self.actor_logstd.expand_as(logits)
            action_std = torch.exp(action_logstd)
            probs = torch.distributions.Normal(logits, action_std)
            if action is None:
                action = probs.sample()
            return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(x)
        else:
            probs = torch.distributions.Categorical(logits=logits)
            if action is None:
                action = probs.sample()
            return action, probs.log_prob(action), probs.entropy(), self.critic(x)

class SoftQNetwork(nn.Module):
    """
    Soft Q-Network for SAC (Soft Actor-Critic).
    Estimates Q(s, a) for continuous action spaces.
    """
    def __init__(self, obs_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim + action_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, 1)),
        )

    def forward(self, x, a):
        """
        Forward pass taking both state and action as input.
        Concatenates state and action before passing to the network.
        """
        x = torch.cat([x, a], 1)
        return self.net(x)

class ActorSAC(nn.Module):
    """
    Actor network for SAC.
    Outputs mean and log standard deviation for a Gaussian policy.
    Uses reparameterization trick for sampling.
    """
    def __init__(self, obs_dim, action_dim, hidden_dim=256, action_scale=1.0, action_bias=0.0):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
        )
        self.fc_mean = layer_init(nn.Linear(hidden_dim, action_dim))
        self.fc_logstd = layer_init(nn.Linear(hidden_dim, action_dim))
        
        self.action_scale = action_scale
        self.action_bias = action_bias

    def forward(self, x):
        """Returns mean and log_std for the policy distribution."""
        x = self.net(x)
        mean = self.fc_mean(x)
        log_std = self.fc_logstd(x)
        log_std = torch.tanh(log_std)
        # Constrain log_std to a reasonable range
        LOG_STD_MAX = 2
        LOG_STD_MIN = -5
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1)
        return mean, log_std

    def get_action(self, x):
        """
        Samples an action using the reparameterization trick.
        Returns the action (squashed by tanh), log probability, and the mean.
        """
        mean, log_std = self(x)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()  # for reparameterization trick (mean + std * N(0,1))
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t)
        # Enforcing Action Bound correction for tanh squashing
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        mean = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean
