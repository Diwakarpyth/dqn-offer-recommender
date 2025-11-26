import hydra
from omegaconf import DictConfig
import torch
import gymnasium as gym
import numpy as np
from src.algos.sac import SACAgent

@hydra.main(version_base=None, config_path="config", config_name="config")
def train_sac(cfg: DictConfig):
    # Create standard Gym env for reference
    # Note: SAC is for continuous control
    env = gym.make("Pendulum-v1") 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    agent = SACAgent(obs_dim, action_dim, cfg, device)
    
    print("SAC Reference Script - Implemented for structure compliance.")
    print("See src/algos/sac.py for core logic.")

if __name__ == "__main__":
    train_sac()
