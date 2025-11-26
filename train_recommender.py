import hydra
from omegaconf import DictConfig
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.tensorboard import SummaryWriter
import logging
from tqdm import tqdm
from datetime import datetime, timedelta
from src.data.teradata_loader import TeradataLoader
from src.envs.recommender_env import OfferRecommendationEnv
from src.algos.dqn import DQNAgent
from src.buffers.replay_buffer import ReplayBuffer
import os

logger = logging.getLogger(__name__)

@hydra.main(version_base=None, config_path="config", config_name="config")
def train(cfg: DictConfig):
    logger.info(f"Starting training for project: {cfg.project_name}")
    
    # 1. Load Data
    loader = TeradataLoader(cfg)
    loader.connect()
    customer_df, offer_df, issuance_iter = loader.fetch_data()
    
    # Preprocess data
    customer_df, offer_df = loader.preprocess(customer_df, offer_df)
    
    # 2. Setup Environment
    env = OfferRecommendationEnv(customer_df, offer_df, None, cfg)
    
    # 3. Setup Agent
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    agent = DQNAgent(obs_dim, action_dim, cfg, device)
    
    # Check for existing checkpoint
    # Check for existing checkpoint to resume training
    # Use project root for persistence across runs
    # Use script directory for persistence across runs
    script_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoint_path = os.path.join(script_dir, "checkpoint_v2.pth")
    model_path = os.path.join(script_dir, "model.pth")
    
    total_steps = 0
    episode_num = 0

    if os.path.exists(checkpoint_path):
        logger.info(f"Loading checkpoint from {checkpoint_path}...")
        training_state = agent.load_checkpoint(checkpoint_path)
        total_steps = training_state['total_steps']
        episode_num = training_state['episode_num']
        logger.info(f"Resuming training from step {total_steps}, episode {episode_num}")
    elif os.path.exists(model_path):
        logger.info(f"Loading existing model from {model_path}...")
        agent.load(model_path)
        logger.info("Model loaded. Starting training from step 0...")
    else:
        logger.info("No existing checkpoint found. Starting training from scratch...")
    
    # 4. Setup Buffer
    buffer = ReplayBuffer(
        capacity=cfg.algo.dqn.buffer_size,
        obs_shape=env.observation_space.shape,
        action_dim=action_dim,
        device=device,
        n_step=cfg.algo.dqn.n_step,
        gamma=cfg.env.gamma
    )
    
    # 5. Training Loop
    writer = SummaryWriter(f"runs/{cfg.project_name}_{cfg.algo.name}")
    episode_reward = 0
    
    logger.info("Pre-filling replay buffer...")
    logger.info("Starting main training loop with streaming data...")
    chunk_idx = 0
    
    try:
        for issuance_chunk in issuance_iter:
            chunk_idx += 1
            chunk_start_time = datetime.now()
            logger.info(f"Processing Chunk {chunk_idx} with {len(issuance_chunk)} records... (Started at {chunk_start_time.strftime('%H:%M:%S')})")
            
            env.issuance_df = issuance_chunk
            obs, _ = env.reset()
            
            steps_per_chunk = len(issuance_chunk)
            chunk_rewards = []
            chunk_losses = []
            
            pbar = tqdm(total=steps_per_chunk, desc=f"Chunk {chunk_idx}", ncols=120, leave=True)
            
            for step_in_chunk in range(steps_per_chunk):
                # Select Action
                if buffer.size < cfg.algo.dqn.learning_starts:
                     action = env.action_space.sample()
                else:
                     action = agent.select_action(obs)
                
                # Step Env
                next_obs, reward, terminated, truncated, _ = env.step(action)
                
                if np.isnan(reward) or np.isnan(next_obs).any():
                     logger.warning(f"NaN detected from env.step: reward={reward}, next_obs_has_nan={np.isnan(next_obs).any()}. Skipping step.")
                     # Skip adding to buffer to prevent polluting it with NaNs
                     if done:
                        episode_reward = 0
                        episode_num += 1
                        obs, _ = env.reset()
                     continue
                
                done = terminated or truncated
                episode_reward += reward
                chunk_rewards.append(reward)
                total_steps += 1
                
                # Store
                buffer.add(obs, action, reward, next_obs, done)
                obs = next_obs
                
                # Train
                if buffer.size >= cfg.algo.dqn.learning_starts and total_steps % cfg.algo.dqn.train_freq == 0:
                    loss = agent.update(buffer, cfg.algo.dqn.batch_size)
                    if loss is not None:
                        writer.add_scalar("losses/q_loss", loss, total_steps)
                        chunk_losses.append(loss)
                        
                        # Optional debug logging
                        if getattr(cfg, 'debug', False):
                            logger.info(f"[DEBUG] loss: {loss:.6f}")
                
                # Update Target
                if total_steps % cfg.algo.dqn.target_update_interval == 0:
                    agent.update_target_network()
                    
                if done:
                    writer.add_scalar("charts/episode_reward", episode_reward, total_steps)
                    episode_reward = 0
                    episode_num += 1
                    obs, _ = env.reset()
                
                # Update progress bar
                if (step_in_chunk + 1) % 100 == 0:
                    avg_reward = np.mean(chunk_rewards[-1000:]) if chunk_rewards else 0
                    avg_loss = np.mean(chunk_losses[-100:]) if chunk_losses else 0
                    progress_pct = (step_in_chunk + 1) / steps_per_chunk * 100
                    pbar.set_postfix({
                        'progress': f'{progress_pct:.1f}%',
                        'reward': f'{avg_reward:.3f}',
                        'loss': f'{avg_loss:.6f}',
                        'eps': episode_num,
                        'buf': buffer.size
                    })
                pbar.update(1)
            
            pbar.close()
            
            chunk_end_time = datetime.now()
            chunk_duration = chunk_end_time - chunk_start_time
            
            chunk_avg_reward = np.mean(chunk_rewards) if chunk_rewards else 0
            chunk_avg_loss = np.mean(chunk_losses) if chunk_losses else 0
            logger.info(f"Chunk {chunk_idx} Done | Duration: {str(chunk_duration).split('.')[0]} | Steps: {total_steps} | "
                       f"Avg Reward: {chunk_avg_reward:.4f} | Avg Loss: {chunk_avg_loss:.4f} | "
                       f"Episodes: {episode_num} | Buffer: {buffer.size}")
            
            agent.save_checkpoint(checkpoint_path, total_steps=total_steps, episode_num=episode_num)
            logger.info(f"Checkpoint saved to {checkpoint_path}")
                
    except KeyboardInterrupt:
        logger.info("Training interrupted.")
    finally:
        writer.close()
        agent.save_checkpoint(checkpoint_path, total_steps=total_steps, episode_num=episode_num)
        logger.info(f"Final checkpoint saved to {checkpoint_path}")
        agent.save(model_path)
        logger.info(f"Final model saved to {model_path}")

if __name__ == "__main__":
    train()
