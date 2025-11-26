import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

class OfferRecommendationEnv(gym.Env):
    """
    Custom Gymnasium Environment for Offer Recommendation.
    
    This environment simulates the interaction between a recommender system (agent)
    and customers (environment). The agent selects an offer to present to a customer,
    and the environment returns a reward based on the simulated customer's engagement
    (View, Click, Redeem).
    """
    metadata = {'render_modes': ['human']}

    def __init__(self, customer_df, offer_df, issuance_df, cfg):
        """
        Initializes the environment with data and configuration.
        
        Args:
            customer_df (pd.DataFrame): DataFrame containing customer features.
            offer_df (pd.DataFrame): DataFrame containing offer details.
            issuance_df (pd.DataFrame): DataFrame containing historical issuance data (used for simulation).
            cfg (DictConfig): Configuration object containing environment parameters.
        """
        super(OfferRecommendationEnv, self).__init__()
        self.cfg = cfg
        self.customer_df = customer_df
        self.offer_df = offer_df
        self.issuance_df = issuance_df
        
        self.n_customers = len(customer_df)
        self.n_offers = len(offer_df)
        
        # Action space: Select one offer from the pool
        # Discrete action space where each action corresponds to an offer index
        self.action_space = spaces.Discrete(self.n_offers)
        
        # Observation space: Customer features + Context (e.g., week number)
        # Calculate observation dimension based on preprocessed data
        # Customer features (Age, Income, One-hot segments)
        self.cust_feat_cols = [c for c in customer_df.columns if c != 'CUST_ID']
        self.n_cust_features = len(self.cust_feat_cols)
        
        # Context features (e.g., Week Number normalized)
        self.n_context_features = 1 
        
        # Continuous observation space for neural network input
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(self.n_cust_features + self.n_context_features,), 
            dtype=np.float32
        )
        
        self.current_step = 0
        self.max_steps = cfg.recommender.max_steps
        self.current_customer_idx = 0
        
    def reset(self, seed=None, options=None):
        """
        Resets the environment to an initial state.
        
        Selects a random customer to start the episode.
        
        Args:
            seed (int): Random seed for reproducibility.
            options (dict): Additional options.
            
        Returns:
            obs (np.array): Initial observation (customer features + context).
            info (dict): Additional information (empty).
        """
        super().reset(seed=seed)
        
        # Pick a random customer for this episode
        self.current_customer_idx = np.random.randint(0, self.n_customers)
        self.current_step = 0
        
        return self._get_obs(), {}

    def step(self, action):
        """
        Executes one step in the environment.
        
        1. Identifies the customer and the selected offer.
        2. Simulates the customer's response (View, Click, Redeem) to calculate reward.
        3. Updates the step counter.
        
        Args:
            action (int): Index of the selected offer.
            
        Returns:
            obs (np.array): Next observation.
            reward (float): Reward received for the action.
            terminated (bool): Whether the episode has ended (max steps reached).
            truncated (bool): Whether the episode was truncated (not used here).
            info (dict): Additional information.
        """
        # Simulate environment response
        # In a real scenario, this would come from the live system or a complex simulator
        # Here we use the historical data to estimate the probability of engagement
        
        # 1. Get current state context
        customer_id = self.customer_df.iloc[self.current_customer_idx]['CUST_ID']
        offer_id = self.offer_df.iloc[action]['OFFER_POOL_ID']
        
        # 2. Calculate Reward
        # We look for similar historical transactions or use a simplified probability model
        # For this mock env, we'll use a stochastic reward based on "affinity"
        # (Simplified: Random chance boosted if segments match offer category preference)
        
        reward = 0
        # Simulate user response
        # Base probability
        prob_view = 0.3
        prob_click = 0.1
        prob_send2card = 0.1 # New step
        prob_redeem = 0.05
        
        # Boost based on mock logic (e.g., HighValue customers like Electronics)
        # This is just for the simulation to have some signal to learn
        cust_segment = self.customer_df.iloc[self.current_customer_idx].get('CUSTOMER_SEGMENT_HighValue', 0)
        offer_cat = self.offer_df.iloc[action].get('CATEGORY_Electronics', 0)
        
        if cust_segment and offer_cat:
            prob_view += 0.2
            prob_click += 0.15
            prob_send2card += 0.15
            prob_redeem += 0.1
            
        # Sample outcome
        if np.random.random() < prob_view:
            reward += 1 # View
            if np.random.random() < prob_click:
                reward += 2 # Click
                if np.random.random() < prob_send2card:
                    reward += 3 # Send2Card
                    if np.random.random() < prob_redeem:
                        reward += 5 # Redeem
        else:
            reward = -1 # No action (No View)
        
        # Normalize reward to [0, 1] range (Max possible reward is 11)
        reward = reward / 11.0
        
        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        truncated = False
        
        return self._get_obs(), reward, terminated, truncated, {}

    def _get_obs(self):
        """
        Constructs the observation vector.
        
        Combines customer features (from DataFrame) and context features (normalized week number).
        
        Returns:
            np.array: The observation vector.
        """
        # Get customer features
        cust_feats = self.customer_df.iloc[self.current_customer_idx][self.cust_feat_cols].values.astype(np.float32)
        
        # Context (Week number normalized)
        week_norm = self.current_step / 52.0
        
        obs = np.concatenate([cust_feats, [week_norm]])
        return obs
