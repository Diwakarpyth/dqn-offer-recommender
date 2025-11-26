import hydra
from omegaconf import DictConfig
import torch
import numpy as np
import pandas as pd
import logging
from src.models.networks import DuelingDQN
from src.data.teradata_loader import TeradataLoader

logger = logging.getLogger(__name__)

@hydra.main(version_base=None, config_path="config", config_name="config")
def predict(cfg: DictConfig):
    logger.info(f"Starting Inference for project: {cfg.project_name}")
    
    # 1. Load Data (Need Offer Pool and Customer Data to construct state)
    loader = TeradataLoader(cfg)
    loader.connect()
    # In a real app, you might just load the specific customer's data
    # Here we fetch the mock data to get the feature encoders/scalers
    customer_df, offer_df, issuance_df = loader.fetch_data()
    customer_df, offer_df, issuance_df = loader.preprocess(customer_df, offer_df, issuance_df)
    
    # 2. Load Model
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    
    # Calculate obs_dim based on the environment logic
    cust_feat_cols = [c for c in customer_df.columns if c != 'CUST_ID']
    n_cust_features = len(cust_feat_cols)
    n_context_features = 1 # Week number
    obs_dim = n_cust_features + n_context_features
    action_dim = cfg.recommender.n_offers
    
    model = DuelingDQN(obs_dim, action_dim).to(device)
    
    model_path = "model.pth"
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        logger.info(f"Loaded model from {model_path}")
    except FileNotFoundError:
        logger.error(f"Model file {model_path} not found. Please train the model first.")
        return

    model.eval()
    
    # 3. Predict for a specific customer
    # Let's pick a random customer from our dataframe
    sample_customer = customer_df.sample(1).iloc[0]
    cust_id = sample_customer['CUST_ID']
    
    logger.info(f"Predicting for Customer ID: {cust_id}")
    
    # Construct State
    # Customer Features
    cust_feats = sample_customer[cust_feat_cols].values.astype(np.float32)
    # Context (e.g., Current Week = 25)
    current_week = 25
    week_norm = current_week / 52.0
    
    state = np.concatenate([cust_feats, [week_norm]])
    
    # Inference
    with torch.no_grad():
        state_t = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        q_values = model(state_t)
        best_action = q_values.argmax(dim=1).item()
        
    # 4. Map Action to Offer
    # In our loader, offer_df index corresponds to action ID
    # (Note: In production, ensure this mapping is robust/saved)
    recommended_offer = offer_df.iloc[best_action]
    
    print("\n" + "="*30)
    print(f"RECOMMENDATION REPORT")
    print("="*30)
    print(f"Customer ID: {cust_id}")
    print(f"Context: Week {current_week}")
    print("-" * 20)
    print(f"Recommended Offer ID: {recommended_offer['Offer_Pool_id']}")
    # Show offer details (handling the one-hot encoding if present, or raw columns)
    # Since we preprocessed offer_df, it has one-hot columns. 
    # Let's try to reconstruct or just show the ID for now.
    print(f"Offer Details (Processed):")
    print(recommended_offer)
    print("="*30 + "\n")

if __name__ == "__main__":
    predict()
