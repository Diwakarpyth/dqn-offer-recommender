import argparse
import sys
import os
import logging
import torch
import numpy as np
import pandas as pd
from datetime import datetime
from hydra import compose, initialize
from omegaconf import DictConfig

# Add the current directory to sys.path to ensure imports work correctly
sys.path.append(os.getcwd())

from src.models.networks import DuelingDQN
from src.data.teradata_loader import TeradataLoader

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def predict(cfg: DictConfig, cust_id: str = None, week_nbr: int = None):
    """
    Predicts the next best offer for a given customer and week.
    
    Args:
        cfg: Hydra configuration object.
        cust_id: Customer ID (optional).
        week_nbr: Week number (optional).
    """
    logger.info(f"Starting Prediction for project: {cfg.project_name}")
    
    # 1. Determine Week Number
    if week_nbr is None:
        current_date = datetime.now()
        week_nbr = current_date.isocalendar()[1]
        logger.info(f"Week number not provided. Using current week: {week_nbr}")
    else:
        logger.info(f"Using provided week number: {week_nbr}")
        
    # 2. Load Customer Data
    # We need to fetch customers to either find the specific one or pick a random one
    loader = TeradataLoader(cfg)
    try:
        loader.connect()
        customer_df = loader.fetch_customers_only()
    except Exception as e:
        logger.error(f"Failed to load customer data: {e}")
        return

    # 3. Preprocess All Customers
    # We must preprocess the entire dataset (or at least the categorical columns) 
    # to ensure one-hot encoding produces the same columns as training.
    try:
        processed_customer_df = loader.preprocess_customers_only(customer_df)
    except Exception as e:
        logger.error(f"Error preprocessing customer data: {e}")
        return

    # Identify Customer ID column in processed data
    # The loader preserves ID columns
    cust_id_col = [col for col in processed_customer_df.columns if col.upper() == 'CUST_ID'][0]

    # 4. Select Customer
    target_customer = None
    
    if cust_id:
        # Check if cust_id exists (convert to string for comparison)
        processed_customer_df[cust_id_col] = processed_customer_df[cust_id_col].astype(str)
        target_customer = processed_customer_df[processed_customer_df[cust_id_col] == str(cust_id)]
        
        if target_customer.empty:
            logger.error(f"Customer ID {cust_id} not found in the database.")
            return
        logger.info(f"Found Customer ID: {cust_id}")
    else:
        # Pick a random customer
        # Filter for IDs between 1 and 100000 per requirements
        try:
            # We need to check the original ID column for numeric range if possible, 
            # but processed DF might have it as string now.
            # Let's try to convert to numeric for filtering
            numeric_ids = pd.to_numeric(processed_customer_df[cust_id_col], errors='coerce')
            valid_range_mask = (numeric_ids >= 1) & (numeric_ids <= 100000)
            candidates = processed_customer_df[valid_range_mask]
            
            if candidates.empty:
                logger.warning("No customers found with ID between 1 and 100000. Sampling from all customers.")
                candidates = processed_customer_df
        except:
            candidates = processed_customer_df
            
        if candidates.empty:
             logger.error("No customers available to sample from.")
             return

        target_customer = candidates.sample(n=1)
        cust_id = target_customer[cust_id_col].values[0]
        logger.info(f"Customer ID not provided. Selected random Customer ID: {cust_id}")

    # 5. Prepare Model Input
    processed_customer = target_customer # It's already processed

    # 5. Prepare Model Input
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pth")
    
    # Calculate dimensions
    cust_feat_cols = [c for c in processed_customer.columns if c != 'CUST_ID']
    n_cust_features = len(cust_feat_cols)
    n_context_features = 1  # Week number
    obs_dim = n_cust_features + n_context_features
    action_dim = cfg.recommender.n_offers
    
    # Initialize and load model
    model = DuelingDQN(obs_dim, action_dim).to(device)
    
    try:
        loaded = torch.load(model_path, map_location=device, weights_only=False)
        if isinstance(loaded, dict):
            model.load_state_dict(loaded)
            logger.info(f"Loaded model from {model_path}")
        else:
            raise ValueError("Incompatible TorchScript model found. Please retrain.")
    except FileNotFoundError:
        logger.error(f"Model file {model_path} not found.")
        return
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return

    model.eval()
    
    # 6. Inference
    # Prepare features
    cust_feats = processed_customer[cust_feat_cols].values.astype(np.float32)
    
    # Context (Week)
    week_norm = week_nbr / 52.0
    context = np.array([[week_norm]], dtype=np.float32)
    
    # Concatenate
    state = np.hstack([cust_feats, context])
    state_tensor = torch.as_tensor(state, device=device)
    
    with torch.no_grad():
        q_values = model(state_tensor)
        best_action = q_values.argmax(dim=1).item()
        
    # Map action to Offer Pool ID (Action 0 -> Offer 1)
    recommended_offer_id = best_action + 1
    
    print("\n" + "="*30)
    print(f"RECOMMENDATION RESULT")
    print("="*30)
    print(f"Customer ID : {cust_id}")
    print(f"Week Number : {week_nbr}")
    print(f"Recommended Offer Pool ID: {recommended_offer_id}")
    print("="*30 + "\n")

def main():
    parser = argparse.ArgumentParser(description="Predict next offer for a customer.")
    parser.add_argument("--cust_id", type=str, help="Customer ID (optional)")
    parser.add_argument("--week_nbr", type=int, help="Week Number (optional)")
    
    args = parser.parse_args()
    
    # Initialize Hydra and load config
    # We assume the script is run from the project root where 'config' dir exists
    try:
        with initialize(version_base=None, config_path="config"):
            cfg = compose(config_name="config")
            predict(cfg, args.cust_id, args.week_nbr)
    except Exception as e:
        logger.error(f"Failed to initialize configuration: {e}")

if __name__ == "__main__":
    main()
