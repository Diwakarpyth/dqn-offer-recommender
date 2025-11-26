import hydra
from omegaconf import DictConfig
import torch
import numpy as np
import pandas as pd
import logging
from datetime import datetime
from src.models.networks import DuelingDQN
from src.data.teradata_loader import TeradataLoader
import os

logger = logging.getLogger(__name__)

@hydra.main(version_base=None, config_path="config", config_name="config")
def batch_predict(cfg: DictConfig):
    logger.info(f"Starting Batch Prediction for project: {cfg.project_name}")
    
    # 1. Determine Current Week
    current_date = datetime.now()
    current_week = current_date.isocalendar()[1]
    logger.info(f"Current Date: {current_date.strftime('%Y-%m-%d')}, Week Number: {current_week}")
    
    # 2. Load and Preprocess Customer Data Only
    # We only need customer data for prediction; the model already knows about offers
    loader = TeradataLoader(cfg)
    loader.connect()
    customer_df = loader.fetch_customers_only()
    
    # Keep a copy of original customer IDs before preprocessing
    cust_id_col = [col for col in customer_df.columns if col.upper() == 'CUST_ID'][0]
    customer_ids = customer_df[cust_id_col].values
    
    # Preprocess customer data (Normalize, One-Hot, etc.)
    customer_df_processed = loader.preprocess_customers_only(customer_df)
    
    # 3. Prepare Model
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pth")
    
    # Calculate dimensions for model initialization
    cust_feat_cols = [c for c in customer_df_processed.columns if c != 'CUST_ID']
    n_cust_features = len(cust_feat_cols)
    n_context_features = 1  # Week number
    obs_dim = n_cust_features + n_context_features
    action_dim = cfg.recommender.n_offers
    
    # Initialize and load model
    model = DuelingDQN(obs_dim, action_dim).to(device)
    
    try:
        # Load the model file - it may be either a TorchScript model or a state dict
        loaded = torch.load(model_path, map_location=device, weights_only=False)
        
        # Check if it's a TorchScript model or a state dict
        if isinstance(loaded, dict):
            # It's a state dict
            model.load_state_dict(loaded)
            logger.info(f"Loaded model state dict from {model_path}")
        else:
            # It's a TorchScript model - we can't use it directly, need to extract state dict
            # or retrain the model. For now, raise an error with helpful message
            raise ValueError(
                f"Model file contains a TorchScript model with incompatible dimensions. "
                f"Please retrain the model or use a state_dict checkpoint."
            )
    except FileNotFoundError:
        logger.error(f"Model file {model_path} not found. Please train the model first.")
        return
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise

    model.eval()
    
    # 4. Batch Inference
    logger.info(f"Predicting top 10 offers for {len(customer_df_processed)} customers...")
    
    # Prepare Input Tensor
    # Customer Features
    cust_feats = customer_df_processed[cust_feat_cols].values.astype(np.float32)
    
    # Context Features (Broadcast current week to all customers)
    week_norm = current_week / 52.0
    context = np.full((len(customer_df_processed), 1), week_norm, dtype=np.float32)
    
    # Concatenate [Customer_Features, Context]
    # The model expects a single vector containing both customer attributes and the current context (week).
    state_batch = np.hstack([cust_feats, context])
    
    # Convert to Tensor
    # Move data to the appropriate device (GPU/CPU) for inference.
    state_tensor = torch.as_tensor(state_batch, device=device)
    
    # Run Inference in Batches
    batch_size = 1024
    top_k = 10
    
    results_list = []
    
    with torch.no_grad():
        for i in range(0, len(state_tensor), batch_size):
            batch_state = state_tensor[i : i + batch_size]
            q_values = model(batch_state)
            
            # Get top K actions (indices) and their values (optional, if needed for confidence)
            # We only need indices for Offer IDs
            _, top_k_indices = torch.topk(q_values, k=top_k, dim=1)
            top_k_indices = top_k_indices.cpu().numpy()
            
            # Process batch results
            current_batch_cust_ids = customer_ids[i : i + batch_size]
            
            for j, cust_id in enumerate(current_batch_cust_ids):
                ranks = top_k_indices[j] # Array of 10 action indices
                for rank, action_idx in enumerate(ranks):
                    # Map action_idx (0..N-1) to Offer_Pool_Id (1..N)
                    # Assuming action indices map sequentially to offer IDs
                    offer_pool_id = action_idx + 1
                    
                    results_list.append({
                        'Cust_Id': cust_id,
                        'Offer_Pool_Id': offer_pool_id,
                        'Offer_Rank': rank + 1
                    })
            
    # 5. Create Results DataFrame
    results_df = pd.DataFrame(results_list)
    
    # 6. Save Results
    output_file = "batch_predictions_top10.csv"
    results_df.to_csv(output_file, sep='|', index=False)
    logger.info(f"Predictions saved to {output_file}")
    
    # Display sample
    print("\nSample Predictions:")
    print(results_df.head(20))

if __name__ == "__main__":
    batch_predict()
