import torch
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def check_checkpoint():
    checkpoint_path = "checkpoint.pth"
    if not os.path.exists(checkpoint_path):
        logger.info(f"No checkpoint found at {checkpoint_path}")
        return

    try:
        logger.info(f"Loading checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        
        has_nan = False
        
        # Check model weights
        if 'q_network_state_dict' in checkpoint:
            logger.info("Checking Q-Network weights...")
            for name, param in checkpoint['q_network_state_dict'].items():
                if torch.isnan(param).any():
                    logger.error(f"NaN found in Q-Network parameter: {name}")
                    has_nan = True
                if torch.isinf(param).any():
                    logger.error(f"Inf found in Q-Network parameter: {name}")
                    has_nan = True
        
        # Check optimizer state
        if 'optimizer_state_dict' in checkpoint:
            logger.info("Checking Optimizer state...")
            for key, value in checkpoint['optimizer_state_dict']['state'].items():
                for k, v in value.items():
                    if torch.is_tensor(v):
                        if torch.isnan(v).any():
                            logger.error(f"NaN found in Optimizer state for param {key}, buffer {k}")
                            has_nan = True
                        if torch.isinf(v).any():
                            logger.error(f"Inf found in Optimizer state for param {key}, buffer {k}")
                            has_nan = True

        if has_nan:
            logger.error("Checkpoint is CORRUPTED with NaNs/Infs.")
            print("CORRUPTED")
        else:
            logger.info("Checkpoint appears clean (no NaNs/Infs found).")
            print("CLEAN")

    except Exception as e:
        logger.error(f"Error checking checkpoint: {e}")

if __name__ == "__main__":
    check_checkpoint()
