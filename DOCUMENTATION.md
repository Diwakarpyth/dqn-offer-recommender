# Deep RL Offer Recommender System - Detailed Documentation

## 1. Project Overview

This project implements a **Deep Reinforcement Learning (DRL)** system designed to optimize customer offer recommendations. Unlike traditional supervised learning approaches that predict the probability of a click or conversion, this system uses **Reinforcement Learning (RL)** to learn a long-term policy that maximizes customer lifetime value (CLV) and engagement over time.

The core of the system is a **Deep Q-Network (DQN)** agent that interacts with a simulated environment derived from historical customer data (Teradata).

## 2. System Architecture

The project follows a modular architecture with clear separation of concerns:

> [!NOTE]
> Legacy flat files (e.g., `dqn_agent.py`, `train.py`) have been moved to the `archive/` directory. The active source code is located in the `src/` directory.

### 2.1. Data Layer (`src/data/`)
*   **`TeradataLoader`**: Handles the connection to the Teradata database.
*   **Mock Data Generator**: A critical component that generates synthetic data mimicking the schema of `CUSTOMER_OFFER_ISSUANCE`, `OFFER_POOL`, and `CUSTOMER`. This allows the system to be developed and tested without a live database connection.
*   **Preprocessing**: Handles feature engineering, including:
    *   **Normalization**: Standardizing numerical features (Age, Income).
    *   **Encoding**: One-hot encoding categorical features (Segments, Offer Categories).
    *   **Seasonality**: Extracting and normalizing temporal features (Week Number).

### 2.2. Environment (`src/envs/`)
*   **`OfferRecommendationEnv`**: A custom Gymnasium environment that models the recommendation problem.
    *   **State ($S_t$)**: A vector combining Customer Profile (static) and Context (dynamic, e.g., time of year).
    *   **Action ($A_t$)**: Discrete choice of one offer from the `OFFER_POOL`.
    *   **Reward ($R_t$)**: A weighted sum of engagement events:
        *   View: +1
        *   Click: +2
        *   Redeem: +5
    *   **Dynamics**: The environment simulates user response based on historical probabilities (or a stochastic model in mock mode).

### 2.3. Agent & Algorithms (`src/algos/`)
*   **`DQNAgent`**: The primary solver for this discrete action space problem.
    *   **Dueling Architecture**: Separates Value $V(s)$ and Advantage $A(s, a)$ streams for better stability.
    *   **Double DQN**: Decouples action selection from target evaluation to reduce overestimation bias.
*   **`PPOAgent` & `SACAgent`**: Reference implementations for On-Policy and Continuous Control tasks, provided for framework completeness.

### 2.4. Memory (`src/buffers/`)
*   **`ReplayBuffer`**: Stores transitions $(s, a, r, s', d)$.
*   **Prioritized Experience Replay (PER)**: Samples important transitions (high TD error) more frequently to accelerate learning.
*   **N-step Returns**: Accumulates rewards over $N$ steps before bootstrapping, helping to propagate rewards faster.

## 3. Key Technical Features

### 3.1. Prioritized Experience Replay (PER)
Standard replay buffers sample uniformly. This project implements PER using a **SumTree** data structure for $O(\log N)$ sampling and updating.
*   **Priority**: $p_i = |\delta_i| + \epsilon$ (where $\delta$ is the TD error).
*   **Importance Sampling**: Weights $w_i = (N \cdot P(i))^{-\beta}$ correct the bias introduced by non-uniform sampling.

### 3.2. Dueling Network Architecture
The Q-network splits into two paths after the feature extractor:
1.  **Value Stream**: Estimates $V(s)$, the value of being in state $s$.
2.  **Advantage Stream**: Estimates $A(s, a)$, the advantage of taking action $a$ in state $s$.
$$Q(s, a) = V(s) + (A(s, a) - \text{mean}(A(s, a')))$$
This helps the agent learn which states are valuable even without learning the effect of every action.

## 4. Configuration Guide (`config/config.yaml`)

The project uses **Hydra** for configuration. Key parameters:

| Section | Parameter | Description | Default |
| :--- | :--- | :--- | :--- |
| **General** | `device` | Computation device (`cuda` or `cpu`) | `cuda` |
| **Teradata** | `mock_data` | Toggle mock vs. real DB | `true` |
| **Env** | `frame_stack` | Number of history frames to stack | `4` |
| **Recommender** | `n_offers` | Size of the action space | `50` |
| **Algo (DQN)** | `lr` | Learning Rate | `3e-4` |
| | `n_step` | N-step returns | `3` |
| | `buffer_size` | Replay buffer capacity | `100,000` |

## 5. Usage Guide

### 5.1. Setup
Ensure dependencies are installed:
```bash
pip install -r requirements.txt
```

### 5.2. Training
Run the main training script:
```bash
python train_recommender.py
```
To override parameters (e.g., use CPU):
```bash
python train_recommender.py device=cpu
```
> [!NOTE]
> The trained model (`model.pth`) and checkpoints are saved directly to the `dqn_offer_recommender` directory.

### 5.3. Monitoring
Launch TensorBoard to view training metrics (Loss, Reward, Epsilon):
```bash
tensorboard --logdir runs
```

### 5.4. Connecting to Real Data
1.  Install the Teradata SQL driver: `pip install teradatasql`
2.  Update `config/config.yaml`:
    *   Set `teradata.mock_data: false`
    *   Update `host`, `username`, `password`.
3.  Ensure the `TeradataLoader.fetch_data` method in `src/data/teradata_loader.py` has the correct SQL queries for your schema.

### 5.5. Single Prediction
To generate a recommendation for a specific customer:
```bash
python predict.py --cust_id 12345 --week_nbr 42
```
If arguments are omitted, it will pick a random customer and the current week.

### 5.6. Batch Prediction
To generate recommendations for all customers using the trained model:
```bash
python batch_predict.py
```
This will output a file `batch_predictions_top10.csv` containing the top 10 recommended offers for each customer.

## 6. Extending the Project

*   **New Algorithms**: Add a new agent class in `src/algos/` and update `train_recommender.py` to instantiate it.
*   **New Environment**: Create a new Gym environment in `src/envs/` if the problem formulation changes (e.g., continuous action space for pricing).
*   **Deployment**: Export the trained model using `torch.save` (already implemented) and wrap it in a Flask/FastAPI service for real-time inference.
