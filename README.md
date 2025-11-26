# DQN Offer Recommender Microservice

This microservice wraps the existing `predict.py` to provide an HTTP endpoint.

Endpoint
- `POST /recommend` - body: `{ "cust_id": "12345", "week_nbr": 47 }`
- Response: `{ "cust_id": "12345", "offer_pool_id": 3 }`

Run locally

1. Install dependencies (preferably inside your project's Python environment):

```powershell
python -m pip install -r requirements.txt
```

2. Start the service:

```powershell
python app.py
# or with uvicorn
uvicorn app:app --host 0.0.0.0 --port 8000
```

3. Example requests (PowerShell — copy/paste friendly):

- Recommended (PowerShell-native `Invoke-RestMethod`):

```powershell
$payload = @{ cust_id = '123'; week_nbr = 45 } | ConvertTo-Json
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/recommend' -Method POST -ContentType 'application/json' -Body $payload
```

Note: if you started the service on a different port (for example `8001`), change the URL accordingly.

- If you prefer `curl.exe` from PowerShell (avoid PowerShell's `curl` alias issues):

```powershell
Set-Content -Path payload.json -Value '{"cust_id":"123","week_nbr":45}' -Encoding utf8
curl.exe -v -X POST "http://127.0.0.1:8000/recommend" -H "Content-Type: application/json" --data-binary @payload.json
```

The `--data-binary @payload.json` form avoids complex quoting and ensures valid JSON is sent.

Container (Docker)
------------------

Build and run the microservice in a container:

```powershell
# Build the image (run from project folder)
docker build -t dqn-offer-recommender .

# Run the container (map port 8000)
docker run --rm -p 8000:8000 dqn-offer-recommender
```

Notes:
- The container expects `model.pth` and the `config/` directory to be present in the image. For development, mount them at runtime:

```powershell
docker run --rm -p 8000:8000 -v "${PWD}\model.pth:/app/model.pth" -v "${PWD}\config:/app/config" dqn-offer-recommender
```

Quick GET test (browser/curl)
----------------------------

You can also hit the GET endpoint from a browser or curl for quick testing:

```powershell
# Example using curl.exe
curl.exe "http://127.0.0.1:8000/recommend?cust_id=123&week_nbr=45"

# Or in a browser: visit
# http://127.0.0.1:8000/recommend?cust_id=123&week_nbr=45
```

Notes
- The service runs `predict.py` as a subprocess and expects `model.pth` and the project's `config` directory to be available in the same directory as `predict.py`.
- If `predict.py` prints the recommendation, the microservice parses the output to return the `offer_pool_id`.
# Deep RL Offer Recommender System

A production-ready Deep Reinforcement Learning framework for optimizing customer offer recommendations. This system uses a DQN agent with Prioritized Experience Replay (PER) and N-step returns to learn optimal offer strategies from customer interaction data.

## Features

*   **Teradata Integration**: Connects to Teradata for fetching Customer, Offer, and Interaction datasets.
*   **Mock Data Generator**: Includes a built-in mock data generator for testing without a live database.
*   **Custom Gymnasium Environment**: `OfferRecommendationEnv` simulates the customer response dynamics.
*   **Advanced DQN Agent**:
    *   Dueling Network Architecture
    *   Double DQN
    *   Prioritized Experience Replay (PER)
    *   N-step Returns
*   **Scalable Framework**: Modular design supporting PPO and SAC algorithms for future extensions.
*   **Hydra Configuration**: Centralized configuration management.

## Project Structure

```
├── config/
│   └── config.yaml          # Main configuration file
├── src/
│   ├── algos/               # RL Algorithms (DQN, PPO, SAC)
│   ├── buffers/             # Replay Buffers (PER, N-step)
│   ├── data/                # Data Loaders (Teradata, Mock)
│   ├── envs/                # Gymnasium Environments
│   ├── models/              # Neural Networks
│   └── utils/               # Utilities
├── train_recommender.py     # Main training script
├── train_ppo.py             # Reference PPO script
├── train_sac.py             # Reference SAC script
└── README.md
```

## Installation

1.  Clone the repository.
2.  Install dependencies:
    ```bash
    pip install torch gymnasium numpy pandas hydra-core tensorboard
    # Optional: teradatasql
    ```

## Usage

### Training the Recommender

To train the DQN agent on the Offer Recommendation task:

```bash
python train_recommender.py
```

**Configuration Overrides:**

You can override any configuration parameter from the command line:

```bash
# Run with real database (requires teradatasql)
python train_recommender.py teradata.mock_data=False teradata.password=SECRET

# Change hyperparameters
python train_recommender.py algo.dqn.lr=0.0001 algo.dqn.batch_size=128
```

### Monitoring

Monitor training progress using TensorBoard:

```bash
tensorboard --logdir runs
```

## Algorithms

*   **DQN**: Optimized for discrete action spaces (selecting 1 offer from N).
*   **PPO**: On-policy algorithm for continuous/discrete control (Reference implementation included).
*   **SAC**: Off-policy algorithm for continuous control (Reference implementation included).
