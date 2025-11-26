"""
Training script with larger prefetch window and micro-batch processing plus simple performance optimizations:
- prefetch_limit: target number of records to consider per outer window (1_000_000)
- micro_batch_size: how many records fetched/processed at a time (10_000)
- replay_every: call replay() every N steps instead of every step
- replay_batch_size: minibatch size for replay (larger for throughput)
- target_update_steps: frequency to copy weights to target network
"""
import os
import sys
import time
import numpy as np
try:
    from dqn_offer_recommender.database_connector import TeradataConnector
    from dqn_offer_recommender.data_loader import DataLoader
    from dqn_offer_recommender.feature_engineer import FeatureEngineer
    from dqn_offer_recommender.environment import RecommenderEnvironment
    from dqn_offer_recommender.dqn_agent import DQNAgent
except Exception:
    from database_connector import TeradataConnector
    from data_loader import DataLoader
    from feature_engineer import FeatureEngineer
    from environment import RecommenderEnvironment
    from dqn_agent import DQNAgent

def _find_column(df, candidates):
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols:
            return cols[cand.lower()]
    return None

def run_training(
    host, user, password, port=None,
    episodes=1,
    prefetch_limit: int = 1000000,   # outer window (requested)
    micro_batch_size: int = 100000,   # process this many records at a time
    model_out="dqn_model.h5",
    print_every_steps: int = 50000,
    replay_every: int = 8,            # call replay every N steps
    replay_batch_size: int = 128,     # larger batch for better GPU/CPU throughput
    target_update_steps: int = 20000
):
    conn = TeradataConnector(host=host, user=user, password=password, port=port)
    conn.connect()
    loader = DataLoader(conn)
    fe = FeatureEngineer()
    # fit encoders on reference small tables
    offers = loader.load_offers()
    customers = loader.load_customers()

    if offers is None or offers.shape[0] == 0:
        conn.disconnect()
        raise RuntimeError("Offers table is empty.")
    if customers is None or customers.shape[0] == 0:
        conn.disconnect()
        raise RuntimeError("Customers table is empty.")

    offer_id_col = _find_column(offers, ["Offer_Pool_id", "Offer_Pool_Id", "OFFER_POOL_ID", "offer_id", "Offer_PoolId"])
    if offer_id_col is None:
        conn.disconnect()
        raise KeyError("Could not find Offer Pool id column in offers table.")

    fe.fit_on_reference(customers, offers)
    env = RecommenderEnvironment(offer_id_list=offers[offer_id_col].tolist())

    # sample merged row to compute state size
    sample_customer = customers.iloc[0]
    sample_offer = offers.iloc[0]
    merged_sample = sample_customer.copy()
    merged_sample["Offer_Pool_id"] = sample_offer.get(offer_id_col)
    offer_value_col = _find_column(offers, ["OFFER_VALUE", "Offer_Value", "offer_value", "OFFERVAL"])
    merged_sample["OFFER_VALUE"] = sample_offer.get(offer_value_col) if offer_value_col else 0.0

    state_size = fe.transform_row_to_state(merged_sample).shape[0]
    action_size = env.action_size
    agent = DQNAgent(state_size, action_size)

    step = 0
    total_processed = 0
    running_reward_sum = 0.0
    running_reward_count = 0
    start_time = time.time()

    # Stream micro-batches and stop when we've processed prefetch_limit per epoch
    for ep in range(episodes):
        total_in_window = 0
        chunk_idx = 0
        gen = loader.stream_issuance_merged(batch_size=micro_batch_size)
        for merged_chunk in gen:
            chunk_idx += 1
            if merged_chunk is None or merged_chunk.shape[0] == 0:
                continue

            # vectorized transform of the micro-batch (transform_chunk already returns stacked arrays)
            X_chunk, y_info = fe.transform_chunk(merged_chunk)
            rows_in_chunk = X_chunk.shape[0]

            # Batch predict Q-values for improved throughput and to enable batch greedy decision
            try:
                q_batch = agent.model.predict(X_chunk, verbose=0)
            except Exception:
                q_batch = None

            # compute actions for the batch with epsilon-greedy using vectorized approach
            rand_vals = np.random.rand(rows_in_chunk)
            eps_mask = (rand_vals < agent.epsilon)
            greedy_actions = np.argmax(q_batch, axis=1) if q_batch is not None else np.array([agent.act(s) for s in X_chunk])
            # final actions: where eps_mask True -> random, else greedy
            random_actions = np.random.randint(0, agent.action_size, size=rows_in_chunk)
            batch_actions = np.where(eps_mask, random_actions, greedy_actions)

            # compute rewards vectorized
            # y_info columns: view, click, send2card, redeemed, Offer_Pool_id
            viewed = y_info[:,0] == 1
            clicked = y_info[:,1] == 1
            send2card = y_info[:,2] == 1
            redeemed = y_info[:,3] == 1
            rewards = np.full(rows_in_chunk, -1.0, dtype=np.float32)
            rewards[viewed] = 0.5
            rewards[clicked] = 1.0
            rewards[send2card] = 2.0
            rewards[redeemed] = 10.0
            # redeemed overrides others
            rewards[redeemed] = 10.0

            # store experiences into replay memory
            for i in range(rows_in_chunk):
                s = X_chunk[i]
                a = int(batch_actions[i])
                r = float(rewards[i])
                s2 = s  # single-step episodic; no next-state evolution in this data-driven setup
                done = True
                agent.remember(s, a, r, s2, done)

                # periodic local accounting
                step += 1
                total_processed += 1
                total_in_window += 1
                running_reward_sum += r
                running_reward_count += 1

                # call replay periodically instead of every step for speed
                if step % replay_every == 0:
                    agent.replay(batch_size=replay_batch_size)

                # update target network occasionally
                if step % target_update_steps == 0:
                    agent.update_target()

                if step % print_every_steps == 0:
                    elapsed = time.time() - start_time
                    avg_reward = running_reward_sum / max(1, running_reward_count)
                    print(f"[Epoch {ep+1}] Step {step} | Chunk {chunk_idx} rows {rows_in_chunk} | Total processed {total_processed} | Window processed {total_in_window}/{prefetch_limit} | Avg reward {avg_reward:.4f} | Epsilon {agent.epsilon:.4f} | Elapsed {elapsed:.1f}s", flush=True)
                    running_reward_sum = 0.0
                    running_reward_count = 0

            # chunk summary
            elapsed = time.time() - start_time
            print(f"[Epoch {ep+1}] Finished chunk {chunk_idx} (rows {rows_in_chunk}). Window processed {total_in_window}/{prefetch_limit}. Total processed: {total_processed}. Epsilon: {agent.epsilon:.4f}. Elapsed {elapsed:.1f}s", flush=True)

            # break the window if we've reached prefetch_limit (controls outer window size)
            if total_in_window >= prefetch_limit:
                print(f"[Epoch {ep+1}] Reached prefetch window limit of {prefetch_limit} records, rolling window.", flush=True)
                break

        # end of streaming for this epoch/window
        # one final replay at epoch end to consume recent experiences
        agent.replay(batch_size=replay_batch_size)
        agent.update_target()

    # save model and cleanup
    agent.save(model_out)
    conn.disconnect()
    total_time = time.time() - start_time
    print(f"Training complete, model saved to {model_out}. Total steps: {step}. Total time: {total_time:.1f}s")

if __name__ == "__main__":
    try:
        run_training(
            host="127.0.0.1", user="dbc", password="dbc", port=None,
            episodes=1, prefetch_limit=1000000, micro_batch_size=100000,
            print_every_steps=50000, replay_every=8, replay_batch_size=128, target_update_steps=20000
        )
    except Exception as e:
        print("Training failed:", e, file=sys.stderr)
        raise