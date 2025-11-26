"""
Load trained model and produce single offer recommendation for a given CUST_ID and week_nbr.
"""
import sys
import numpy as np
from .database_connector import TeradataConnector
from .data_loader import DataLoader
from .feature_engineer import FeatureEngineer
from .dqn_agent import DQNAgent

def recommend_for_customer(host, user, password, cust_id, week_nbr, model_path="dqn_model.h5"):
    conn = TeradataConnector(host=host, user=user, password=password)
    conn.connect()
    loader = DataLoader(conn)
    offers = loader.load_offers()
    customers = loader.load_customers()
    cust_row = customers[customers["CUST_ID"] == cust_id]
    if cust_row.empty:
        raise ValueError("customer not found")
    fe = FeatureEngineer()
    fe.fit_on_reference(customers, offers)
    # create a single-row input from customer + placeholder offer (we will evaluate each offer)
    env = __import__("dqn_agent").dqn_agent.RecommenderEnvironment if False else None  # placeholder to avoid circular import
    # build state for each offer and pick best action
    agent = DQNAgent(state_size=fe.transform_row_to_state(cust_row.iloc[0]).shape[0], action_size=len(offers))
    agent.load(model_path)
    best_offer = None
    best_q = -1e9
    for idx, offer_row in offers.reset_index().iterrows():
        # create synthetic merged row for this offer
        merged_row = cust_row.iloc[0].copy()
        merged_row["Offer_Pool_id"] = offer_row["Offer_Pool_id"]
        merged_row["OFFER_VALUE"] = offer_row["OFFER_VALUE"] if "OFFER_VALUE" in offer_row else offer_row.get("OFFER_VALUE", 0.0)
        merged_row["week_nbr"] = week_nbr
        state = fe.transform_row_to_state(merged_row)
        q = agent.model.predict(state.reshape(1, -1), verbose=0)[0]
        if q.max() > best_q:
            best_q = float(q.max())
            best_offer = int(offer_row["Offer_Pool_id"])
    conn.disconnect()
    return best_offer, best_q

if __name__ == "__main__":
    # example usage: python recommend.py <cust_id> <week_nbr>
    if len(sys.argv) < 3:
        print("usage: recommend.py <CUST_ID> <week_nbr>")
        sys.exit(1)
    cust_id = int(sys.argv[1])
    week_nbr = int(sys.argv[2])
    offer, score = recommend_for_customer("127.0.0.1", "dbc", "dbc", cust_id, week_nbr, model_path="dqn_model.h5")
    print("Recommended offer:", offer, "score:", score)