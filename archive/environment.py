"""
RecommenderEnvironment: minimal environment that maps state + action -> reward using historical flags.
Action = index into offer_pool list (Offer_Pool_id mapping handled externally).
"""
from typing import Dict
import numpy as np

class RecommenderEnvironment:
    def __init__(self, offer_id_list):
        # offer_id_list: list of Offer_Pool_id mapping action idx -> offer_id
        self.offer_id_list = list(offer_id_list)
        self.action_size = len(self.offer_id_list)

    @staticmethod
    def reward_from_flags(view: int, click: int, send2card: int, redeemed: int) -> float:
        if redeemed:
            return 10.0
        if send2card:
            return 2.0
        if click:
            return 1.0
        if view:
            return 0.5
        return -1.0

    def step_from_row(self, state: np.ndarray, offered_id: int, row_flags: Dict) -> (np.ndarray, float, bool, Dict):
        """
        For historical training: determine reward by checking whether offered_id == historical Offer_Pool_id
        If training with logged-policy data, only rows where offered_id matches logged offer are valid; else we simulate.
        Here we use row_flags (VIEWED_FLAG etc.) as the observed outcome for the offer in that row.
        """
        view = int(row_flags.get("VIEWED_FLAG", 0))
        click = int(row_flags.get("CLICKED_FLAG", 0))
        send2card = int(row_flags.get("SEND2CARD_FLAG", 0))
        redeemed = int(row_flags.get("REDEEMED_FLAG", 0))
        reward = self.reward_from_flags(view, click, send2card, redeemed)
        done = True  # single-step per row/week
        info = {"view": view, "click": click, "send2card": send2card, "redeemed": redeemed}
        next_state = state  # in this simple episodic setup
        return next_state, float(reward), done, info