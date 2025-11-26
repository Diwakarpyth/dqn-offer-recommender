import numpy as np
import torch
import logging

logger = logging.getLogger(__name__)

class SegmentTree:
    """Segment Tree for efficient range queries and updates (used for PER)."""
    def __init__(self, capacity, operation, init_value):
        self.capacity = capacity
        self.operation = operation
        self.tree = np.full(2 * capacity, init_value, dtype=np.float32)

    def _operate_helper(self, start, end, node, node_start, node_end):
        if start == node_start and end == node_end:
            return self.tree[node]
        mid = (node_start + node_end) // 2
        if end <= mid:
            return self._operate_helper(start, end, 2 * node, node_start, mid)
        elif start > mid:
            return self._operate_helper(start, end, 2 * node + 1, mid + 1, node_end)
        else:
            left = self._operate_helper(start, mid, 2 * node, node_start, mid)
            right = self._operate_helper(mid + 1, end, 2 * node + 1, mid + 1, node_end)
            return self.operation(left, right)

    def operate(self, start=0, end=0):
        if end <= 0:
            end += self.capacity
        end -= 1
        return self._operate_helper(start, end, 1, 0, self.capacity - 1)

    def __setitem__(self, idx, val):
        idx += self.capacity
        self.tree[idx] = val
        idx //= 2
        while idx >= 1:
            self.tree[idx] = self.operation(self.tree[2 * idx], self.tree[2 * idx + 1])
            idx //= 2

    def __getitem__(self, idx):
        return self.tree[self.capacity + idx]

class SumSegmentTree(SegmentTree):
    def __init__(self, capacity):
        super().__init__(capacity, operation=np.add, init_value=0.0)

    def find_prefixsum_idx(self, prefixsum):
        idx = 1
        while idx < self.capacity:
            if self.tree[2 * idx] > prefixsum:
                idx = 2 * idx
            else:
                prefixsum -= self.tree[2 * idx]
                idx = 2 * idx + 1
        return idx - self.capacity

class MinSegmentTree(SegmentTree):
    def __init__(self, capacity):
        super().__init__(capacity, operation=min, init_value=float('inf'))

class ReplayBuffer:
    """Prioritized Experience Replay buffer with optional N‑step returns.

    Stores (obs, action, reward, next_obs, done) tuples and provides
    sampling based on priority (TD‑error)."""
    def __init__(self, capacity, obs_shape, action_dim, device, n_step=1, gamma=0.99):
        self.capacity = capacity
        self.device = device
        self.n_step = n_step
        self.gamma = gamma
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)
        self.ptr = 0
        self.size = 0
        # PER parameters
        self.max_priority = 1.0
        self.alpha = 0.6
        self.beta = 0.4
        self.sum_tree = SumSegmentTree(capacity)
        self.min_tree = MinSegmentTree(capacity)
        self.n_step_buffer = []

    def add(self, obs, action, reward, next_obs, done):
        """Add a transition, handling N‑step logic.
        NaN checks are performed upstream; we simply store valid data.
        """
        self.n_step_buffer.append((obs, action, reward, next_obs, done))
        if len(self.n_step_buffer) < self.n_step:
            return
        # Compute n‑step return
        reward_n, next_obs_n, done_n = self._get_n_step_info()
        obs_n, action_n = self.n_step_buffer[0][:2]
        self._store(obs_n, action_n, reward_n, next_obs_n, done_n)
        if done:
            self.n_step_buffer = []

    def _get_n_step_info(self):
        reward, next_obs, done = self.n_step_buffer[-1][2:]
        for transition in reversed(self.n_step_buffer[:-1]):
            r, n_o, d = transition[2:]
            reward = r + self.gamma * reward * (1 - d)
            next_obs, done = (n_o, d) if d else (next_obs, done)
        return reward, next_obs, done

    def _store(self, obs, action, reward, next_obs, done):
        self.obs[self.ptr] = obs
        self.next_obs[self.ptr] = next_obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done
        # Assign max priority so new samples are likely to be drawn
        self.sum_tree[self.ptr] = self.max_priority ** self.alpha
        self.min_tree[self.ptr] = self.max_priority ** self.alpha
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, beta=None):
        if beta is None:
            beta = self.beta
        indices = self._sample_proportional(batch_size)
        # Compute importance‑sampling weights
        p_min = self.min_tree.operate(0, self.capacity) / self.sum_tree.operate(0, self.capacity)
        max_weight = (p_min * self.size) ** (-beta)
        weights = []
        for idx in indices:
            p_sample = self.sum_tree[idx] / self.sum_tree.operate(0, self.capacity)
            w = (p_sample * self.size) ** (-beta)
            weights.append(w / max_weight)
        weights = np.array(weights, dtype=np.float32)
        # Clamp to avoid zero weights which would zero out loss
        weights = np.clip(weights, 1e-6, None)
        batch = (
            torch.as_tensor(self.obs[indices], device=self.device),
            torch.as_tensor(self.actions[indices], device=self.device),
            torch.as_tensor(self.rewards[indices], device=self.device),
            torch.as_tensor(self.next_obs[indices], device=self.device),
            torch.as_tensor(self.dones[indices], device=self.device),
            torch.as_tensor(weights, device=self.device),
            indices,
        )
        return batch

    def _sample_proportional(self, batch_size):
        indices = []
        p_total = self.sum_tree.operate(0, self.capacity)
        if np.isnan(p_total) or p_total <= 0:
            return np.random.choice(self.size, batch_size).tolist()
        segment = p_total / batch_size
        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            try:
                upperbound = np.random.uniform(a, b)
            except OverflowError:
                logger.error(
                    f"OverflowError in _sample_proportional: p_total={p_total}, batch_size={batch_size}, segment={segment}, a={a}, b={b}, i={i}"
                )
                upperbound = a
            idx = self.sum_tree.find_prefixsum_idx(upperbound)
            indices.append(idx)
        return indices

    def update_priorities(self, indices, priorities):
        for idx, priority in zip(indices, priorities):
            if np.isnan(priority) or priority <= 0:
                priority = 1e-6
            self.sum_tree[idx] = priority ** self.alpha
            self.min_tree[idx] = priority ** self.alpha
            self.max_priority = max(self.max_priority, priority)
