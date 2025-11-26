"""
DQNAgent: simple Deep Q-Network (TensorFlow Keras), replay buffer, epsilon-greedy.
"""
import numpy as np
import random
from collections import deque
from typing import Tuple
import tensorflow as tf
from keras import layers, models, optimizers

class DQNAgent:
    def __init__(self, state_size: int, action_size: int, lr: float = 1e-3, gamma: float = 0.99,
                 epsilon: float = 1.0, epsilon_min: float = 0.05, epsilon_decay: float = 0.995,
                 replay_size: int = 50000):
        self.state_size = state_size
        self.action_size = action_size
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.memory = deque(maxlen=replay_size)
        self.model = self._build_model()
        self.target = self._build_model()
        self.update_target()

    def _build_model(self):
        inputs = layers.Input(shape=(self.state_size,))
        x = layers.Dense(128, activation="relu")(inputs)
        x = layers.Dense(128, activation="relu")(x)
        outputs = layers.Dense(self.action_size, activation="linear")(x)
        model = models.Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer=optimizers.Adam(learning_rate=self.lr), loss="huber")
        return model

    def update_target(self):
        self.target.set_weights(self.model.get_weights())

    def remember(self, s, a, r, s2, done):
        self.memory.append((s, a, r, s2, done))

    def act(self, state: np.ndarray, deterministic: bool = False) -> int:
        if not deterministic and np.random.rand() < self.epsilon:
            return random.randrange(self.action_size)
        q = self.model.predict(state.reshape(1, -1), verbose=0)[0]
        return int(np.argmax(q))

    def replay(self, batch_size: int = 32):
        if len(self.memory) < batch_size:
            return
        batch = random.sample(self.memory, batch_size)
        states = np.array([t[0] for t in batch], dtype=np.float32)
        actions = np.array([t[1] for t in batch], dtype=np.int32)
        rewards = np.array([t[2] for t in batch], dtype=np.float32)
        next_states = np.array([t[3] for t in batch], dtype=np.float32)
        dones = np.array([t[4] for t in batch], dtype=np.float32)

        q = self.model.predict(states, verbose=0)
        q_next = self.target.predict(next_states, verbose=0)
        for i in range(len(batch)):
            target = rewards[i] if dones[i] else rewards[i] + self.gamma * np.max(q_next[i])
            q[i][actions[i]] = target
        self.model.fit(states, q, epochs=1, verbose=0)
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save(self, path: str):
        self.model.save(path)

    def load(self, path: str):
        self.model = tf.keras.models.load_model(path)
        self.update_target()