"""
Paper 24: Machine Super Intelligence / AIXI
Version A: High-Level PyTorch Implementation

Implements an approximation of the AIXI agent — the theoretically optimal
reinforcement learning agent that considers all computable environments
weighted by their algorithmic complexity.

Key concepts:
    - Universal intelligence measure: reward-weighted sum over all environments
    - AIXI approximation: learned environment model + planning via MCTS
    - Monte Carlo Tree Search for action selection given a world model
    - Bayesian model averaging over environment hypotheses
"""
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from core import set_seed, get_device


# ============================================================================
# Section 1: Environment Model
# ============================================================================

class EnvironmentModel(nn.Module):
    """
    Learned environment model that predicts next state and reward.

    Approximates the environment dynamics: given (state, action), predicts
    the next state and immediate reward. This is the core of model-based RL
    and the AIXI approximation — instead of considering all computable
    programs, we learn a neural network approximation of the environment.

    Args:
        state_dim: Dimensionality of the state space.
        num_actions: Number of discrete actions.
        hidden_dim: Hidden layer size.
    """

    def __init__(self, state_dim: int, num_actions: int, hidden_dim: int = 64):
        super().__init__()
        self.state_dim = state_dim
        self.num_actions = num_actions

        # Encode state + action into a joint representation
        self.encoder = nn.Sequential(
            nn.Linear(state_dim + num_actions, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Predict next state
        self.state_head = nn.Linear(hidden_dim, state_dim)

        # Predict reward (scalar)
        self.reward_head = nn.Linear(hidden_dim, 1)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Predict next state and reward given current state and action.

        Args:
            state: (batch, state_dim) current state.
            action: (batch, num_actions) one-hot encoded action.

        Returns:
            next_state: (batch, state_dim) predicted next state.
            reward: (batch, 1) predicted reward.
        """
        x = torch.cat([state, action], dim=-1)
        h = self.encoder(x)
        next_state = self.state_head(h)
        reward = self.reward_head(h)
        return next_state, reward


# ============================================================================
# Section 2: Monte Carlo Tree Search Planner
# ============================================================================

class MCTSNode:
    """A node in the MCTS tree."""

    def __init__(self, state: torch.Tensor, parent: Optional["MCTSNode"] = None,
                 action: Optional[int] = None):
        self.state = state
        self.parent = parent
        self.action = action
        self.children: dict[int, "MCTSNode"] = {}
        self.visit_count = 0
        self.total_value = 0.0

    @property
    def value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count

    def ucb1(self, exploration: float = 1.41) -> float:
        """Upper Confidence Bound for tree policy."""
        if self.visit_count == 0:
            return float("inf")
        parent_visits = self.parent.visit_count if self.parent else 1
        exploit = self.total_value / self.visit_count
        explore = exploration * (torch.log(torch.tensor(float(parent_visits))) / self.visit_count).sqrt().item()
        return exploit + explore


class MCTSPlanner:
    """
    Monte Carlo Tree Search using a learned environment model.

    MCTS is the planning component of the AIXI approximation.
    Instead of exhaustively searching all futures (intractable),
    MCTS samples promising trajectories guided by UCB1.

    The four MCTS phases:
        1. Selection: traverse tree using UCB1 to pick promising nodes
        2. Expansion: add a new child node
        3. Simulation: rollout from new node using the model
        4. Backpropagation: update values along the path

    Args:
        model: Learned environment model for simulation.
        num_actions: Number of discrete actions.
        num_simulations: How many MCTS iterations per action selection.
        max_depth: Maximum rollout depth.
        discount: Reward discount factor.
    """

    def __init__(self, model: EnvironmentModel, num_actions: int,
                 num_simulations: int = 50, max_depth: int = 10,
                 discount: float = 0.99):
        self.model = model
        self.num_actions = num_actions
        self.num_simulations = num_simulations
        self.max_depth = max_depth
        self.discount = discount

    @torch.no_grad()
    def select_action(self, state: torch.Tensor) -> int:
        """
        Run MCTS from the given state and return the best action.

        Args:
            state: (state_dim,) current state tensor.

        Returns:
            Best action index.
        """
        root = MCTSNode(state)

        for _ in range(self.num_simulations):
            node = self._select(root)
            child = self._expand(node)
            value = self._simulate(child)
            self._backpropagate(child, value)

        # Choose action with highest visit count (robust)
        best_action = max(root.children.keys(),
                          key=lambda a: root.children[a].visit_count)
        return best_action

    def _select(self, node: MCTSNode) -> MCTSNode:
        """Traverse tree using UCB1 until a leaf is found."""
        while node.children and len(node.children) == self.num_actions:
            node = max(node.children.values(), key=lambda n: n.ucb1())
        return node

    def _expand(self, node: MCTSNode) -> MCTSNode:
        """Add a new child node for an untried action."""
        tried = set(node.children.keys())
        untried = [a for a in range(self.num_actions) if a not in tried]
        if not untried:
            # All expanded, return node with highest UCB1
            return max(node.children.values(), key=lambda n: n.ucb1())

        action = untried[torch.randint(len(untried), (1,)).item()]
        action_onehot = F.one_hot(torch.tensor(action), self.num_actions).float().unsqueeze(0)
        state = node.state.unsqueeze(0) if node.state.dim() == 1 else node.state

        next_state, _ = self.model(state, action_onehot)
        child = MCTSNode(next_state.squeeze(0), parent=node, action=action)
        node.children[action] = child
        return child

    def _simulate(self, node: MCTSNode) -> float:
        """Rollout from node using random actions and the model."""
        state = node.state.unsqueeze(0) if node.state.dim() == 1 else node.state
        total_reward = 0.0

        for depth in range(self.max_depth):
            action = torch.randint(self.num_actions, (1,)).item()
            action_onehot = F.one_hot(torch.tensor(action), self.num_actions).float().unsqueeze(0)
            state, reward = self.model(state, action_onehot)
            total_reward += (self.discount ** depth) * reward.item()

        return total_reward

    def _backpropagate(self, node: MCTSNode, value: float):
        """Update statistics up the tree."""
        while node is not None:
            node.visit_count += 1
            node.total_value += value
            node = node.parent


# ============================================================================
# Section 3: AIXI Approximation Agent
# ============================================================================

class AIXIApprox:
    """
    AIXI Approximation: model-based RL with Bayesian model averaging.

    The true AIXI agent maintains a belief over ALL computable environments,
    weighted by 2^(-K(env)) where K is Kolmogorov complexity.
    This approximation:
        1. Maintains an ensemble of environment models (approximating
           the mixture over programs)
        2. Uses MCTS for planning (approximating the expectimax search)
        3. Updates model weights based on prediction accuracy (approximating
           Bayesian updating with Solomonoff prior)

    Args:
        state_dim: State space dimensionality.
        num_actions: Number of discrete actions.
        num_models: Number of environment models in the ensemble.
        hidden_dim: Hidden size for each model.
        lr: Learning rate for model updates.
    """

    def __init__(self, state_dim: int, num_actions: int, num_models: int = 3,
                 hidden_dim: int = 64, lr: float = 1e-3):
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.num_models = num_models
        self.device = get_device()

        # Ensemble of environment models (approximates universal mixture)
        self.models = [
            EnvironmentModel(state_dim, num_actions, hidden_dim).to(self.device)
            for _ in range(num_models)
        ]
        self.optimizers = [
            torch.optim.Adam(m.parameters(), lr=lr) for m in self.models
        ]

        # Log-weights for Bayesian model averaging (initially uniform)
        self.log_weights = torch.zeros(num_models)

        # Planner uses the mixture prediction
        self.planner = MCTSPlanner(
            self.models[0], num_actions,
            num_simulations=30, max_depth=5
        )

    def select_action(self, state: torch.Tensor) -> int:
        """
        Select action using the best model for planning.

        Uses the model with highest posterior weight for MCTS planning.
        """
        best_model_idx = self.log_weights.argmax().item()
        self.planner.model = self.models[best_model_idx]
        return self.planner.select_action(state.to(self.device))

    def update(self, state: torch.Tensor, action: int,
               next_state: torch.Tensor, reward: float):
        """
        Update all models and their Bayesian weights.

        Each model is trained on the transition. Models that predict
        better get higher weight (approximating Bayes' rule with
        Solomonoff-like prior).

        Args:
            state: Current state.
            action: Action taken.
            next_state: Observed next state.
            reward: Observed reward.
        """
        state = state.to(self.device).unsqueeze(0)
        next_state = next_state.to(self.device).unsqueeze(0)
        action_onehot = F.one_hot(
            torch.tensor([action], device=self.device), self.num_actions
        ).float()
        reward_tensor = torch.tensor([[reward]], device=self.device, dtype=torch.float32)

        for i, (model, optimizer) in enumerate(zip(self.models, self.optimizers)):
            model.train()
            pred_next, pred_reward = model(state, action_onehot)

            loss_state = F.mse_loss(pred_next, next_state)
            loss_reward = F.mse_loss(pred_reward, reward_tensor)
            loss = loss_state + loss_reward

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Update Bayesian weight: log p(data | model_i)
            # Better predictions -> higher weight
            self.log_weights[i] -= loss.item()

        # Normalize log weights for numerical stability
        self.log_weights -= self.log_weights.max()


# ============================================================================
# Section 4: Simple Bandit Environment
# ============================================================================

class SimpleBanditEnv:
    """
    Multi-armed bandit environment for testing.

    A simple environment where the agent must learn which arm gives
    the highest expected reward. State is constant (stateless bandit).

    Args:
        num_arms: Number of bandit arms (actions).
        seed: Random seed.
    """

    def __init__(self, num_arms: int = 4, seed: int = 42):
        self.num_arms = num_arms
        rng = torch.Generator().manual_seed(seed)
        # Each arm has a fixed mean reward
        self.arm_means = torch.rand(num_arms, generator=rng)
        self.best_arm = self.arm_means.argmax().item()
        self.state_dim = 1  # Stateless: single dummy state dimension

    def reset(self) -> torch.Tensor:
        """Return initial state (constant for bandit)."""
        return torch.zeros(self.state_dim)

    def step(self, action: int) -> tuple[torch.Tensor, float]:
        """
        Take action (pull arm) and observe reward.

        Returns:
            next_state: Same constant state.
            reward: Noisy reward from the chosen arm.
        """
        reward = self.arm_means[action].item() + 0.1 * torch.randn(1).item()
        next_state = torch.zeros(self.state_dim)
        return next_state, reward


# ============================================================================
# Section 5: Demo
# ============================================================================

if __name__ == "__main__":
    from core import set_seed

    set_seed(42)
    print("=" * 60)
    print("Paper 24: AIXI Approximation Demo")
    print("=" * 60)

    # Setup
    num_arms = 4
    env = SimpleBanditEnv(num_arms=num_arms, seed=123)
    print(f"\nBandit environment with {num_arms} arms")
    print(f"Arm means: {env.arm_means.tolist()}")
    print(f"Optimal arm: {env.best_arm} (mean={env.arm_means[env.best_arm]:.3f})")

    # Create AIXI approximation agent
    agent = AIXIApprox(
        state_dim=env.state_dim,
        num_actions=num_arms,
        num_models=3,
        hidden_dim=32,
        lr=1e-2,
    )

    # Training loop
    num_episodes = 200
    total_reward = 0.0
    optimal_count = 0
    window_size = 50

    print(f"\nTraining for {num_episodes} episodes...")
    for ep in range(num_episodes):
        state = env.reset()
        action = agent.select_action(state)
        next_state, reward = env.step(action)
        agent.update(state, action, next_state, reward)

        total_reward += reward
        if action == env.best_arm:
            optimal_count += 1

        if (ep + 1) % window_size == 0:
            avg_reward = total_reward / window_size
            opt_rate = optimal_count / window_size
            print(f"  Episodes {ep - window_size + 2}-{ep + 1}: "
                  f"avg_reward={avg_reward:.3f}, optimal_rate={opt_rate:.1%}")
            total_reward = 0.0
            optimal_count = 0

    # Final model weights
    weights = F.softmax(agent.log_weights, dim=0)
    print(f"\nFinal model weights: {weights.tolist()}")
    print("=" * 60)
    print("Demo complete.")
    print("=" * 60)
