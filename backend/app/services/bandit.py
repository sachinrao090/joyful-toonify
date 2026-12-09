# Implements the $\epsilon$-Greedy Multi-Armed Bandit (reinforceent learning) with incremental Q-value updates:

import json
import os
import random
from dataclasses import asdict, dataclass

REWARD_MAP = {
    "download": 1.0,
    "share": 0.8,
    "like": 0.5,
    "regenerate": -0.2,
}


@dataclass
class ArmStats:
    pulls: int = 0
    q_value: float = 0.0


class EpsilonGreedyBandit:
    """Multi-armed bandit recommender that adapts cartoon style rankings to user feedback."""

    DEFAULT_ARMS = ("jp_face", "hayao", "shinkai", "comic_sketch", "scene_whitebox")

    def __init__(
        self,
        epsilon: float = 0.15,
        state_path: str = "outputs/bandit_state.json",
        arms: tuple[str, ...] = DEFAULT_ARMS,
    ):
        self.epsilon = epsilon
        self.state_path = state_path
        self.arms: dict[str, ArmStats] = {a: ArmStats() for a in arms}
        self._load()

    def _load(self) -> None:
        if self.state_path and os.path.exists(self.state_path):
            with open(self.state_path, encoding="utf-8") as f:
                raw = json.load(f)
            for arm, vals in raw.items():
                if arm in self.arms:
                    self.arms[arm] = ArmStats(pulls=vals["pulls"], q_value=vals["q_value"])

    def _save(self) -> None:
        if not self.state_path:
            return
        os.makedirs(os.path.dirname(self.state_path) or ".", exist_ok=True)
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump({k: asdict(v) for k, v in self.arms.items()}, f, indent=2)

    def select_style(self) -> tuple[str, str]:
        """Returns (chosen_style, policy_mode) where policy_mode is 'explore' or 'exploit'."""
        if random.random() < self.epsilon:
            return random.choice(list(self.arms.keys())), "explore"
        best_q = max(s.q_value for s in self.arms.values())
        best_arms = [arm for arm, s in self.arms.items() if s.q_value == best_q]
        return random.choice(best_arms), "exploit"

    def update(self, style: str, event: str) -> ArmStats:
        if style not in self.arms:
            raise ValueError(f"Unknown style arm: {style}")
        if event not in REWARD_MAP:
            raise ValueError(f"Unknown feedback event: {event}")

        reward = REWARD_MAP[event]
        arm = self.arms[style]
        arm.pulls += 1
        arm.q_value += (reward - arm.q_value) / arm.pulls
        self._save()
        return arm

    def ranked_recommendations(self) -> list[dict]:
        return [
            {"style": k, "q_value": round(v.q_value, 4), "pulls": v.pulls}
            for k, v in sorted(self.arms.items(), key=lambda item: item[1].q_value, reverse=True)
        ]


def run_simulation(steps: int = 400) -> None:
    """Simulates user preferences where 'hayao' has the highest true download rate."""
    true_download_probs = {
        "jp_face": 0.45,
        "hayao": 0.82,
        "shinkai": 0.55,
        "comic_sketch": 0.30,
        "scene_whitebox": 0.40,
    }
    random.seed(42)
    bandit = EpsilonGreedyBandit(epsilon=0.15, state_path="")
    for _ in range(steps):
        style, _ = bandit.select_style()
        event = "download" if random.random() < true_download_probs[style] else "regenerate"
        bandit.update(style, event)

    print(f"\nEpsilon-Greedy Bandit Convergence ({steps} interactions):")
    for row in bandit.ranked_recommendations():
        print(f"  {row['style']:16s} | Q-value: {row['q_value']:+.4f} | Pulls: {row['pulls']}")


if __name__ == "__main__":
    run_simulation(400)