"""cae_gym：CAE Gym 骨架（M3 本体）——env / 分层奖励 / 多轮纠错 episode / LLM 策略。"""

from . import env, episode, fem, law, llm, prompts, reward, shell
from .env import AbaqusBackend, CaeEnv, FakeBackend, abaqus_cmd
from .episode import Trajectory, run_episode
from .llm import GlmPolicy, call_glm, extract_deck
from .fem import FemBackend, FemOrAbaqus, FemUnsupported
from .law import LawBackend, LawOrAbaqus, LawUnsupported
from .shell import ShellBackend, ShellOrAbaqus, ShellUnsupported
from .reward import RewardConfig, RoundScore, episode_reward, score_round

__all__ = [
    "env", "episode", "fem", "law", "llm", "prompts", "reward", "shell",
    "AbaqusBackend", "CaeEnv", "FakeBackend", "abaqus_cmd",
    "FemBackend", "FemOrAbaqus", "FemUnsupported",
    "LawBackend", "LawOrAbaqus", "LawUnsupported",
    "ShellBackend", "ShellOrAbaqus", "ShellUnsupported",
    "Trajectory", "run_episode",
    "GlmPolicy", "call_glm", "extract_deck",
    "RewardConfig", "RoundScore", "episode_reward", "score_round",
]
