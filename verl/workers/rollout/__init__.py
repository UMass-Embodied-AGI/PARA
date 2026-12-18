from .config import RolloutConfig


__all__ = ["RolloutConfig", "vLLMRollout"]


def __getattr__(name):
    if name == "vLLMRollout":
        from .vllm_rollout_spmd import vLLMRollout
        return vLLMRollout
    raise AttributeError(name)
