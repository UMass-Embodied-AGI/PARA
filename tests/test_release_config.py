from pathlib import Path

from omegaconf import OmegaConf

from verl.trainer.config import PPOConfig


ROOT = Path(__file__).resolve().parents[1]


def test_grad_recipe_matches_documented_settings():
    config = OmegaConf.merge(OmegaConf.structured(PPOConfig()), OmegaConf.load(ROOT / "grad/config.yaml"))
    config.data.seed = 17
    assert config.worker.rollout.seed == 17
    config.data.seed = 2026
    config = OmegaConf.to_object(config)
    config.deep_post_init()
    assert config.data.seed == config.worker.rollout.seed == 2026
    assert config.worker.actor.grad_enable and config.worker.actor.grad_coef == 1.0
    assert config.worker.actor.global_batch_size == 128 and config.worker.rollout.n == 8
    assert config.worker.actor.use_kl_loss and config.worker.actor.kl_coef == 0.01
    assert config.worker.actor.model.lora.rank == 0
    assert config.trainer.n_gpus_per_node == 4
    actor = config.worker.actor
    assert actor.ppo_epochs == 1 and actor.strategy == "fsdp"
    assert actor.model.enable_gradient_checkpointing and not actor.model.freeze_vision_tower
    assert actor.optim.strategy == "adamw" and actor.optim.lr == 1e-6
    assert actor.optim.weight_decay == 0.01 and actor.max_grad_norm == 1.0
    assert actor.optim.lr_scheduler_type == "constant" and actor.optim.lr_warmup_ratio == 0
    assert actor.kl_penalty == "low_var_kl"
    assert (actor.clip_ratio_low, actor.clip_ratio_high) == (0.2, 0.3)
    assert config.algorithm.adv_estimator == "grpo"
    assert config.worker.rollout.temperature == 1.0 and config.worker.rollout.top_p == 0.99
    assert config.data.max_response_length == 4096 and config.data.max_pixels == 1003520
    assert config.trainer.max_steps == 270
    assert config.data.train_files == "LMMs-Lab-Turtle/Vision-SR1-47K@train"
