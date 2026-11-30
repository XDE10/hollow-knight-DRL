"""hkrl — Hollow Knight reinforcement learning package.

Layout (see ../../../README.md):

    protocol      wire constants + (de)serialization helpers over schema/hkrl.fbs
    transport/    pluggable Transport (tcp, shared_memory)
    env           Gymnasium env (HKRLEnv)
    spaces        hybrid action space, entity-list obs space, action mask layout
    reward        RewardEvent[] -> scalar (config-weighted)
    wrappers      observation tiers, normalization, frame ops
    models/       encoders, entity attention, recurrent ActorCritic, heads
    training/     PPO / RecurrentPPO, rollout buffers, GAE
    worker/       GameWorker, checkpoint client
    learner/      checkpoint registry and payloads
    eval/         scripted policies
    utils/        config, logging, seeding, registry
"""

from __future__ import annotations

from hkrl.protocol import SCHEMA_VERSION

__all__ = ["SCHEMA_VERSION", "__version__"]

__version__ = "0.1.0"
