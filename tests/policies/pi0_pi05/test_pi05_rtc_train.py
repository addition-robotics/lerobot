#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for training-time RTC (arXiv 2512.05964) in the PI0.5 policy."""

import os

import pytest
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05 import PI05Config, PI05Policy, make_pi05_pre_post_processors
from lerobot.policies.pi_gemma import PiGemmaRMSNorm
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.utils.random_utils import set_seed

# Model-instantiating tests are skipped in CI like the other pi05 RTC tests.
heavy = pytest.mark.skipif(
    os.environ.get("CI") == "true" or os.environ.get("GITHUB_ACTIONS") == "true",
    reason="instantiates a full policy, too heavy for CI",
)

ACTION_DIM = 7
STATE_DIM = 14
CHUNK_SIZE = 10


def test_config_validates_rtc_max_delay():
    with pytest.raises(ValueError, match="rtc_max_delay"):
        PI05Config(chunk_size=10, n_action_steps=10, rtc_max_delay=10)
    with pytest.raises(ValueError, match="rtc_max_delay"):
        PI05Config(rtc_max_delay=-1)
    with pytest.raises(ValueError, match="mutually exclusive"):
        PI05Config(rtc_max_delay=5, rtc_config=RTCConfig(enabled=True))
    PI05Config(rtc_max_delay=5, rtc_config=RTCConfig(enabled=False))  # ok


def test_adarms_per_token_cond_matches_broadcast():
    torch.manual_seed(0)
    norm = PiGemmaRMSNorm(8, cond_dim=6)
    torch.nn.init.normal_(norm.dense.weight)  # zero-init would make modulation constant
    x = torch.randn(2, 5, 8)
    cond = torch.randn(2, 6)

    out_2d, gate_2d = norm(x, cond=cond)
    out_3d, gate_3d = norm(x, cond=cond[:, None, :].expand(2, 5, 6))
    assert torch.allclose(out_2d, out_3d, atol=1e-6)
    assert torch.allclose(gate_2d.expand_as(gate_3d), gate_3d, atol=1e-6)

    # Per-token cond really modulates per token: change token 3's cond only.
    cond_var = cond[:, None, :].repeat(1, 5, 1)
    cond_var[:, 3] += 1.0
    out_var, _ = norm(x, cond=cond_var)
    assert torch.allclose(out_var[:, :3], out_3d[:, :3], atol=1e-6)
    assert not torch.allclose(out_var[:, 3], out_3d[:, 3], atol=1e-6)


def make_policy(rtc_max_delay: int) -> tuple[PI05Policy, object]:
    set_seed(0)  # same seed -> identical random init across calls
    config = PI05Config(
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        max_action_dim=ACTION_DIM,
        max_state_dim=STATE_DIM,
        chunk_size=CHUNK_SIZE,
        n_action_steps=CHUNK_SIZE,
        num_inference_steps=3,
        rtc_max_delay=rtc_max_delay,
        dtype="float32",
        device="cpu",
    )
    config.input_features = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,)),
        "observation.images.base_0_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
    }
    config.output_features = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,)),
    }
    dataset_stats = {
        "observation.state": {
            "mean": torch.zeros(STATE_DIM),
            "std": torch.ones(STATE_DIM),
            "q01": -torch.ones(STATE_DIM),
            "q99": torch.ones(STATE_DIM),
        },
        "action": {
            "mean": torch.zeros(ACTION_DIM),
            "std": torch.ones(ACTION_DIM),
            "q01": -torch.ones(ACTION_DIM),
            "q99": torch.ones(ACTION_DIM),
        },
        "observation.images.base_0_rgb": {
            "mean": torch.zeros(3, 224, 224),
            "std": torch.ones(3, 224, 224),
        },
    }
    policy = PI05Policy(config)
    preprocessor, _ = make_pi05_pre_post_processors(config=config, dataset_stats=dataset_stats)
    return policy, preprocessor


def make_batch(preprocessor, with_actions: bool):
    torch.manual_seed(1)
    batch = {
        "observation.state": torch.randn(2, STATE_DIM),
        "observation.images.base_0_rgb": torch.rand(2, 3, 224, 224),
        "task": ["Pick up the object"] * 2,
    }
    if with_actions:
        batch["action"] = torch.randn(2, CHUNK_SIZE, ACTION_DIM)
    return preprocessor(batch)


@heavy
def test_delay_zero_matches_stock_loss():
    # One policy at a time: two instances OOM a 32 GB machine.
    import gc

    policy_stock, preprocessor = make_policy(rtc_max_delay=0)
    batch = make_batch(preprocessor, with_actions=True)
    torch.manual_seed(7)
    with torch.no_grad():
        loss_stock, _ = policy_stock.forward(batch)
    del policy_stock
    gc.collect()

    policy_rtc, _ = make_policy(rtc_max_delay=4)  # same seed -> identical weights
    policy_rtc.model.sample_rtc_delay = lambda bsize, device: torch.zeros(
        bsize, dtype=torch.long, device=device
    )
    torch.manual_seed(7)
    with torch.no_grad():
        loss_rtc, _ = policy_rtc.forward(batch)
    assert torch.allclose(loss_rtc, loss_stock, atol=1e-5), (loss_rtc, loss_stock)


@heavy
def test_prefix_loss_is_masked():
    delay = 3
    policy, preprocessor = make_policy(rtc_max_delay=4)
    policy.model.sample_rtc_delay = lambda bsize, device: torch.full(
        (bsize,), delay, dtype=torch.long, device=device
    )
    batch = make_batch(preprocessor, with_actions=True)

    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    images, img_masks = policy._preprocess_images(batch)
    tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
    actions = policy.prepare_action(batch)
    noise = policy.model.sample_noise(actions.shape, actions.device)
    time = policy.model.sample_time(actions.shape[0], actions.device)

    losses = policy.model.forward(images, img_masks, tokens, masks, actions, noise, time)
    assert (losses[:, :delay] == 0).all()
    assert (losses[:, delay:] != 0).all()


@heavy
def test_sampling_preserves_prefix():
    delay = 3
    policy, preprocessor = make_policy(rtc_max_delay=4)
    policy.eval()
    batch = make_batch(preprocessor, with_actions=False)
    prev_chunk = torch.randn(2, CHUNK_SIZE, ACTION_DIM)

    with torch.no_grad():
        noise = policy.model.sample_noise((2, CHUNK_SIZE, ACTION_DIM), "cpu")
        actions = policy.predict_action_chunk(
            batch, noise=noise.clone(), prev_chunk_left_over=prev_chunk, inference_delay=delay
        )
        actions_plain = policy.predict_action_chunk(batch, noise=noise.clone())

    assert actions.shape == (2, CHUNK_SIZE, ACTION_DIM)
    # Prefix positions are exactly the supplied prefix; the postfix is model output.
    assert torch.equal(actions[:, :delay], prev_chunk[:, :delay])
    assert not torch.allclose(actions[:, delay:], actions_plain[:, delay:], rtol=1e-3)


@heavy
def test_prefix_without_rtc_raises():
    policy, preprocessor = make_policy(rtc_max_delay=0)
    policy.eval()
    batch = make_batch(preprocessor, with_actions=False)
    with pytest.raises(ValueError, match="neither"):
        policy.predict_action_chunk(
            batch,
            prev_chunk_left_over=torch.randn(2, CHUNK_SIZE, ACTION_DIM),
            inference_delay=3,
        )
