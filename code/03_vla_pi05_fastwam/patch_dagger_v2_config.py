#!/usr/bin/env python3
"""Append pi05_airhockey_dagger_v2 TrainConfig after the v1 dagger config.

v2 differences: weight init from 5999 (the actual deployed student), and a
longer 3000-step schedule since episodes are ~3x longer (full trajectory).
"""
from pathlib import Path

CFG = Path("/data1/<USER>/openpi/src/openpi/training/config.py")
text = CFG.read_text(encoding="utf-8")

if "name=\"pi05_airhockey_dagger_v2\"" in text or "name='pi05_airhockey_dagger_v2'" in text:
    print("v2 config already present, skip")
    raise SystemExit(0)

marker = '            name="pi05_airhockey_dagger",'
idx = text.find(marker)
if idx < 0:
    raise SystemExit("marker not found")
# find the end of this TrainConfig block: the next '        TrainConfig(' after idx
end = text.find("        TrainConfig(", idx + len(marker))
if end < 0:
    raise SystemExit("next TrainConfig not found")

v2 = '''        TrainConfig(
            name="pi05_airhockey_dagger_v2",
            model=pi0_config.Pi0Config(
                **_AIRHOCKEY_BASE_KWARGS,
                paligemma_variant="gemma_2b_lora",
                action_expert_variant="gemma_300m_lora",
            ),
            data=AirHockeyDataConfig(
                repo_id=AIRHOCKEY_REPO_ID,
                base_config=DataConfig(prompt_from_task=False, prev_frame_key="observation.images.cam_high"),
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(
                "/data1/<USER>/ckpts_saved/ah_v1_5999/params"),
            assets_base_dir="/data1/<USER>/openpi_assets",
            checkpoint_base_dir="/data1/<USER>/openpi_ckpts",
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=100,
                peak_lr=1e-5,
                decay_steps=2_500,
                decay_lr=1e-6,
            ),
            optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
            batch_size=64,
            num_train_steps=2_500,
            num_workers=10,
            log_interval=25,
            save_interval=500,
            keep_period=500,
            fsdp_devices=1,
            ema_decay=None,
            freeze_filter=pi0_config.Pi0Config(
                **_AIRHOCKEY_BASE_KWARGS,
                paligemma_variant="gemma_2b_lora",
                action_expert_variant="gemma_300m_lora",
            ).get_freeze_filter(),
            wandb_enabled=False,
        ),
'''

text = text[:end] + v2 + text[end:]
CFG.write_text(text, encoding="utf-8")
print("inserted dagger_v2 config at offset", end)
