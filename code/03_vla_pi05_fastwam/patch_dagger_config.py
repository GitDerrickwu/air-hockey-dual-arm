#!/usr/bin/env python3
"""Append a pi05_airhockey_dagger TrainConfig to openpi config.py.

Hot-starts from the saved ah_v1 5000-step LoRA checkpoint and fine-tunes on the
DAgger (expert-correction) episodes appended to the same dataset.
"""
import pathlib
import sys

CFG = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/data1/<USER>/openpi/src/openpi/training/config.py")
text = CFG.read_text()

name = "pi05_airhockey_dagger"
if f'name="{name}"' in text:
    print("[skip] config already present")
    sys.exit(0)

block = '''
        TrainConfig(
            name="pi05_airhockey_dagger",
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
                "/data1/<USER>/ckpts_saved/ah_v1_5000/params"),
            assets_base_dir="/data1/<USER>/openpi_assets",
            checkpoint_base_dir="/data1/<USER>/openpi_ckpts",
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=100,
                peak_lr=1e-5,
                decay_steps=2_000,
                decay_lr=1e-6,
            ),
            optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
            batch_size=64,
            num_train_steps=2_000,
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

marker = """        TrainConfig(
            name="pi05_airhockey_full","""
assert marker in text, "marker not found"
text = text.replace(marker, block + marker, 1)
CFG.write_text(text)
print("[ok] appended", name)
