#!/usr/bin/env python3
"""Insert the `pi05_airhockey_top` config: bird's-eye duel data, trained FROM the
pi0.5 base checkpoint (not from the old 5999 single-arm weights)."""
import sys

CFG = "/data1/<USER>/openpi/src/openpi/training/config.py"
NAME = "pi05_airhockey_top"

BLOCK = '''        TrainConfig(
            name="pi05_airhockey_top",
            model=pi0_config.Pi0Config(
                **_AIRHOCKEY_BASE_KWARGS,
                paligemma_variant="gemma_2b_lora",
                action_expert_variant="gemma_300m_lora",
            ),
            data=AirHockeyDataConfig(
                repo_id="airhockey_top",
                base_config=DataConfig(prompt_from_task=False, prev_frame_key="observation.images.cam_high"),
            ),
            # from-scratch fine-tune: the pi0.5 base weights, nothing from the
            # old oblique single-arm lineage
            weight_loader=weight_loaders.CheckpointWeightLoader("/data1/<USER>/ckpts/pi05_base/params"),
            assets_base_dir="/data1/<USER>/openpi_assets",
            checkpoint_base_dir="/data1/<USER>/openpi_ckpts",
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=200,
                peak_lr=5e-5,
                decay_steps=3_000,
                decay_lr=5e-6,
            ),
            optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
            batch_size=64,
            num_train_steps=2_500,
            num_workers=10,
            log_interval=25,
            save_interval=250,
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


def main():
    src = open(CFG, encoding="utf-8").read()
    if NAME in src:
        print("already present, nothing to do")
        return 0
    anchor = '        TrainConfig(\n            name="pi05_airhockey_dagger",'
    if anchor not in src:
        print("anchor missing -- config.py changed?")
        return 1
    src = src.replace(anchor, BLOCK + anchor, 1)
    open(CFG, "w", encoding="utf-8").write(src)
    print("inserted", NAME)
    return 0


if __name__ == "__main__":
    sys.exit(main())
