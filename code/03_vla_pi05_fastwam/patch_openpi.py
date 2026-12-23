#!/usr/bin/env python3
"""Patch openpi for the air hockey task.

1. DataConfig gains ``prev_frame_key`` (query a history frame alongside the current one).
2. ``create_torch_dataset`` requests [-1/fps, 0.0] for that key.
3. Appends AirHockeyDataConfig + pi05_airhockey_lora / pi05_airhockey_full to config.py.
"""
import pathlib
import shutil
import sys

OPENPI = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/data1/<USER>/openpi")
CFG = OPENPI / "src/openpi/training/config.py"
LOADER = OPENPI / "src/openpi/training/data_loader.py"

for p in (CFG, LOADER):
    bak = p.with_suffix(p.suffix + ".bak_ah")
    if not bak.exists():
        shutil.copy2(p, bak)
        print(f"backup {bak}")


def patch(path: pathlib.Path, old: str, new: str, tag: str) -> None:
    text = path.read_text()
    if new in text:
        print(f"[skip] {tag} already applied")
        return
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"[fail] {tag}: found {n} matches, expected 1")
    path.write_text(text.replace(old, new))
    print(f"[ok] {tag}")


patch(
    CFG,
    """    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False
""",
    """    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False

    # If set, this dataset feature is also queried at t-1 and returned as a 2-frame stack.
    # Used for air hockey, where a single frame does not reveal the puck velocity.
    prev_frame_key: str | None = None
""",
    "DataConfig.prev_frame_key",
)

patch(
    LOADER,
    """    dataset = lerobot_dataset.LeRobotDataset(
        data_config.repo_id,
        delta_timestamps={
            key: [t / dataset_meta.fps for t in range(action_horizon)] for key in data_config.action_sequence_keys
        },
    )
""",
    """    delta_timestamps = {
        key: [t / dataset_meta.fps for t in range(action_horizon)] for key in data_config.action_sequence_keys
    }
    if data_config.prev_frame_key is not None:
        # [-1/fps, 0.0] -> the loader returns a (2, C, H, W) stack: [previous frame, current frame].
        delta_timestamps[data_config.prev_frame_key] = [-1.0 / dataset_meta.fps, 0.0]
    dataset = lerobot_dataset.LeRobotDataset(
        data_config.repo_id,
        delta_timestamps=delta_timestamps,
    )
""",
    "create_torch_dataset prev frame",
)

APPEND = '''

# ---------------------------------------------------------------------------
# Air hockey: single AUBO i5H arm (added for the pi0.5 replica)
# ---------------------------------------------------------------------------
import openpi.policies.airhockey_policy as airhockey_policy  # noqa: E402

AIRHOCKEY_REPO_ID = "airhockey"
AIRHOCKEY_PROMPT = "Intercept the incoming puck and shoot it into the opponent goal."


@dataclasses.dataclass(frozen=True)
class AirHockeyDataConfig(DataConfigFactory):
    """LeRobot dataset layout of the AUBO i5H air hockey demonstrations."""

    default_prompt: str = AIRHOCKEY_PROMPT
    use_prev_frame: bool = True

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "observation.images.cam_high",
                        "observation/wrist_image": "observation.images.cam_right_wrist",
                        "observation/state": "observation.state",
                        "actions": "action",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[
                airhockey_policy.AirHockeyInputs(
                    model_type=model_config.model_type,
                    use_prev_frame=self.use_prev_frame,
                )
            ],
            outputs=[airhockey_policy.AirHockeyOutputs()],
        )
        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=("action",),
        )


_AIRHOCKEY_BASE_KWARGS = dict(
    pi05=True,
    # pi0.5 base was trained with 32-dim actions; keep 32 and pad our 7 joints to it so the
    # pretrained action expert (input projection + output head) is preserved.
    action_dim=32,
    action_horizon=10,
    discrete_state_input=False,
)

_CONFIGS.extend(
    [
        TrainConfig(
            name="pi05_airhockey_lora",
            model=pi0_config.Pi0Config(
                **_AIRHOCKEY_BASE_KWARGS,
                paligemma_variant="gemma_2b_lora",
                action_expert_variant="gemma_300m_lora",
            ),
            data=AirHockeyDataConfig(
                repo_id=AIRHOCKEY_REPO_ID,
                base_config=DataConfig(prompt_from_task=False, prev_frame_key="observation.images.cam_high"),
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader("/data1/<USER>/ckpts/pi05_base/params"),
            assets_base_dir="/data1/<USER>/openpi_assets",
            checkpoint_base_dir="/data1/<USER>/openpi_ckpts",
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=500,
                peak_lr=5e-5,
                decay_steps=10_000,
                decay_lr=5e-6,
            ),
            optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
            batch_size=64,
            num_train_steps=6_000,
            num_workers=10,
            log_interval=25,
            save_interval=500,
            keep_period=1_000,
            fsdp_devices=1,
            ema_decay=None,
            freeze_filter=pi0_config.Pi0Config(
                **_AIRHOCKEY_BASE_KWARGS,
                paligemma_variant="gemma_2b_lora",
                action_expert_variant="gemma_300m_lora",
            ).get_freeze_filter(),
            wandb_enabled=False,
        ),
        TrainConfig(
            name="pi05_airhockey_full",
            model=pi0_config.Pi0Config(**_AIRHOCKEY_BASE_KWARGS),
            data=AirHockeyDataConfig(
                repo_id=AIRHOCKEY_REPO_ID,
                base_config=DataConfig(prompt_from_task=False, prev_frame_key="observation.images.cam_high"),
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader("/data1/<USER>/ckpts/pi05_base/params"),
            assets_base_dir="/data1/<USER>/openpi_assets",
            checkpoint_base_dir="/data1/<USER>/openpi_ckpts",
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=500,
                peak_lr=2.5e-5,
                decay_steps=10_000,
                decay_lr=2.5e-6,
            ),
            optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
            batch_size=32,
            num_train_steps=6_000,
            num_workers=10,
            log_interval=25,
            save_interval=500,
            keep_period=1_000,
            fsdp_devices=2,
            ema_decay=0.999,
            wandb_enabled=False,
        ),
    ]
)
_CONFIGS_DICT = {config.name: config for config in _CONFIGS}
'''

text = CFG.read_text()
if "pi05_airhockey_lora" in text:
    print("[skip] airhockey configs already appended")
else:
    CFG.write_text(text + APPEND)
    print("[ok] appended airhockey configs")

print("\n--- verify ---")
sub = __import__("subprocess").run(
    [sys.executable, "-c", "import ast,sys; ast.parse(open(sys.argv[1]).read()); print('config.py parses')", str(CFG)],
    capture_output=True, text=True,
)
print(sub.stdout.strip() or sub.stderr.strip())
sub = __import__("subprocess").run(
    [sys.executable, "-c", "import ast,sys; ast.parse(open(sys.argv[1]).read()); print('data_loader.py parses')", str(LOADER)],
    capture_output=True, text=True,
)
print(sub.stdout.strip() or sub.stderr.strip())
