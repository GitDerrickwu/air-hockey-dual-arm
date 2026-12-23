# AUBO-i5H 双臂气垫冰球（Air Hockey Duel）

基于 **RoboTwin + SAPIEN 3.0.0b1 + mplib 0.2.1** 的双臂机器人气垫冰球对打项目。
在解析规则老师（MPC 控制器）基础上，系统探索了 **BC / 最大熵 RL / 进化策略 / 蒸馏小模型 / π0.5 LoRA / FastWAM(MoT)** 等多条技术路线，并给出统一评测口径下的可复现代码、最佳轻量权重与结论。

<p align="center">
  <b>平台</b>：AUBO-i5H 双臂 &nbsp;|&nbsp; <b>仿真</b>：RoboTwin / SAPIEN &nbsp;|&nbsp; <b>控制频率</b>：250 Hz &nbsp;|&nbsp; <b>评测</b>：200 球统一口径
</p>

---

## 1. 任务与核心难点

气垫冰球对打是**高精度接触、强时序、强对抗**的具身控制任务：槌子（16 边形圆盘）必须以正确的法线角与速度击中冰球使其越过球门线。关键物理机理：

- 接触律 `v_out = v_in + κ·(v_m·n − v_in·n)·n`，实测 `κ = 1.215 ± 0.012`；
- 16 边形 facet 法线间隔 `22.5°`，不对齐时法线误差可达 `±11.3°`；
- 球门在 1.575 m 处的角度容差约 `4°`，反推接触法线须 `< 1.8°`；
- 25/50 Hz CLIK 在接触瞬间有 6–10 mm 横向偏差（4–8° 法线误差），因此必须**一次 IK 直接成 250 Hz 轨迹**；
- 台面摩擦极小、墙反射每弹一次只剩约 40% 速度，多次反弹等价于慢球漂移。

## 2. 方法路线与结果

| 路线 | 核心思想 | 关键结果 |
|---|---|---|
| **规则老师 / MPC 解析控制器** | 由接触律与几何反解拦截点、法线角、拍速，一次 IK 到 250 Hz | 专家 30/30（天花板 1.0）；双臂 v9 自动挡球 + 死球重发 |
| **BC（行为克隆）** | `MLP 10→256→256→3` 拟合老师动作，Adam 1e-3 / wd 1e-5 / batch 4096 / MSE | 200 球回合数 3.48 ≈ 老师 3.13 |
| **SAC（最大熵 RL）** | 最大熵目标 `r + α·H(π)`，实际锁死 `α=0.05`、OU 噪声 σ≈0.15 | 最大熵与高精度接触冲突，4 次全败 |
| **ES 改老师** | 3 根杠杆写成 21 个 θ 的线性策略，`z=F(s)·θ`，`α=0.10, σ=0.20, pop=16, 24 代` | 进化策略优化老师参数（clip 替代 tanh 防饱和） |
| **蒸馏小模型（本仓库提供最佳权重）** | 768 宽 2 层 MLP + tanh，2.4 MB / 0.1 ms，`yaw_w=1.0` 为最大单项增益 | 200 球 returns **6.29**（最佳版），见 `weights/distill_rl3_yaw1.pt` |
| **π0.5 LoRA（VLA）** | gemma_2b 视觉语言主干 + 300m 动作专家，LoRA r16/r32，peak lr 5e-5 cosine，batch 64，6000 步 | 单臂 contact 16/16（配合执行层横向补偿） |
| **FastWAM / MoT** | Wan2.2 video DiT（5B 冻结）+ ActionDiT（1B 可训），双专家经注意力互通，lr 1e-4 cosine | 扩散动作生成探索 |

### 蒸馏小模型 200 球评测对比（returns 越高越好）

| 权重 | 关键设置 | returns |
|---|---|---|
| **`distill_rl3_yaw1.pt`** | yaw_w=1.0 | **6.29**（最佳） |
| `distill_rl3_sm02.pt` | smooth=0.02 | 6.205 |
| `distill_rl3_h768_long.pt` | 长训练 | 5.900 |
| `distill_v4.pt` | 早期 v4 | 5.725 |
| 规则老师 fanbase | 基线 | 3.43 |

评测 JSON 见 `results/`。

## 3. 仓库结构

```
air-hockey-dual-arm/
├── README.md                       # 本文件
├── weights_manifest.md             # 权重说明与大模型权重获取方式
├── weights/                        # 轻量权重（可直接加载，均可入库）
│   ├── distill_rl3_yaw1.pt         # 2.4 MB，最佳蒸馏小模型（6.29 returns）
│   ├── distill_rl3_sm02.pt         # 2.4 MB，smooth=0.02 消融
│   ├── distill_rl3_h768_long.pt    # 2.4 MB，长训练消融
│   ├── distill_v4.pt               # 287 KB，早期 v4
│   ├── cap_768.pt                  # 2.4 MB，ES / 容量扫描权重
│   └── lin3.npz                    # 27 KB，ES 线性策略 21 个 θ
├── code/
│   ├── 01_controllers/             # 规则老师、MPC 解析控制器、rally_env
│   ├── 02_rl_distill_bc/           # SAC、ES 改老师、蒸馏、BC、参数扫描
│   ├── 03_vla_pi05_fastwam/        # π0.5 LoRA / FastWAM 训练、patch、启动脚本
│   ├── 04_eval_diagnostics/        # 评测口径、物理/法线/时序诊断
│   ├── 05_data_collection/         # 采数、DAgger、相机标定、转 lerobot
│   └── 06_misc/                    # 仿真环境辅助（含 sapien_patch.py）
└── results/
    ├── 各模型训练超参数_服务器实录.md  # 服务器源码核查的超参
    ├── rl_teacher_summary.json
    └── *_200.json                  # 200 球评测原始结果
```

> **说明**：π0.5 / FastWAM 的 GB 级大模型权重超出 GitHub 单文件 100 MB 上限，不随仓库分发；获取方式见 [`weights_manifest.md`](weights_manifest.md)。本仓库随附的 `weights/` 为可独立运行的轻量权重，其中 `distill_rl3_yaw1.pt` 是最终最佳小模型。

## 4. 评测口径

为保证各方法可比，统一采用：

- **200 球**，种子 `73000–73199`，`mode=both`，250 Hz；
- 每局 `≤25` 回合、16 s 时限，多卡分片并行；
- 主指标为**回合数（returns）**，因为进球稀疏，回合数更能反映对抗持续性。

## 5. 环境依赖与运行

- `robotwin` 仿真环境（含 `sapien 3.0.0b1`、`mplib 0.2.1`）；
- 官方任务包 `DuelFull/AUBO_i5H_AirHockey`；
- VLA 路线另需 `openpi`（π0.5 LoRA）与 `FastWAM` 环境（DeepSpeed ZeRO-1 / bf16）。

**路径说明**：服务器脚本中形如 `/data1/<USER>/`、`/data/<USER>/` 的绝对路径已将个人用户名脱敏为 `<USER>`，运行时请替换为你自己的路径，或设置脚本支持的 `AH_ROOT` / `AH_PKG` / `ROOT` 等环境变量。

**工程注意**：进入仿真前须先 `import sapien_patch`（见 `code/06_misc/sapien_patch.py`）；约 4% 种子存在物理/规划不稳定（toppra `FailUncontrollable`），需更换种子。

```bash
# 评测最佳蒸馏小模型（在 robotwin 环境下）
python code/02_rl_distill_bc/eval_abs.py --ckpt weights/distill_rl3_yaw1.pt
```

更详细的输入输出设计、各模型超参与设置理由见 `results/各模型训练超参数_服务器实录.md`。

## 6. 团队成员

- **吴谨轩**：规则老师参数化、RL-ES 改老师、蒸馏与评测；
- **杨昕宜**：π0.5 LoRA、执行层横向补偿、DAgger；
- **马佳睿**：仿真与数据、MPC 规则控制器与参数扫描；
- **沈航**：BC / SAC、FastWAM 四版、诊断脚本与录像。

---

*所有实验数字均为实测，未做修饰；评测口径统一说明见第 4 节。*
