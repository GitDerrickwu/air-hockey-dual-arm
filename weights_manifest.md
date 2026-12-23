# 权重清单与获取方式

## 一、随仓库提供的轻量权重（`weights/`）

| 文件 | 大小 | 说明 |
|---|---|---|
| `distill_rl3_yaw1.pt` | 2.4 MB | **最佳蒸馏小模型**（768 宽 2 层 MLP + tanh，`yaw_w=1.0`，200 球 returns 6.29） |
| `distill_rl3_sm02.pt` | 2.4 MB | 消融：`smooth=0.02`（6.205） |
| `distill_rl3_h768_long.pt` | 2.4 MB | 消融：长训练（5.900） |
| `distill_v4.pt` | 287 KB | 早期 v4 蒸馏（5.725） |
| `cap_768.pt` | 2.4 MB | 容量扫描 / ES 相关权重 |
| `lin3.npz` | 27 KB | ES 线性策略 21 个 θ 参数 |

## 二、不含在仓库内的大模型权重（需从服务器拉取）

π0.5 / FastWAM 权重单文件达 2.7–12 GB，超出 GitHub 单文件 100 MB 上限，因此不入库。如需复现 VLA 路线，请从训练服务器按下列路径拉取（`<USER>` 为服务器用户名），或加载对应底座后套用 `code/03_vla_pi05_fastwam/` 中的训练/配置补丁。

| 路线 | 服务器路径 | 体量 | 单文件最大 |
|---|---|---|---|
| π0.5 LoRA（主） | `/data1/<USER>/openpi_ckpts/pi05_airhockey_lora/` | 54 GB | 2.7 GB |
| π0.5 DAgger v3 | `/data1/<USER>/openpi_ckpts/pi05_airhockey_dagger_v3/` | 36 GB | — |
| π0.5 单臂 top | `/data1/<USER>/openpi_ckpts/pi05_airhockey_top/` | 9.0 GB | — |
| π0.5 ckpt 备份 | `/data1/<USER>/ckpts_saved/ah_v1_5999/` 等 | 8.9 GB/份 | — |
| π0.5 底座 | `/data1/<USER>/ckpts/pi05_base/` | 12 GB | — |
| FastWAM | `/data/<USER>/fw_runs/single_1209_1146/checkpoints/weights/` | 12 GB/份 | 12 GB (`step_002200.pt`) |
| 基础模型 | `/data/<USER>/models/` | 105 GB | — |

### 拉取示例

```bash
# 从服务器打包拉取单份 ckpt（示例：π0.5 5999 步）
ssh <SERVER> 'tar czf /data1/<USER>/pi05_5999.tar.gz -C /data1/<USER>/openpi_ckpts/pi05_airhockey_lora/ah_v1/5999 .'
scp <SERVER>:/data1/<USER>/pi05_5999.tar.gz ./
tar xzf pi05_5999.tar.gz
```

> 提示：服务器 `/tmp` 空间不足，打包请落在 `/data1/<USER>/`；Windows 端 `scp` 不展开远端通配符，需先在远端打包为单文件再传输。
