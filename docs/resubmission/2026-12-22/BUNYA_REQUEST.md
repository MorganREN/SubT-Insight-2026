# Bunya 资源核对与申请草稿

2026-12-22 · D1 产物 · **尚未提交任何作业**。曾尝试一次只读登录，因需 Okta 确认而未成功。登录须由作者本人完成。

## 1　请作者登录后执行（全部只读）

```bash
ssh <UQ 用户名>@bunya.rcc.uq.edu.au
groups | tr ' ' '\n' | grep '^a_'                    # 可用账户，本仓库 jobs/train.slurm 写的是 a_civil_eng
sacctmgr -n show assoc user=$USER format=Account%20,QOS%40,GrpTRES%30,MaxJobs
sshare -U -u $USER                                   # RawUsage/60 = 已用 BillingMinutes
rquota                                               # /home 与 /scratch 配额
sinfo -p gpu_cuda -o "%P %.6D %.6t %60G"             # 当前空闲与卡型
squeue -p gpu_cuda -t PD -h | wc -l                  # 排队作业数
squeue --me -o "%12i %6q %.8P %.12j %.2t %.20b %16R %S"
sacct -u $USER -S 2026-04-01 -X --format=JobID,JobName%28,Account,AllocTRES%60,Elapsed,State | grep -i subt
```

最后一条用于把历史作业号与四月训练日志对应起来。把输出贴回对话即可，去掉不想保留的行。

## 2　公开文档中的约束

来源 [Bunya User Guide](https://github.com/UQ-RCC/hpc-docs/blob/main/guides/Bunya-User-Guide.md) 与 [FairShare](https://github.com/UQ-RCC/hpc-docs/blob/main/guides/FairShare.md)，2026-12-22 读取。该仓库注明文档已迁往 docs.hpc.rcc.uq.edu.au，以登录后实际显示为准。

| 项 | 值 | 对本计划的影响 |
|---|---|---|
| 分区与 QoS | `gpu_cuda`，`--qos=gpu` | 单作业最长 1 周，每人最多 4 个作业同时运行、4 张 GPU。计划自限 2 个并发。 |
| 短作业 QoS | `--qos=short`，最长 12 小时，同时 2 个 | 优先级 20，高于 `gpu` 的 10。单次训练若稳定低于 10 小时，可考虑使用。 |
| 指定卡型 | `--gres=gpu:h100:1`、`gpu:a100:1`、`gpu:l40s:1` | 旧作业多写 `gpu:1`，结果落到不同的卡上。新作业必须写明卡型。 |
| 计费倍率 | H100 100，A100 50，L40S 42 | FairShare 上限为每人 1,500 万 BillingMinutes。220 GPU·h 全用 H100 约 132 万，低于上限。 |

## 3　历史耗时按卡型重列

取自各目录 `training_history.csv` 的 `epoch_time_sec` 合计，仅含训练与每 5 轮验证，不含装载、推理和重启损失。每轮 460 步，batch 32。

| 历史运行 | 日志中的 GPU | 宽度 | 第 2–3 阶段每轮 | 合计 |
|---|---|---:|---:|---:|
| SegDINO small | L40S | 32 | 约 205 s | 5.1 h |
| MDS Full small | H100 | 32 | 约 242 s | 6.0 h |
| 去 CMIM small | A100 80 GB | 32 | 约 312 s | 7.7 h |
| 去路由监督 small | 先 A100 MIG 2g，后 H100 | 32 | 约 243 s | 6.1 h（日志跨度 9.8 h） |

**四组跑在不同的卡上，不能据此比较模型速度。** 计划第 5 节引用的 5.4–9.8 h 主要反映卡型差异。新实验建议全部固定为同一卡型。

## 4　申请内容（待 G1 冻结协议后填写最终值）

- 账户 `________`，分区 `gpu_cuda`，QoS `gpu`，卡型 `________`（建议 H100 或 A100，全部组一致）。
- 每作业 1 GPU、8 CPU、48 GB 内存、单次时限 12 h，最多 2 个并发。
- 试跑 ≤2 GPU·h。完整档上限 220 GPU·h，缩减档上限 160 GPU·h，两档不叠加。
- D2 候选划分的训练切片为 10,321 张，每轮 323 步，H100 上 MDS Full 折算约 4.2 h/次。总次数取决于评估设计，见 [D2_PROTOCOL.md](D2_PROTOCOL.md) 第 4 节。G2 试跑后按实测更新。
