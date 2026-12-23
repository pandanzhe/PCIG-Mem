# PCIG-Mem

P2.3 训练与评测代码。使用 Bash 从项目入口运行，Python 模块使用绝对导入。数据、模型和结果均留在本地。

| 目录 | 用途 |
| --- | --- |
| `bin/` | 数据、检查、调度和汇总的 Shell 入口 |
| `config/` | 运行参数 experiment.env 和 Python 依赖 requirements.txt |
| `manifests/` | 冻结输入 SHA-256 清单 data.lock.json |
| `scr/` | run.py 调度、task.py 任务定义、paths.py 路径管理 |
| `scr/inputs/` | 数据安装、采样与语言校验 |
| `scr/runtime/` | 模型指纹、分词、显存和动作评分 |
| `scr/training/` | 监督微调、强化学习和文献基线 |
| `scr/evaluation/` | 指标、压力测试、报表 |
| `scr/checks/` | 单元测试、无权重回归和梯度核验 |
| `data/` | 原始 ZIP、解压副本 `data/transfer_data/` 与实验输入 `data/inputs/` |
| `models/` | 默认模型位置，可通过 MODEL 指向已有目录 |
| `results/` | 检查记录、调度日志、各模型结果和适配器 |

## 先核验

首次安装请阅读[部署说明](docs/QWEN3.md)。已有 17 份冻结输入时无需重复解压。下列命令不加载权重，不训练模型。

```bash
bin/data.sh check
bin/check.sh basic
bin/run.sh plan --literature
SEEDS="17 27 37" bin/run.sh plan
```

## 开始实验

环境与权重准备好后逐步执行。默认单卡、种子 17、低显存模式。计划模式只统计待执行任务。正式实验前请确认资源预算。

```bash
export MODEL="$PWD/models/Qwen3-4B-Instruct-2507"
bin/run.sh preflight
bin/run.sh smoke --literature
bin/run.sh compare --wording
bin/run.sh compare --literature
bin/report.sh
```

通过环境变量覆盖 [config/experiment.env](config/experiment.env)。低显存模式固定训练批量 2。双卡并行用 GPUS=0,1，三种子用 SEEDS="17 27 37"。可指定 RESULT_ROOT 将不同硬件的结果分别保存，汇总时沿用相同设置。路径相对于仓库根目录解析。

仅在锁定配置后执行 `bin/run.sh test`，使用与训练一致的分组及种子，再用 `bin/report.sh --test` 汇总。不要把演练结果用于正式分析。模块路径变动会改变代码指纹，旧版检查点不自动混用。
