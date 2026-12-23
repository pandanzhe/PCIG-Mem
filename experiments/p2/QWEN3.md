# P2.3 服务器操作指南

## 首次部署

仓库仅提供训练及评测代码。数据持有人在 experiments/p2 下执行 python data_sync.py pack 生成仅含锁定输入的 ZIP，通过 SSH 或服务器文件管理器直接传至服务器。数据包不加密，不要发布到 GitHub。下例假设文件位于 /mnt/data，按实际路径调整。

```bash
git clone https://github.com/pandanzhe/PCIG-Mem.git
cd PCIG-Mem
unzip -n /mnt/data/pcig-data-0f1e2c7eecbb.zip
```

使用 Python 3.11。RTX 5090 建议采用支持 Blackwell 的 PyTorch 环境。若已有支持该卡的 CUDA PyTorch 且下方矩阵运算成功，可以沿用。全新环境可执行以下命令，驱动需支持对应 CUDA 运行时。

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
```

在仓库根目录继续执行。

```bash
python -c "import torch as t; print(t.__version__,t.version.cuda,t.cuda.get_device_name(),t.cuda.get_device_capability()); x=t.ones(64,64,device='cuda',dtype=t.bfloat16,requires_grad=True); (x@x).sum().backward(); t.cuda.synchronize()"
cd experiments/p2
python -m pip install -r ../requirements.txt
python -m pip check
python data_sync.py install
python data_sync.py check
python ready.py
python wording.py
python test_runtime.py
python probe.py
```

也可用 python data_sync.py install --folder /mnt/data/transfer_data。安装前校验全部 SHA-256，不覆盖内容不同的文件。仅更新代码且数据锁不变时，拉取代码后执行 check 即可。锁变化时在新工作目录安装匹配数据。不要在任务运行期间切换代码。

## 先检查，再小跑

示例选用 Qwen3-4B-Instruct-2507。原版 Qwen3-4B 和 Qwen2.5-Instruct 也可指定各自路径。使用完整本地 Hugging Face 目录，训练需 safetensors。Qwen3 关闭思考，允许空思考块。A、B、C 必须是互异的单 token，且接在助手前缀后编码不变。

```bash
MODEL=/mnt/models/Qwen3-4B-Instruct-2507
python run.py preflight "$MODEL"
python run.py compare "$MODEL" --literature --low-vram --gpus 0 --plan
python run.py smoke "$MODEL" --literature --low-vram --gpus 0
```

preflight 只需配置和分词器。检查两套训练语料、验证、测试与语言挑战的台账、全历史和检索输入，使用参考状态统计长度，不做预测或评分。运行时逐批检查实际写入形成的输入。默认上限 768，超限报错，禁止截断。需要提高时在后续命令统一指定 --max-tokens 并复查显存。--plan 只统计待执行任务，缺少权重时可用虚拟路径。

当前单卡用 --gpus 0。切换双 4090 后将命令改为 --gpus 0,1，两卡各自装载完整模型。建议用独立 --root 区分不同硬件下的耗时。编号相对 CUDA_VISIBLE_DEVICES。依赖 SFT 的方法等同种子 SFT 完成。--low-vram 固定训练批量 2，推断每批 1，训练开启梯度检查点。该设置会改变每轮更新次数，对比组统一使用。检查 steps.jsonl 和 metrics.json 的 peak_GiB、peak_reserved_GiB、max_input_tokens 及更新次数。若显存不足或偏好全平局，先排查日志，保留失败目录，用新 --root 重跑。

## 正式训练和验证

小跑通过后先执行单种子，再决定是否扩到 17 27 37。措辞对照和文献对照共用扩充版 SFT。

```bash
python run.py compare "$MODEL" --wording --low-vram --gpus 0 --seeds 17
python run.py compare "$MODEL" --literature --low-vram --gpus 0 --seeds 17
python report.py --model "$MODEL"
```

结果按 仓库根目录下的 results/模型目录名-指纹/种子/方法 分开。smoke 位于种子下的独立子目录。训练前会读取权重计算指纹，建议使用本地 SSD。变更批量、代码或实验设置时改用独立 --root，汇总时把同一目录作为 report.py 的位置参数。锁定配置后将 compare 改成 test 并给 report.py 加 --test，保持相同参数。测试仅加载已完成的适配器。

## 日志与结果

统一从 run.py 启动。下列目录以仓库根目录为基准，模型指纹、种子和方法自动写入路径。无需手动创建。计划检查不会创建训练结果。

```text
results/<模型名-指纹>/
  summary.csv            验证集汇总，运行 report.py 后生成
  paired.json            验证集按日配对差
  test_summary.csv       最终测试汇总，加 --test 生成
  test_paired.json       最终测试按日配对差
  17/
    smoke/               小规模检查，内部结构与正式实验相同
    logs/                每个任务独立输出 方法-UTC时间.log
    sft/                 示例训练方法，其他分支各自独立
      config.json        参数、模型指纹、GPU、数据和代码版本
      selection.json     训练轨迹索引与更新位置
      steps.jsonl        训练更新、损失、梯度、Token 与显存
      adapter/           LoRA 权重
      predictions.json   常规预测
      metrics.json       评测指标及资源统计，成功后才写入
    test_sft/            最终评测，不重复保存权重
```

日志首行记录命令、启动时间和可见 GPU，中间合并标准输出和报错，末行记录结束时间、耗时与退出码。强制中断可能没有末行。中断后先查看日志和 metrics.json，保留原目录，必要时改用新的 --root。日志可能包含服务器路径，不要公开提交。

无需模型权重的复核可执行 python review.py。它会在项目临时目录模拟成功和失败的子进程，检查日志、实验数量和报表。部署前可使用 ruff check 和 ruff format --check 检查仓库跟踪的 Python 文件。
