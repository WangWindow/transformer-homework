# 课程作业｜从零实现并训练 Transformer 语言模型

给语言模型一个剧中人物的名字和冒号，它能否续写出像台词的文本？请用本包附带的 Tiny Shakespeare 原始文本，在笔记本 CPU 上从随机参数训练一个 decoder-only Transformer。你将亲手决定文本在哪里切分、每个位置可以看到哪些输入，以及每个预测如何对应监督标签。

**完成标准**：你的实现能无损编解码未见过的 Unicode 文本，通过公开测试，在独立验证集上报告训练前后的 loss，并从保存的权重重新生成样例。生成质量通过比较与分析评分。

## 起步

建议使用 64 位 Python 3.11 或 3.12。程序默认使用 2 个 CPU 线程；无需配置 CUDA、MPS、云服务或下载模型。语料和测试随包提供。首次安装 PyTorch 需要网络，之后的训练可离线进行。在解压目录运行：

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell 使用 .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v test_homework.BPE
```

如果已经安装 uv，也可以用 `uv run --with torch python -m unittest -v` 等价地运行各条 Python 命令。初次运行测试会定位到尚未实现的 TODO。按下面的顺序填写四个文件；函数签名、形状与边界情况在 docstring 中。允许使用 PyTorch 的张量运算、autograd、Embedding、Linear、LayerNorm、Dropout、GELU、交叉熵和 AdamW。BPE、采样管线、注意力、多头重排和残差块由你实现，直接调用 tiktoken、现成语言模型、Transformer/MultiheadAttention 或 fused attention 将跳过本次考查。

## A．Byte-level BPE（25 分）

在 `tokenizer.py` 实现 `merge_pair`、`ByteBPE.fit`、`encode`、`decode`。保留全部 256 个单字节，字节值即初始 ID。第 i 条规则从 0 编号，新 ID 为 256+i。预切分表达式已给出，分别保留连续空白、连续单词字符和单个标点；只允许在同一片内合并。训练时按出现次数统计；编码时执行已学规则，优先使用已匹配规则中最早学得的一条。重复片段可以聚合计数。解码时先拼回完整字节流，再解码 UTF-8。

用训练串 `bc bc ab` 和目标词表 257 调试：`bc` 出现两次，应最先合并。随后用包含换行、多个空格和“猫🙂”的字符串验证无损往返。说明为什么有效字符可能横跨几个 token。

## B．从原文到监督样本（20 分）

在 `data.py` 实现 `split_text`、`prepare_data`、`get_batch`。按原文顺序将约 90% 留作训练，其余留作验证。先切分原文；BPE 只在训练文本开头 32,768 个字符上拟合，以控制 CPU 成本。用同一张合并表编码两个完整分区，每个窗口全部来自调用者指定的分区。

从真实语料打印一个窗口的 `x[:8]` 和 `y[:8]`，标出第一项监督。若连续片段是 `[a,b,c,d]`，上下文长度为 3，则一个样本的输入是 `[a,b,c]`，标签是 `[b,c,d]`。注意“标签右移一个索引”和“注意力屏蔽未来”各自解决的问题。

## C．手写因果 Transformer（35 分）

在 `model.py` 实现 `causal_attention(q,k,v)`、`MultiHeadAttention`、`Block`、`TransformerLM` 的初始化与前向。沿以下张量路径检查你的实现：

1. 输入 ID 为 `[B,T]`。叠加词嵌入和可学习绝对位置嵌入，得到 `[B,T,C]`。
2. 每个头的 Q/K/V 都是 `[B,H,T,D]`，其中 `D=C/H`。缩放点积得到 `[B,H,T,T]`。屏蔽列索引大于行索引的位置，再沿键维归一化，计算值向量的加权和。
3. 拼接多头并投影。每个块包含两个 pre-LN 残差子层。在每个子层的输出上施加 dropout，再与残差相加；推理时切换到 eval 模式。第二个子层是逐位置的 `C → 4C → C` 前馈网络。最后一层归一化后映射到词表，返回 `[B,T,V]` 原始 logits。
4. 做一次因果性检查。构造两个前两项相同、后两项不同的输入；比较模型前两个位置的完整 logits。说明若测试失败，应优先检查哪一维和哪一侧掩码。

## D．训练、生成与分析（20 分）

在 `engine.py` 实现 `lm_loss`、`train_step` 和 `generate`。训练模式下将 logits 与已移位标签逐位置配对，求平均负对数似然，完成一次优化。生成时只读最后一个位置的 logits，把新 token 接回前缀；超过上下文长度时裁剪输入。温度 0 取最大项，正温度按缩放后的概率采样。

```bash
python -m unittest -v
python train.py --steps 5 --out smoke
python train.py --out run
python sample.py --checkpoint run/model.pt --temperature 0 --tokens 100
python sample.py --checkpoint run/model.pt --temperature 0.7 --tokens 100
```

默认使用 2 个 CPU 线程、词表 768、上下文 96、宽度 128、4 头、4 层、批量 8。AdamW 的峰值学习率为 0.002，在 25,000 步内按余弦降至 0.0002；权重衰减为 0.01，梯度范数上限为 1。两条残差支路使用 0.15 dropout。每步 768 个预测位置，共 19,200,000 个。Apple M5 Pro 从启动进程到保存并生成样例实测 8 分 29 秒（同机同期另有一组两线程训练），其他机器可先用 500 步测本机速度。

每 100 步及最后一步在固定的 8 个训练批次和 8 个验证批次上评估。所有评估记录在 `metrics.csv`，`lr` 是本步更新使用的学习率。`model.pt` 保存更新后验证损失最低的权重，文件中的 `step` 标明选中的步数。`sample.txt` 使用该权重生成。 运行两种温度时分别保存输出。生成默认使用带换行的角色名 `ROMEO:\n`，对比温度 0 和 0.7 时可以固定种子；比较不同人物时可同时更换种子并观察多份样例。

## 提交

提交四个实现文件、`run/metrics.csv`、两种温度下的生成样例和一份 1–2 页实验记录。记录 CPU、线程数、种子和耗时，画出 train/val loss，列出初末值及均匀分布基线 ln(V)。用实际片段解释一次 BPE 合并、一次标签移位和一次因果性检查。最后用两段生成结果讨论温度如何影响重复与连贯性。评分关注实现、实验是否可复现以及解释是否有数据支持。
