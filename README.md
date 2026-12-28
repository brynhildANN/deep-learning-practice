# deep-learning-practice

基于 PyTorch 实现的深度学习实验，对应李宏毅 2023 年机器学习课程的 HW4 和 HW5：

- **HW4：说话人识别**。使用 Self-Attention、Transformer Encoder 和简化的 Conformer，根据 Mel 频谱识别说话人。
- **HW5：英译繁体中文**。实现双向 GRU 和编码器—解码器 Transformer，并比较贪心解码与束搜索。

本仓库仅包含实验代码、运行说明和依赖配置。数据集、模型权重、训练日志和可视化结果需在本地生成或另行准备。

## 目录结构

```text
deep-learning-practice/
├── HW4/
│   ├── attention.py       # Self-Attention 矩阵计算示例
│   ├── fetch.py           # 分段下载、校验和解包语音数据
│   ├── inspect_data.py    # 数据统计
│   ├── dataset.py         # 数据划分、裁剪、填充和掩码
│   ├── model.py           # Transformer Encoder 说话人分类模型
│   ├── conformer.py       # 简化的 Conformer 模块
│   ├── train.py           # 训练与保存最佳权重
│   ├── inference.py       # 中心窗口推理
│   ├── multicrop.py       # 整段语音的多窗口推理
│   ├── run.sh             # HW4 完整实验流程
│   └── HW4.ipynb          # 实验 Notebook
├── HW5/
│   ├── preprocess.py      # 语料清洗、去重、划分和分词
│   ├── model.py           # GRU 与 Transformer 翻译模型
│   ├── train.py           # 训练、验证和解码
│   ├── inference.py       # 不同束宽的推理
│   ├── verify.py          # 数据划分与评价指标复核
│   ├── official.py        # 官方测试集翻译
│   ├── expand.sh          # 扩大训练数据的实验
│   └── HW5.ipynb          # 实验 Notebook
├── expanded/HW5/          # 扩大数据实验使用的代码
├── plots.py               # 生成训练曲线和注意力图
├── finish5.sh             # 扩大翻译实验的复核与官方测试集推理
└── requirements.txt
```

仓库中的 Notebook 不包含运行输出。

## 环境配置

训练脚本需要 NVIDIA GPU。原实验环境为 Linux、Python 3.12.3 和 PyTorch 2.8.0+cu128。如果当前环境没有 PyTorch，请先安装与机器兼容的 CUDA 版本。

以下命令默认在项目根目录使用 Bash 执行：

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --prefix "$VIRTUAL_ENV" --name mlhw
mkdir -p figures
```

重新训练会覆盖已有的权重和日志，建议在新的项目副本中运行。

## HW4：说话人识别

数据来自[课程语音数据](https://github.com/googly-mingto/ML2023HW4/releases/tag/data)。可以运行 `python HW4/fetch.py` 分段下载、校验并解包，也可以使用下面的整卷方式下载。两种方式任选一种。

```bash
mkdir -p HW4/data
for i in aa ab ac ad; do
  curl -fL -C - "https://github.com/googly-mingto/ML2023HW4/releases/download/data/Dataset.tar.gz.part$i" -o "HW4/data/$i"
done
cat HW4/data/{aa,ab,ac,ad} | sha256sum
# 合并后的 SHA256 应为 c2c5b6ad1191c5fc31e56cfb550c5c8d3fc5a5f8163569b6e688fa5b12254eab
cat HW4/data/{aa,ab,ac,ad} | tar xzf - -C HW4

python HW4/attention.py
bash HW4/run.sh
```

`HW4/run.sh` 依次执行数据统计、24 类小规模测试、600 类 A–G 训练、最佳模型推理、绘图和多窗口推理。

| 组别 | 模型设置 |
|---|---|
| A | 单层 Transformer Encoder，2 个注意力头，均值池化 |
| B | 三层 Transformer Encoder，其余同 A |
| C | 在 B 的基础上改为 4 个注意力头 |
| D | 在 B 的基础上加入正弦位置编码 |
| E | 在 B 的基础上改为学习加权池化 |
| F | 均值与标准差池化，配合新的分类头 |
| G | 在 F 的基础上使用简化的 Conformer |

常用的单独运行命令：

```bash
# 训练单组：类别数、每类样本上限、训练轮数、实验组别
python HW4/train.py 600 100000 24 A

# 使用指定模型进行中心窗口推理
python HW4/inference.py A

# 使用 HW4/best.txt 记录的最佳模型进行多窗口推理
python -u HW4/multicrop.py

# 低学习率四头模型对照
bash HW4/lr_check.sh
python HW4/lr_plot.py
```

验证集按说话人分层划分。训练时会将完整语音特征缓存到显存，需要较大的显存空间。

## HW5：机器翻译

数据来自课程发布的 [TED2020 数据集](https://github.com/figisiwirf/ml2023-hw5-dataset/releases/tag/v1.0.1)。文件虽然以 `.tgz` 结尾，实际是普通 tar 包。

```bash
base=https://github.com/figisiwirf/ml2023-hw5-dataset/releases/download/v1.0.1
curl -fL "$base/ml2023.hw5.data.tgz" -o HW5/local.tgz
curl -fL "$base/ml2023.hw5.test.tgz" -o HW5/test.tgz
tar xf HW5/local.tgz -C HW5
tar xf HW5/test.tgz -C HW5

python HW5/preprocess.py 80000 | tee HW5/pre.log

# 小规模测试
python -u HW5/train.py rnn 1 4096 smallR > HW5/smallR.log
python -u HW5/train.py trans 2 4096 smallT > HW5/smallT.log

# 8 万句对照实验
python -u HW5/train.py rnn 10 80000 R > HW5/R.log
python -u HW5/train.py trans 18 80000 T > HW5/T.log
python -u HW5/inference.py T > HW5/infer.log
python plots.py . > HW5/plots.log
python HW5/verify.py HW5

# 扩大训练数据
bash HW5/expand.sh
bash finish5.sh
```

`HW5/expand.sh` 复用原有词表和数据划分，训练 14 轮后进行解码。`finish5.sh` 在扩大实验的推理完成后运行，用于复核指标并生成官方测试集的译文。

扩大实验中断后，可以恢复训练。下面的 `14` 表示总训练轮数：

```bash
cd expanded
python HW5/train.py trans 14 400726 T --resume
```

只加载自己训练且可信的 `.last` 断点文件。断点在每轮训练结束时保存。

翻译结果使用 SacreBLEU 评估。验证集和内部测试集是两个独立的留出集合；官方 `test.zh` 是占位文本，不用于计算 BLEU。

## 参考资料

- [HW4 课程说明](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2023-course-data/HW04.pdf)
- [HW5 课程说明](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2023-course-data/HW05.pdf)
- [Fafa-DL 2023 ML 课程存档](https://github.com/Fafa-DL/Lhy_Machine_Learning/tree/main/2023%20ML)，其中的 ML2023_hw04.ipynb 和 ml2023_hw05.ipynb 提供了实验与数据参考。
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
