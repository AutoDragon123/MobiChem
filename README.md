# MobiChem 单通道苹果 SSC 回归

依据 Li 等人的 MobiSys 2025 论文 §5.2 实现。[论文及 DOI](https://doi.org/10.1145/3711875.3729135) · [作者版 PDF](https://people.cs.umass.edu/~phuc/papers/2025_MobiSys_MobiChem.pdf) · [Rank-N-Contrast 论文](https://arxiv.org/abs/2210.01189)

查阅论文、会议页面、作者实验室页面和 GitHub 后，未找到 MobiChem 的公开官方代码。这里是对论文回归算法的独立实现，目标为苹果近红外光谱预测 SSC。

## 运行

```powershell
pip install -r requirements.txt
python train.py
```

本机也可使用 `& C:/Users/cyl/anaconda3/python.exe train.py`。默认读取上级 `data` 中的 `apple1/apple.mat` 和 `applessc.xlsx`，并复用 `../CWT_DWT_DRSN/outputs/split.json` 的零基行号。可用 `--data`、`--split` 和 `--out` 覆盖路径。若单独复制项目，可用本次运行输出的 `outputs/split.json` 作为划分输入。

## 方法和改动

- MobiChem 的原始输入是 8 通道、50×50 的可见光多光谱图像。本项目的输入形状为 `[批量, 1, 1037]`。1 指一维卷积的输入通道数，整条光谱仍保留 1037 个光谱点。编码器改用一维 ResNet-18（每个阶段两个残差块），以沿光谱轴提取特征。
- 第一阶段用 Rank-N-Contrast 训练编码器。目标距离为绝对 SSC 差，特征相似度为负欧氏距离，温度为 2。两份增强视图由小幅增益、偏移和噪声产生。第二阶段冻结编码器，用 L1 损失训练单输出线性回归层。
- 每条光谱执行 SNV。其余标准化参数从训练集估计。编码器按验证 RnC 损失挑选，线性层按验证 RMSE 挑选。超参数适配本地 381 条数据，编码器最多 100 轮、耐心值 35，线性层训练 300 轮。
- 使用前一实验相同的 243 条训练、61 条验证和 77 条测试样本。apple1 沿用现有的按行划分，数据中没有用于核对同一果实测量的分组 ID。该实验衡量对现有苹果光谱的回归表现，论文涉及的手机光学采集和成熟度分类不在此次实验范围内。

输出目录包括 `best.pt`（两阶段权重和预处理参数）、`metrics.json`、`test_predictions.csv`、`split.json`，以及两阶段的训练历史。
