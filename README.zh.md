# 模块化小世界 Izhikevich 网络

[English](README.md) | **中文**

Imperial College London · COMP70100 Computational Neurodynamics · Exercise 4

八个模块的脉冲神经元共用一个抑制池。神经元不变，突触的条数也不变。唯一的控制量是重连概率 `p`，也就是兴奋性边落在哪里。只改这一处，网络就从“一个模块接一个模块爆发”变成跨模块重叠的活动。

矢量报告是 [`reports/CN_coursework4.pdf`](reports/CN_coursework4.pdf)，源文件是 [`overleaf/main.tex`](overleaf/main.tex)。仓库也收录了[作业题目](course_materials/70100_4_spec.pdf)和[评分反馈](reports/marking_feedback_zw726.pdf)。

## 评分反馈与已知问题

评分反馈记录的总分为 **16/20**：网络构建 **7/10**、网络运行 **6/7**、风格与正确性 **3/3**。其中指出了三项实现问题：

| 问题 | 扣分 | 对照代码理解 |
|---|---:|---|
| 焦点式 E→I 连接没有保证每个兴奋性神经元恰好连接一个抑制性神经元 | 2 分 | `build_network`：每个抑制性神经元独立抽取四个兴奋性输入，因此同一个兴奋性神经元可能被重复选中，也可能一次都没被选中 |
| 抑制性神经元包含自连接 | 1 分 | `build_network`：I→I 权重块的对角线也被赋予了权重 |
| 泊松背景输入没有把电流上限限制为 15 | 1 分 | `simulate`：`15 * Poisson(0.01)` 在抽样值大于 1 时会超过 15 |

存档代码、报告和下方结果仍保留这些问题。本次目录整理保留了这些文件的内容，没有修正实现或重新生成结果。反馈还提到，报告文本疑似大量由 AI 生成，而该作业的政策为“AI not recommended”；这条评语没有扣分。

## 结果

一次种子固定的 1000 ms 仿真，从 `p = 0` 到 `p = 0.5`：

| | `p = 0` | `p = 0.5` |
|---|---:|---:|
| 模块峰值发放率（spikes/module/ms） | 10.06 | 1.04 |
| 峰值变化 | | −89.7% |
| 兴奋尖峰总数 | 3,478 | 2,370 |
| 尖峰总数变化 | | −31.9% |
| E-to-E 突触 | 8,000 | 8,000 |
| 跨模块突触 | 0% | 44.1% |
| 模块度 `Q` | 0.875 | 0.427 |

峰值掉得比总尖峰快得多。重连拆开的是一次短促的爆发，网络并没有被关掉。8000 条兴奋性边都还在，变的是它们的位置。

`p = 0` 时，模块只能兴奋自己，共享的抑制池压住其余模块，所以模块一个接一个发放。到 `p = 0.2`，爆发开始重叠，彼此仍然分得开。到 `p = 0.5`，八个模块的参与更均匀，发放率曲线却还没有锁在一起。一起上升、一起下降是课件里 `p = 1` 的情形，这次作业不要求做到那里。

## 与课件对照

Topic 9 在四个 `p` 上给出了跨模块比例和模块度，这次实验的数值与其接近。这里对照的是存档运行结果，上方列出的实现问题仍然存在。`Q` 是八个已知模块在无向兴奋图上的 Newman 模块度。

| `p` | 本次比例 | 课件 | 本次 `Q` | 课件 |
|---:|---:|---:|---:|---:|
| 0 | 0% | 0 | 0.875 | 0.88 |
| 0.1 | 9.0% | 9% | 0.781 | 0.78 |
| 0.2 | 17.7% | 17% | 0.691 | 0.70 |
| 0.4 | 35.6% | 35% | 0.511 | 0.52 |

课件的发放率纵轴大约到 10、4、3、1.5 spikes/ms。这次的峰值是 10.06、3.98、2.92、1.26。尖峰出现的具体时刻不同，因为课件用的是另一次随机抽样。活动怎么组织，是一样的。

重连后的边大约有八分之一会落回原模块，所以跨模块比例略低于 `p`。因此 `p = 0.1` 是 9%，而不是 10%。

## 网络

- **1000 个 Izhikevich 神经元。** 800 个兴奋细胞分成 8 个模块，每模块 100 个；另外 200 个抑制细胞是独立群体。抑制细胞参与仿真。连接矩阵和光栅画的是兴奋群体。
- **有向的模块重连。** 每个模块起初有 1000 条单向兴奋边，没有自环。以概率 `p` 保留起点、在兴奋群体里重抽终点，并拒绝重复的一对。
- **突触按 Topic 9。** E→E 权重 17，延迟为 1 到 20 ms 的整数。E→I 是焦点式：从同一个模块取 4 个兴奋细胞，缩放 50。I→E 和 I→I 投到全网，1 ms 生效。写入矩阵的是课件里权重与缩放的乘积。
- **两类细胞。** 兴奋细胞是异质的规则发放神经元，抑制细胞是异质的快速发放神经元。参数是 Exercise 2 里 Izhikevich（2003）的那一组。
- **背景输入。** 每一毫秒，每个神经元接收 `15 × Poisson(λ = 0.01)`，安静的网络可以被重新点着。

## 程序

[`CN_coursework4.py`](CN_coursework4.py) 就是整个实验。`run_experiment` 用种子 `701004` 抽一次初始兴奋边，六个 `p` 共用这张边表。对每个 `p`，它建网、仿真 1000 ms，再按 50 ms 窗口、每 20 ms 移动一次估计各模块发放率：48 个点，单位是每个模块每毫秒的尖峰数。`export_report` 随后写出三张矢量图和 `numbers.tex`。

NumPy 管数组和全部随机数。Matplotlib 画图。课程提供的 [`iznetwork.py`](iznetwork.py) 里的 `IzNetwork` 用 0.1 ms 的欧拉步积分，并按传导延迟投递尖峰。`W[i, j]` 和 `D[i, j]` 是从 `i` 到 `j` 的权重和延迟。

```bash
python -m pip install numpy matplotlib
python CN_coursework4.py
```

在选定的 Python 环境中，从项目根目录执行上述命令。重新运行会生成同一批图，并覆盖 `overleaf/figures/*.pdf` 和 `overleaf/numbers.tex`，不会自动重新编译报告 PDF。除 `iznetwork.py` 外，只依赖 Python 3、NumPy 和 Matplotlib。

需要重新编译报告时，把 `overleaf/` 内的内容上传到 Overleaf，并将 `main.tex` 设为主文档；也可以在安装了所需宏包的本地 LaTeX 环境中，进入 `overleaf/` 连续运行两次 `pdflatex main.tex`。如果要更新存档报告，再将生成的 `main.pdf` 复制到 `reports/CN_coursework4.pdf`。

## 文件

| 路径 | 内容 |
|---|---|
| `CN_coursework4.py` | 建网、仿真、计算 `Q`，写出图和 `numbers.tex` |
| `iznetwork.py` | 课程仿真器 |
| [`reports/CN_coursework4.pdf`](reports/CN_coursework4.pdf) | 编译好的报告：模型、调用图、六页结果、讨论 |
| [`reports/marking_feedback_zw726.pdf`](reports/marking_feedback_zw726.pdf) | 评分反馈、记录分数及扣分说明；原文件名为 `zw726.pdf` |
| [`course_materials/70100_4_spec.pdf`](course_materials/70100_4_spec.pdf) | 作业题目 |
| `course_materials/` | Topic 8、Topic 9、Exercise 2 题目与解答，以及作业题目 |
| `overleaf/main.tex` | LaTeX 报告源文件 |
| `overleaf/numbers.tex` | 实验自动生成的数值 |
| `overleaf/figures/` | 18 张矢量图：六个重连概率各自的连接矩阵、光栅图和发放率图 |
| `README.md`、`README.zh.md` | 英文与中文项目说明 |
