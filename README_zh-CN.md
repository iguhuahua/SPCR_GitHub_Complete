# SPCR 操作说明

[English instructions](README.md)

以下命令均在仓库根目录运行。

## 下载与安装

```sh
git clone https://github.com/iguhuahua/SPCR_GitHub_Complete.git
cd SPCR_GitHub_Complete
python -m venv .venv
```

Windows PowerShell 激活环境：

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS 激活环境：

```sh
source .venv/bin/activate
```

使用 Python 3.8 安装运行和绘图依赖：

```sh
python -m pip install -r requirements-main.txt
python -m pip install -r requirements-plot.txt
python -m pip install -e . --no-deps
```

候选规则与异质系数实验可另建 Python 3.12 环境，使用 `requirements-modern.txt`
替代 `requirements-main.txt`。绘图使用上述 Python 3.8 环境。
已记录的环境版本见 [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)。

## 检查安装

```sh
python tools/verify_package.py
python -m spcr check
```

第一条检查文件哈希、Python 语法和参考结果记录；第二条运行小规模模型与指标一致性检查。

## 使用已有结果绘图

```sh
python tools/plot_experiments.py --output runs/reference_plots
```

该命令只汇总已有结果并绘图，不重新运行推断。
输出目录为 `runs/reference_plots/figures/`。

| 图形内容 | 输出文件名（不含扩展名） |
| --- | --- |
| 重构效果对比 | `main_recovery` |
| 参数校准与反馈 | `parameter_structure_feedback` |
| 噪声与样本量 | `noise_sample_size` |
| 输入覆盖率 | `perturbation_coverage` |
| 不同拓扑对比 | `cross_topology` |
| 异质系数对比 | `heterogeneous_weight_comparison` |
| 候选规则对比 | `closed_candidate_comparison` |

每张图输出 PDF、SVG、预览 PNG 和 600 dpi PNG。

## 运行实验

先运行一个案例：

```sh
python -m spcr run main --smoke --workers 1 --output runs/smoke/main
```

该命令运行一个 `N=50, M=300` 案例，可能需要数分钟。

运行完整实验：

```sh
python -m spcr run main --workers 4 --output runs/raw/main
python -m spcr run extended --workers 4 --output runs/raw/extended
python -m spcr run candidate-weight --workers 4 --output runs/raw/candidate_weight
```

三组实验分别包含 30、650 和 60 个案例，使用随机种子 2026–2035。
完整运行比单案例耗时更长。修改源码或依赖版本后，请使用新的输出目录。

也可以只运行指定的扩展案例：

```sh
python -m spcr run extended --cases cross_BA_2026 --workers 1 --output runs/selected/extended
```

扩展实验还支持 `--kind sweep`、`--kind calibration` 和 `--kind cross`。

## 汇总新结果并绘图

三组实验均完成后：

```sh
python -m spcr summarize --input-root runs/raw --output runs/recomputed_tables
python tools/plot_experiments.py --tables runs/recomputed_tables --output runs/recomputed_plots
```

也可用一条命令完成汇总和绘图：

```sh
python tools/plot_experiments.py --input-root runs/raw --output runs/recomputed_plots
```

完整统计图需要完整结果集，单案例结果不足以绘制全部图形。
如仅需汇总仓库内的参考结果：

```sh
python -m spcr summarize --output runs/reference_tables
```

## 使用自己的数据

```python
import numpy as np
from spcr import reconstruct

X = np.load("states.npy")  # 非负状态矩阵，形状为（观测数，节点数）
U = np.load("inputs.npy")  # 已知输入矩阵，与 X 形状一致
result = reconstruct(X, U)
edges = result["edges"]
triples = result["triples"]
coefficients = result["coefficients"]
```

系数向量依次包含 `N` 个节点基线、共享自抑制参数 `B`、按 `edges` 排列的二阶系数，
以及按 `triples` 排列的三阶系数。接口不需要输入真实支撑或真实系数。

## 运行代表案例回归检查

```sh
python tools/representative_check.py
```

该命令重跑四个代表案例，与参考记录比较，并检查测量数据接口；不运行全部实验。

## 目录说明

| 路径 | 内容 |
| --- | --- |
| `src/spcr/` | 重构接口与实验命令 |
| `data/` | 随包输入数据 |
| `reference/` | 参考结果与数值表格 |
| `plots/source/` | 绘图代码与统一样式 |
| `tools/` | 绘图、完整性和回归检查工具 |
| `validation/` | 已保存的验证报告 |
| `docs/` | 配置、复现和数据来源说明 |
| `runs/` | 运行时生成的结果，不纳入版本控制 |

如只安装依赖、不执行可编辑安装，可将上述命令中的 `python -m spcr`
替换为 `python tools/run_from_source.py`。
数据来源见 [docs/DATA.md](docs/DATA.md)。
