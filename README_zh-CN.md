# SPCR 完整实验代码与绘图

作者：Ziyi Wei、Dongli Duan。

本包基于之前最完整的版本，保留 SPCR 方法、全部实验入口、数据生成、实验配置、
随机种子、对照方法、参考结果和验证记录，并增加实验绘图代码。对应当前正文 14 页、
补充材料 4 页。Figure 1 的机制图、源文件和制作代码均不包含。
目前仅整理文件，尚未上传 GitHub，暂未选择许可证。

## 安装与绘图

推荐在独立环境使用 Python 3.8：

```sh
python -m pip install -r requirements-main.txt
python -m pip install -r requirements-plot.txt
python -m pip install -e . --no-deps
python tools/plot_experiments.py --output runs/reference_plots
```

最后一条命令只汇总已有记录并绘图，不重新拟合，输出在 `runs/reference_plots/figures/`。

| 当前稿件内容 | 输出文件名（不含扩展名） |
| --- | --- |
| 正文图 2：整体重构对比 | `main_recovery` |
| 正文图 3：参数校准、轨迹与反馈 | `parameter_structure_feedback` |
| 正文图 4：噪声与样本量曲线 | `noise_sample_size` |
| 正文图 5：输入覆盖率曲线 | `perturbation_coverage` |
| 正文图 6：多拓扑与经验骨架对比 | `cross_topology` |
| 补充图 S1：异质系数对比 | `heterogeneous_weight_comparison` |
| 正文表 II 的可选可视化 | `closed_candidate_comparison` |

每张图输出 PDF、SVG、预览 PNG 和 600 dpi PNG。最后一项是实验表格的辅助可视化，
不是正文新增编号图。详细输入表及命令见 `plots/README.md`。

## 重跑实验后绘图

```sh
python tools/run_from_source.py run main --workers 4 --output runs/raw/main
python tools/run_from_source.py run extended --workers 4 --output runs/raw/extended
python tools/run_from_source.py run candidate-weight --workers 4 --output runs/raw/candidate_weight
python tools/plot_experiments.py --input-root runs/raw --output runs/recomputed_plots
```

完整实验较耗时，绘图命令本身不启动实验。也可使用已经汇总的 CSV 表：

```sh
python tools/run_from_source.py summarize --input-root runs/raw --output runs/recomputed_tables
python tools/plot_experiments.py --tables runs/recomputed_tables --output runs/plots_from_tables
```

单案例结果不足以绘制十次重复的完整统计图。异质系数归档使用不同版本环境，
具体见英文 README、`requirements-modern.txt` 和 `docs/REPRODUCIBILITY.md`。

## 检查与方法接口

```sh
python tools/verify_package.py
python tools/run_from_source.py check
python tools/run_from_source.py run main --smoke --workers 1 --output runs/smoke/main
```

第一条检查代码和归档记录；第二条检查小规模前向方程及指标；第三条运行一个论文规模案例。
此前四个代表案例及测量数据接口验证见 `docs/VALIDATION.md`。新增绘图检查范围见
`docs/PLOTTING_VALIDATION.md`。添加绘图不等于重新跑完全部实验。

完整推断接口为 `from spcr import reconstruct`，输入为同形状的稳态状态矩阵 X
和已知输入矩阵 U，不需要真实支撑或参数。系数顺序见英文 README。

方法假定动力学形式已知，候选库依赖两两骨架；默认三轮是迭代预算，达到上限不代表收敛。
部分联合系数更新使用缩放岭回归后正部截断，不是精确约束 NNLS。
数据来源与授权信息见 `docs/DATA.md`。
