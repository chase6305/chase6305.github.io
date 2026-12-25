# 可微仿真与解析策略梯度

从仓库根目录运行。以下检查仅针对两篇文章的数值例子、浏览器控件和固定源码中的训练循环。

## 标准库与网页算术

```bash
sim=content/posts/robotics/dynamics/differentiable-simulation
apg=content/posts/robotics/dynamics/analytic-policy-gradient
python3 -B "$sim/gradient_check.py" --check --sweep --bounce --impact
python3 -B "$apg/apg_check.py" --check --ppo
python3 -B "$apg/compare_updates.py" --check --paired
python3 -B "$apg/sample_period.py" --check
python3 -B scripts/package_gradient_lab.py --check --test
node scripts/test_gradient_labs.cjs
```

阻尼实验在半秒内做 N 个时间步，每步做 K 次迭代。浏览器逐步推进速度和导数，Node 测试以有限几何级数和复合映射为独立参考。策略实验用相同的初态和策略执行两步，改变第二步目标、增益和学习率。验证截断梯度的正负扰动共享基准段首状态。验证更新后的损失则必须重算段首状态。

`--sweep` 对照阻尼三次迭代的中心差分误差与碰墙折角的两侧斜率。三次多项式的理论误差为步长平方除以 8，浮点比较要另计舍入。两个动作的方向导数由前向、伴随与展开末状态的差分交叉验证。APG 自测还对照硬阈值奖励的概率导数与积分，并检查动作限幅后的多解、不可达目标与单侧斜率。

`--impact` 按网页预设顺序列出端点奖励的差分以及成功概率的左右斜率。`--bounce` 把反弹初速度与剩余时间的贡献分开，再用二分法重找落地时刻，验证同一碰撞分支内的两侧扰动。`--ppo` 固定旧动作和优势，检查裁剪两侧的样本梯度，包括只裁剪一个动作的情况。`sample_period.py` 从各策略前两条记录解出增益并重算全部 90 行，比较控制更新与积分子步的区别。

两篇共用相同的 `gradient-lab.zip`。改动六个脚本、`velocity.csv` 或本目录的 `README.txt` 后，执行 `python3 -B scripts/package_gradient_lab.py` 更新两份。`--check --test` 校验成员与文件内容，在隔离模式下禁用第三方包，检查解压后的四个标准库示例以及轨迹缺行、非有限值、重复行和错误末速度。加 `--torch` 可运行 CPU 训练并用新 CSV 回放。

## CPU 训练与源代码复查

在隔离的 PyTorch 环境运行。本文的表格和 CSV 使用 PyTorch 2.13.0，CPU 双精度，单线程。不同版本比较浮点数时应允许舍入差异。CSV 记录第一条测试轨迹，表格使用两条测试轨迹。

```bash
work=$(mktemp -d)
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B scripts/test_gradient_updates.py
python3 -B "$apg/apg_check.py" --check --torch
python3 -B "$apg/train_velocity.py" --check --segments --trace "$work/velocity.csv"
cmp "$work/velocity.csv" "$apg/velocity.csv"
```

`test_gradient_updates.py` 独立使用 PyTorch 的正态分布、概率比、裁剪和 SGD 重放 `compare_updates.py` 的两种奖励与五套设置。每种设置用 32 个种子，逐个比较最终期望奖励并核对配对计数。`Ratio4` 只从 `PPO4` 移除裁剪，`PPO4small` 只把学习率降至四分之一。硬奖励在分支内为常量，边界单独检查。这个一维例子使用精确基线，不能从中推断完整 PPO 的通用性能。

`--segments` 增加七种配置的对照。每种配置都用四条训练轨迹更新 150 次。检查第一张表的六行时，注意脚本先输出综合损失，正文把它放在最后。第二张表只使用阻尼为 1 的两条留出轨迹，速度误差与力保留四位小数，综合损失保留六位。逐步记录只覆盖第一条留出轨迹。

将 [Deng 的固定源文件](https://raw.githubusercontent.com/yuecideng/analytic_policy_gradients/d2d04f77764843dc44f66f38238558cd8e85843f/algo/apg.py) 保存为本地 apg.py，保留换行。执行 `python3 -B "$apg/probe_apg.py" /path/to/apg.py`。脚本先核对摘要，再从语法树提取 run_apg。无基准环境、模型权重、训练日志或评测回放。注意两个不同的停止梯度位置，即下一段的初态与当前段的价值回归目标。训练循环保存的段末价值输入仍然可以传递梯度。

更改训练设置后重新核对表格与 CSV，随后在带 Matplotlib、Pillow 和 Noto Sans CJK 字体的环境中运行 `MPLBACKEND=Agg python3 -B scripts/render_gradient_figures.py`，将重绘阻尼、撞墙、策略更新和速度跟踪四张图。每篇的图 3 和分享封面使用 ImageGen 插图（`bounce.webp` 与 `apg-ppo.webp`），只表达概念，不参与数值回归或脚本重绘。控制力在采样周期内保持不变，速度记录同时含周期起点与终点。

## 浏览器

在新构建的站点上串行运行。传入回环地址、私有 Chrome CDP 端口与新的输出目录。梯度实验检查还调用 Poppler 的 pdftotext。

```bash
node scripts/check_gradient_labs.cjs "$base" "$port" "$work/gradients"
node scripts/check_gradient_touch.cjs "$base" "$port" "$work/touch"
if [ -f scripts/check_experiment_index.cjs ]; then
  node scripts/check_experiment_index.cjs "$base" "$port" "$work/index"
fi
```

检查四份 A4 PDF 中的控件读数、曲线标注和表头。四个实验共用 gradient-lab 短代码，静态值应与开启页面脚本后的默认值一致。菜单选项有变化时要同步更新 test_gradient_labs.cjs 的参数集合。

每篇有两个实验，每个实验有四个预设。检查键盘切换、数值、选中状态与焦点，并用 Enter 打开和收起正文推导。分别启用和停用脚本，检查 320、390、768、1440 像素宽的默认排版。默认字号下表格与独立公式应完整显示。在 320 像素、200% 字号下用方向键滚动超宽表格和公式，再增加字距、词距、行高和段距，检查整页宽度。有实验索引的版本还可检查各入口的跳转与键盘顺序。

`check_gradient_touch.cjs` 在 Chrome 的浅色与深色强制配色下点按按钮。它读取刚点按时的截图像素，检查按钮内部是否同时存在深色和浅色像素，并检查同页另一组结果是否保持不变。检查范围仅限此处模拟的两套黑白配色，截图仍需目视检查文字。

这些结果适用于文中的构造案例。没有复现实机飞行、车辆数据集评测或论文中的完整训练基准。

## 2026-12-24 含实验索引的本地工作区复查

Hugo 0.165.0 的临时生产构建通过严格公式、Python 片段和站内资源检查。另查两篇渲染页的 237 个站内片段链接，均找到目标。两处 ZIP 与文章目录中的文件内容一致。构建目录未写入仓库。

- 数值复查覆盖浏览器实验的 366 种输入（阻尼 180、碰墙 50、两步策略 96、裁剪 40）。配对策略实验在 32 个种子、2 种奖励、5 套设置下的 320 个最终期望奖励均与 CPU 自动微分复算一致。配对使用相同的标准正态噪声，策略变化后动作可以不同。
- 浏览器检查覆盖 20 组阅读布局和 4 份 A4 PDF。另在 320 像素宽度下用 Chrome 模拟触屏，在浅色、深色、暖色和强制颜色下分别以默认字号和两倍字号切换四个预设，合计 128 次。修复触摸高亮后，另用截图核对 64 次强制配色触摸。未使用物理手机。
- 逐一在手机和桌面宽度下打开两篇共六张图，核对原图地址、模态焦点和 Escape 返回位置。两篇均在 320 像素无脚本模式下实际下载 ZIP 并运行四个标准库示例。

- 从两份解压包加载 Python 实现，逐一比较浏览器控件在 366 组输入下显示的六项读数，差异均未超过显示末位的半个单位。在两个实验各改一次预设，离开文章再用浏览器后退，两个实验的选择和数值都正确恢复。

## 2026-12-25 发布前复查

基于远端 main 的独立工作树只引入两篇文章及其资源。四个互动实验通过正文链接直接访问。生产构建检查了 377 个页面，另通过 366 组交互数值对照、解压自测、20 组阅读布局和 4 份 A4 打印稿检查。
