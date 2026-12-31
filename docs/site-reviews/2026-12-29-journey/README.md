# 从两秒小车到控制器

160 页版新增[物理步长和控制周期的对照](period.md)。从《可微仿真》第 10 页的一帧出发，在《解析策略梯度》第 14–15 页比较两次选力，再翻到第 26 页看中途更新控制指令的影响。页码指各篇 PDF 右下角的数字。

本页说明例子怎样计算、怎样复现。[两张照片和一次投球](reading-back.md)列出 157 页版读本的实验页码、操作方法和回到原文的键盘检查。[三辆车、两次决定和一道门](first-decisions.md)保留 155 页版的检查范围。此前的[两车对照与单位换算](pairs.md)保留上一版读本的核对记录。[本次检查结果](verification.md)记录了旧链接、正文阅读、离线复算和打印时发现的问题，以及验证所用的范围和环境。

两篇长文保留原地址。先在 [两秒小车](../../../assets/lessons/first-steps.html) 改速度和增益，再到可微仿真和 APG 正文做实验。短版页面由同一份 HTML、样式和脚本生成，线上入口是 `/experiments/two-second-cart/`。随文的 `gradient-lab.zip` 可以解压到空目录离线使用。浏览器无脚本时保留默认读数和解释。

要把两秒小车、投球对照和三篇长文一起带走，按[离线读本制作说明](reader/README.md)生成可在本机打开的网页和七份 A4 PDF。正文沿用网站的插图、实验和章节链接。六道练习可以在浏览器里复算，也可打印题目后再翻页看答案。

## 比较两辆车的更新方向

在两篇文章开头的实验里选「还原」，再展开第三个问题。先读两辆车的终点，暂时遮住损失的导数，猜下一次应该怎样调。

| 实验 | 第一辆车 | 第二辆车 | 为什么方向相反 |
| --- | --- | --- | --- |
| 全程匀速 | 每秒 1 米，终点 2 米 | 每秒 2 米，终点 4 米 | 两次都差 1 米。速度调大时，第一辆靠近目标，第二辆远离目标。 |
| 每秒测距 | 增益 0.5，中途到 1.5 米 | 增益 1.5，中途到 4.5 米 | 终点都是 2.25 米。第一辆调大一点就更接近 1，第二辆要调小。 |

接着在「只学一次」里选 0.10，展开「把米换成厘米」。调速度时，把每秒 1.2 米写成每秒 120 厘米，换算前后仍到达同一位置。调比例时，误差按厘米平方，增益保持无量纲，损失及其对增益的导数数值都放大了一万倍。把学习率改成 0.00001 才能得到相同的 0.725。这个换算针对文中的平方损失和普通梯度下降。

用 `node scripts/test_cart_lab.cjs` 核对 462 个滑块位置上的两次运动和 122 组单位换算。用 `node scripts/check_cart_labs.cjs "$preview" "$port" "$work/cart"` 检查浏览器初始值、方向提示、键盘展开和读数。用 `node scripts/check_disclosure_links.cjs "$preview" "$port"` 检查公开文章里带锚点的折叠讲解。后两项需要本地站点与 Chrome，依次运行。检查时脚本关闭的页面也应能看到目标标题并手动展开。

## 先核对七个问题

| 操作 | 可复核的结果 |
| --- | --- |
| 对比“每秒走一半”和“每秒走六成” | 从 0 米出发，目标在 3 米处。两次终点相差 27 厘米。第一秒贡献 +30 厘米，第二秒贡献 −3 厘米。 |
| 白球差 10 厘米，力度加 5 格 | 初速度由每秒 1 米增加到 1.05 米。按原斜率算是 110 厘米。按匀减速运动重算是 110.25 厘米。每隔 0.03 秒推进，最后一步只走到停下，得到相同的终点。 |
| 把球抬高 1 毫米再松手 | 从松手计时，原来 0.7 秒和 1.1 秒都在 60 厘米高处。再跑时前者下降约 0.0805 毫米，后者升高约 1.3592 毫米。让相机改从落地时刻计时，两个结果都会升高。 |
| 从球底刚好挨地开始，只跑 1 毫秒 | 单约束模型中，初速为零时，位置扰动每侧 1 微米，左右速度斜率约为 −2.244 和 0，中心差分约为 −1.122。初速改为向下每秒 1 米，同一中心差分约为 −47,370。 |
| 保持一次读数管一秒，改变每秒的物理步数 | 给定增益 0.5，半隐式欧拉每秒 5 步和 6 步得到的损失梯度分别是 +0.1656 和约 −0.02854。学习率 0.01。还应把更新后的参数代回各段匀加速的解析解。 |
| 让两关节机械臂接近杯柄 | 两次观测共用一个增益，更新一次后，距目标从 49.81 毫米降到 48.17 毫米。完全伸直时另一个目标的梯度为零，有限幅度弯曲却能缩短距离。 |
| 两种方法都估计平均得分的斜率，哪种更稳 | 每批 32 球。高分区半径为 2 时，APG 和 PPO 的标准误分别约为 0.026 和 0.045。改成 0.1 后，分别约为 0.259 和 0.033。保持窄靶，每批改为 128 球，平均斜率仍约为 +0.0601。 |

落球采用理想反弹，单步接触采用指定的软接触参数。两道题有各自的时钟、状态与评分。机械臂使用理想平面角度指令，只核对末端位置与反馈。实验没有验证真实抓取、硬件控制、接触安全或通用训练效果。

## 命令行核对

在仓库根目录运行。第一组使用 Python 标准库和 Node，检查正文数值、输入边界、链接读写与两个压缩包。

```bash
sim=content/posts/robotics/dynamics/differentiable-simulation
apg=content/posts/robotics/dynamics/analytic-policy-gradient
python3 -B "$sim/cart.py" --cue
python3 -B "$sim/gradient_check.py" --check --shutter 0.7 0.7223 1.1
python3 -B "$sim/contact_step.py" --check
python3 -B "$sim/reach.py" --check
python3 -B "$apg/force_loop.py" --check --steps 5 6
python3 -B "$apg/target_width.py" --check --width 2 0.5 0.1
node scripts/test_cart_lab.cjs
node scripts/test_gradient_labs.cjs
node scripts/test_lab_links.cjs
python3 -B scripts/package_gradient_lab.py --check --test
```

下面每行可在单独装有所需依赖的环境里运行。把 `python` 换成对应解释器。对照使用 CPU 单线程，MuJoCo 用过 3.11.0 和 3.13.0，Pinocchio 使用 4.1.0，PyTorch 使用 2.13.0，Warp 使用 1.17.0。MJX-JAX 在单独的 Python 3.12 环境运行，MuJoCo 和 mujoco-mjx 均为 3.11.0，jax 和 jaxlib 均为 0.7.2。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B "$sim/contact_step.py" --mujoco
python -B "$sim/reach.py" --mujoco
python -B "$sim/reach.py" --pinocchio
python -B "$sim/reach.py" --torch --feedback
python -B "$apg/force_loop.py" --mujoco --steps $(seq 1 100)
python -B "$apg/force_loop.py" --torch --steps $(seq 1 100)
python -B "$apg/target_width.py" --torch
python -B "$apg/force_loop.py" --warp --steps $(seq 1 100)
python -B scripts/package_gradient_lab.py --check --test --torch
python -B "$apg/force_loop.py" --mjx --check --steps 5 6
python -B scripts/package_gradient_lab.py --check --test --mjx
```

要在 MJX-JAX 上逐个复查每秒 1 到 100 步的情况，可以把步数分成十组，让每个进程结束时释放编译缓存。对照时保持控制器每秒只读一次状态。

```bash
(
  set -e
  for first in $(seq 1 10 91)
  do
    python -B "$apg/force_loop.py" --mjx --steps $(seq "$first" "$((first + 9))")
  done
)
```

- 单步接触在 6 个起始间隙、3 个初速度、2 组阻抗和 4 个差分半径下，共比较 144 组中心差分。分别用标量计算、全新状态下的两次 `mj_step` 和 `mjd_transitionFD` 测量下一步速度对初始高度的敏感性。对照[求解参数](https://mujoco.readthedocs.io/en/3.11.0/modeling.html#solver-parameters)时留意阻抗下限。脚本用显式接触对，排除了两个几何体的参数混合。
- 机械臂用 [MuJoCo 的站点雅可比](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-jacsite) 和 [Pinocchio 的坐标系雅可比](https://gepettoweb.laas.fr/doc/stack-of-tasks/pinocchio/master/doxygen-html/namespacepinocchio.html#aec6cfa7083a3e485856787b7d13f7eeb)。两者都取指尖之间的中心，沿世界坐标轴表达位移。
- 推力控制中，MuJoCo 用一步有限差分矩阵沿时间组合。MJX-JAX 读取同一关节和电机，用两个独立输入计算偏导，再求和得到共享增益的梯度。每秒分 5 步时，两项分别是 +0.1278 和 +0.0378。分 6 步时，两项都变为负数。MJX-JAX 在 CPU 上分批覆盖了每秒 1 至 100 步，核对调整前后的终点、损失、两个偏导及其和。`--check` 单独覆盖 Python 的 100 种步数，引擎实际比较的步数由 `--steps` 指定。PyTorch 与 Warp 各自记录同一离散更新的运算并反传。Warp 的自定义 CPU 内核没有调用 MJX-Warp。更换后端时仍需核对所用算子的求导能力。
- 投球实验只考察更新起点。已知平均得分作基线，优势不做标准化。每批独立采样，标准误按样本均值计算。[复算脚本](../../../content/posts/robotics/dynamics/analytic-policy-gradient/target_width.py) 用 2,560 段中点积分和中心差分核对 20 种半径，再对照 5 种批量。可选 PyTorch 测试逐一比较 1,001 个落点的路径导数与固定动作时的裁剪目标导数，各自对照解析值。两种导数无需逐点相等。

## 本地浏览器

用新目录构建 Hugo 预览。以下检查使用独立的 Chrome、Python Playwright 和 Poppler，按顺序执行。触摸输入由浏览器模拟。将 `preview` 设为当前回环预览地址，`public` 设为对应构建目录。可用 `--chrome` 指定可执行文件，`--screens` 保存截图。独立语义检查可给目录检查附加 `--axe /path/to/axe.min.js`，版本和哈希与 `scripts/check_site_semantics.cjs` 一致。

```bash
review=docs/site-reviews/2026-12-29-journey
python3 -B docs/site-reviews/2026-12-28-stopping/check_first_steps.py
python3 -B "$review/check_cart_primer.py" "$preview"
python3 -B "$review/check_carry.py" "$preview"
python3 -B "$review/check_physics.py" "$preview"
# 只复核投球的 100 组结果、复算链接、键盘、无脚本和打印
python3 -B "$review/check_physics.py" "$preview" --only target-width
python3 -B "$review/check_experiment_guide.py" "$preview"
python3 -B "$review/check_mobile_chapters.py" "$preview"
python3 -B "$review/check_mobile_chapters.py" "$preview" --all-articles "$public"
```

第一条命令直接解压练习包，检查标题是否位于页眉、正文是否有独立区域，再核对 392 组读数和两种脚本状态下的打印页。网站版本使用 Hugo 自己的标题。给 `check_cart_primer.py` 加 `--screens "$work/primer"` 可将初始画面存到新目录，便于比较 320 与 1,440 像素下的字号、留白和配色。

打开目录后，按 Tab 会把焦点移到下一节，正文仍停在原处。把窗口从竖屏调到横屏，或放大文字，焦点所在的链接应保持可见。如果读者主动滚动目录浏览其他链接，接下来改变窗口尺寸时应保留这次滚动。用键盘切换焦点后再跟随新位置。网站在 1,280 像素宽度换成侧栏，离线读本一直使用同一份弹窗目录。

打开短版后只传递所选的车速或增益。16 组实验的参数链接分别测试读取、复制失败、手动复制、修改后重新生成和无脚本回退。实验清单的原生片段是 `#article-experiments`。脚本关闭时，页头的“目录”链接到原生 `#TableOfContents`。增强后按当前位置打开目录，按 Esc 可回到原处，选章保留原生浏览历史。全站检查逐篇对照两个列表的每个标签、公式和地址，并在每篇实际激活一项。逐项点击原目录的回归命令见仓库的 `check_chapter_focus.cjs`。

APG 第八题同时给出回看原理和带参数试投两个链接。两者在手机上应分开，各自的点击高度至少为 44 像素。带脚本时试投链接打开半径 0.1、每批 32 次的实验，APG 标准误约为 0.2586。关闭脚本时读者看到清楚标注的初始示例，半径为 2，标准误约为 0.0261。`check_carry.py` 在两种模式下检查实际按键或触摸、参数和读数。

`node scripts/check_gradient_labs.cjs "$preview" "$port" "$work/gradient"` 从两篇文章导出启用和关闭脚本时的 A4 PDF，分别把阻尼、碰墙、截断反传与概率比裁剪四个实验的标题、当前设置和各行结果对回同一页。只检查整本 PDF 有没有这些数值，无法发现翻页后对不上题目的情况。

## 左右转的梯度、方差和 PPO 裁剪

用 [policy_baseline.py](../../../content/posts/rl/policy_baseline.py) 的分数运算复核 1% 到 99% 的所有整数概率。直接用得分、减去均分和让两次贡献相等这三种算法的期望梯度相同。在本题指定的奖励和参数下，右转概率为 50% 时，用准确的状态价值作基线，方差从 1 变为 0。提高到 90% 时，方差从 0.1296 增至 0.2304。分界在 5/6。此例取右转概率 90%、基线 1.2 时，无论左右转都得到 0.18。Python 把每种得分的概率再乘以对数概率导数的平方，按这两个权重求得分的加权平均，网页直接解两种贡献相等的方程。这里不比较训练任务的收敛速度。

`/posts/rl/#try-route-change` 从路口开始，一趟至多两步，不计折扣。两条路都先扣 1 分。走下路还要在中间站选一次，扫码得 10 分，按错门铃扣 2 分。走下路和进站后扫码的初始概率分别为 25% 和 75%。把前者提高 50 个百分点、后者降低 50 个百分点，按旧频率预计多得 2 分，按新策略重算少得 1 分。[完整路线核对](../../../content/posts/rl/route_change.py) 枚举三条路径，以分数运算检查 441 组独立概率和 76 种联动设置。这个例子只比较两套给定策略，没有运行 TRPO 优化器。

`/posts/rl/#try-ppo-ratio` 固定原先左右转各 50% 的两条记录，只改变新策略。对比 30% 和 70% 两档。两次的概率比都全部越界，平均目标分别为 −0.4 和 0.2，只有后者落在平台上。精确算术下，40% 和 60% 恰好都没有越界，60% 处的左右斜率分别为 2 和 0。[分数运算脚本](../../../content/posts/rl/ppo_clip.py) 会核对 99 个整数百分比。三项实验共用脚本。用 `lab` 选择目标，前后两项分别读取自己的 `right`，中间的送货实验读取 `shift`。关闭脚本时，默认值依次为右转 50%、改动 50 个百分点和右转 70%。

```bash
python3 -B content/posts/rl/policy_baseline.py --check
python3 -B content/posts/rl/route_change.py --check --shift 5 33 34 50
python3 -B content/posts/rl/ppo_clip.py --check --right 30 40 50 60 70
node scripts/test_policy_baseline.cjs
python3 -B "$review/check_policy_baseline.py" "$preview" --axe /path/to/axe.min.js
```

浏览器会检查实际显示的表格、状态说明、控件、分享链接、无脚本默认值和原生 A4 输出。可以用 `--mode enabled`、`--mode blocked` 和 `--mode native` 单独检查启用脚本、实验脚本加载失败和禁用整页脚本。对照连续动作时，用 APG 页的「反向越界」和「还原初值」。两个设置都显示 100% 越界，只有后一组的两项斜率都是 0。点击由浏览器模拟。

## 从题目回到同一组参数

可以从“两秒小车”末尾进入 `/experiments/two-second-cart/practice/`。每道题先给条件，展开后给出方向、数字和一条复算链接。第 1 题把三辆车的起步速度降低到每秒 0.9 米。第 2 题把两次使用的增益都改为 0.55。后面四题分别看物理步数、越过靶心、基线和裁剪。关闭脚本时，答案仍可展开，转到正文后会提示按默认条件阅读。

```bash
python3 -B scripts/test_article_practice.py CartPractice Practice.test_route_exercises
python3 -B "$review/check_cart_practice.py" "$preview" --out "$work/worksheet"
```

命令行检查用分数运算核对题目里的数值。第 3 题把推力保持一秒，每秒更新五步或六步。用两组中心差分消去四次损失函数的二阶截断误差，得到更新后的增益，再用分段匀加速模型复算。选路题另从附件解压四个脚本，逐行比较它们的参考输出。

浏览器检查在 12 组布局中核对题干、答案、键盘顺序和横向边界。分别在开启和关闭脚本时用回车进入六个实验，再返回题目。四份原生 PDF 各有两页，第一页留出书写空间，第二页有完整答案。脚本用 Poppler 提取文字，逐题检查数字和前后次序，另核对打印后仍展开原来的三道题。可加 `--axe /path/to/axe.min.js` 检查展开全部答案时的语义。搜索检查在两个语言入口分别查询“六道练习”和“这一球投过了头”。

## 一次投球怎样改变更新方向

把准星放在 0，目标设为 +1。保持落点的标准差为 1，得分等于偏差平方乘以 −0.5。APG 看落点靠近目标时能多得多少分。PPO 在更新起点看两件事，落点位于准星的哪一边，以及这一球比平均分好多少。

建议先试 +2.4 和 +2.5。两者分别得 −0.98 和 −1.125 分。APG 两次都建议左移，PPO 从右移改成左移。再试 −0.2，得分高于平均分，位置却在准星左侧。此时 PPO 也建议左移。完整的[八组对照](../2026-12-28-stopping/README.md#apg-与-ppo-的单次动作对照)给出了每个数值。这些数字只针对更新前的一条记录。

网页与离线数轴都在 −2 至 +3 之间按位置等距显示。投球得分高于平均分的区间两端是 1 − √2 和 1 + √2。测试在实际绘图区内独立计算指针位置、区间起点和宽度，检查刻度是否互相覆盖。单独测试离线题时，可向脚本的 `--page` 传入刚解压的 `comparison.html`。

```bash
node scripts/check_cart_labs.cjs "$preview" "$port" "$work/cart"
python3 -B docs/site-reviews/2026-12-28-stopping/check_comparison.py
python3 -B "$review/check_shot_print.py" "$preview" --out "$work/shot-paper"
```

在浏览器里切到打印样式，无法检出所有分页问题。原来刻度和指针在屏幕上位置正常，生成 PDF 时却被移到了页眉。最后一个脚本读取本地预览里的 APG 正文和配套 ZIP。它在 Chrome 导出的 A4、Letter 页面中核对四个刻度的文字坐标，再把含有数轴的页面栅格化，检查区间两条边和实心三角的位置。投球数值应和数轴同页。下载版还要保留三个补充问题的解答，并能在一页内读完。

## 公式与图号

```bash
python3 -B "$review/check_inline_math.py" "$preview"
python3 -B "$review/check_figure_links.py" "$preview" "$public"
python3 -B scripts/test_blog_validation.py
```

公式检查覆盖可微仿真、APG、强化学习、阻抗控制、Ruckig、Transformer 和 PPO/DPO/GRPO 七篇文章。展开补充推导后，按 320、390、768 和 1440 像素测量，在 320 像素再放大到两倍字号。正常字号下 339 个独立公式都可以直接读完。放大后，检查变宽的公式能否用键盘进入，恢复字号后再核对实际的焦点顺序。

行内公式右侧紧接中文标点时，脚本会比较标点与公式的位置。临时移除仅用于排版的连接字符，检查相同文字在同样宽度下的换行差别。Chrome 中每种脚本状态各测到 3,754 处。移除连接字符后有 220 处标点单独落到下一行，启用时为零。另查 MathML 和抽样选中文字，避免把连接字符写入复制内容。统计包含同一处标点在不同宽度的多次观测。

图号检查从生成页面提取正文中的本页图号链接，核对链接文字与目标图注，再实际按回车跟随链接，检查顶部导航、焦点轮廓和浏览器返回。21 篇文章共有 64 处符合条件的链接。三组布局分别在开启和关闭脚本时测试。外部论文中的编号与本站文章中的编号各自独立。

## 用不同的词找同一节

在站点两个语言入口分别搜索 `Differentiable Simulation` 和“可微分仿真”，都可以跳到匀速小车算例。搜 `APG vs PPO` 可以直接看穿环例子。搜“强化学习入门”可以先读两条送货路线的计分单。

文章开头的 `searchSummaries` 按章节锚点填写短摘要。摘要会显示在搜索结果里，适合介绍同一术语的不同叫法，或点明一节要回答的问题。原有章节标题、正文与目标网址都保留。当前的全文索引在构建时检查锚点，找不到章节就报错。

```bash
node scripts/test_site_search.cjs
node scripts/check_site_search.cjs "$preview" "$port" "$work/site-search"
```

第一条命令用仓库固定的 FlexSearch 检查分词和排序。全文命中同级时，能在一个段落找到所有查询词的结果优先。第二条命令用浏览器检查两个语言入口、章节摘要、键盘选择和输入法。再把字号放大，按 End 到列表末尾，确认搜索框仍在原处，最后一项在弹窗内可见。

## 表格与键盘检查

```bash
python3 -B "$review/check_table_reading.py" "$preview" "$public" --out "$work/table-layouts.jsonl"
node scripts/check_overflow_focus.cjs "$preview" "$port" "$work/overflow"
node scripts/check_site_accessibility.cjs "$preview" "$port" "$work/accessibility"
```

首项检查带有排版标记的文章表格。表格内的日期用 `<time>` 标记，需要连读的短型号用 `<span class="table-term">` 标记。测试会读取文字实际占用的行框，确认这些标签在屏幕上没有断行。先在 320 像素宽的窗口试原字号和两倍字号，再切换到 716 像素宽的打印样式，检查每个单元格的内容边界。打印模拟用于定位问题，实际分页另用原生 PDF 验证。可以用 `--part 1/4` 到 `--part 4/4` 分四批串行执行，或用 `--mode native` 和 `--mode enhanced` 分开测试。每次用新的输出路径。`--text-only` 可以跳过无关图片的解码，遇到待测表格自身含图片会报错，此时应正常加载图片。

要复查普通表格，加上 `--all-tables`。这个模式还在两倍字号时同步增大字距和词距。对列入 `manual review` 的格子，结合截图核对每行内容。行内代码和正文基线不同，总高度有时会高估行数。

溢出表格用真实的右方向键向右移动，检查最右一列可达、页面留在原位。脚本启用时另查提示方向、表格原有说明、缩放后的焦点和再次进入的键盘顺序。公式沿用独立的说明和区域标记。提示不参加打印。

主题在“减少动态效果”下给所有元素加了极短的过渡时间。这会连带过渡原本静态的字号和尺寸。复查时在页面上监听 `transitionrun`，把根字号由 100% 调到 200%，在字体加载后跨六个绘制帧观察表格。在本机 Chrome 中，强化学习文章曾触发 37,134 次过渡，Warp 为 5,437 次，Cosmos3 为 12,661 次。站点对这一偏好禁用 CSS 过渡后，三个页面在同样操作下都为零。这里记录的是事件数量，不能用来推断其他设备的耗时。保留弹窗关闭所需的动画事件。

## 放大文字后立即跳到自测

在桌面宽度 1440 像素的 PyRUA 长文中，把根字号从 100% 调到 200% 后立即点击导读里的自测链接。原先在标题定位完毕后才出现三条表格提示，标题从距窗口顶部 192 像素处移到 308 像素处，目录仍标着上一节。章节跳转现在先完成公式和表格的宽度测量，再同步聚焦并滚动。后续输入仍由读者控制。

`node scripts/check_article_review.cjs "$preview" "$port" "$results"` 会在同一次页面操作中改字号并跳转。检查放大和缩小两个方向，比较立即位置和后续画面，也检查返回已展开的答案。`port` 是独立浏览器回环调试端口，`results` 为新的输出目录。与其他浏览器检查串行执行。
