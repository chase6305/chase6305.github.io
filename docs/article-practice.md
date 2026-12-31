# 文章案例、实验和下载维护

在仓库根目录操作。主题文件由子模块管理，站点使用 `layouts/` 和 `assets/` 下的覆盖文件。

## 修改一篇文章

在第一段之后单独放一行 `<!-- reading-guide -->`，前后各空一行。这样读者先看到开场问题，再看到阅读提示和目录。没有标记时，阅读提示仍在正文之前。标记最多出现一次，放在完整段落之间，避免拆开列表、折叠区或其他 HTML 容器。

“读前提示”默认收起前置知识、阅读重点和同组学习。开场要能独立读懂，第一次用到的缩写和必要条件在正文里解释。案例、实验、练习和随文下载入口留在折叠区外。调整导读后可用 `node docs/site-reviews/2026-12-28-stopping/check_preparation.cjs <本地网址> <CDP端口> <结果目录>` 检查窄屏下的展开、键盘顺序和放大阅读。含草稿的预览加 `--drafts`。

1. 保留原来的页面路径、发布日期、章节锚点和草稿状态。只在实际修订时更新 `lastmod`。
2. 用 `## 具体问题？ {#worked-case}` 标出案例。开头两段交代输入条件、推理和能核对的结果。阅读提示、索引和篇末推荐复用这个标题。
3. 自测放在“阅读自测与验收”下，每题使用一个默认收起的 `details.blog-question`。`summary` 是带序号的问题。先写答案，再用一个以“回看”开头的链接指向前面解释该问题的章节。过长的原始章节 ID 可以在标题属性中补 `data-short-id`，保留原来的深链接。
4. 末尾用独立段落写 `**动手验收**`，给出操作、预期结果和检查范围。同步修改 `docs/blog-editorial-review.json` 或 `docs/blog-second-pass.json` 中该文章已有的 `acceptance_checks`。按页面顺序存放不带序号的问题，最后一项是验收要求。
5. 调整学习顺序时，检查 `data/blog_topics.json` 里的 `posts` 和 `stages`。每段的 `first` 引用首篇源码路径，即使首篇是草稿也能定义后续文章的分组。上下篇按实际可见文章排序。

## 让读者找到示例

在第一次解释文件用途的位置放相对链接。页面会把随文文件列在阅读提示中，保留文件名、大小和最早介绍它的章节。同一个文件可以在正文反复引用。若链接出现在首个章节之前，清单里只显示下载入口。

文章使用 `index.md` 时，文件放在文章目录中。单文件文章的附件放入同名子目录，例如 `fixed_IP.md` 和 `fixed_IP/prefix_check.py`。目录的大小写应与源码一致。公开页面的 URL 会转为小写，链接中的文件名仍保留原样。

- 文件列表的入口是 `#article-files`。每个下载项的入口是 `#article-file-文件名`。同一篇文章中不同文件应使用不同的文件名。
- 在 `/posts/` 的“配套内容”中选“随文文件清单”，或用 `?material=files` 分享结果。`zip`、`code`、`python`、`cpp`、`data`、`text` 分别筛选示例包、全部源码、Python、C++、数据与配置、文本。`lab` 只显示有实验入口的文章。
- 索引按空格拆分关键词，逐个匹配文章信息、实验名称、实验问题和文件名。同一篇文章可以同时命中一项实验和一个文件。不要跨两项实验或两个文件拼出一个结果。读者可从卡片直达对应实验，也能先定位到正文的文件说明。
- 新增扩展名时核对 `layouts/_partials/blog/article-files.html`、`scripts/validate_blog.py`、`assets/js/blog-filter.js` 和 `scripts/test_blog_filter.cjs`。自动生成的文件还要核对 `scripts/package_blog_projects.py` 中对应的语言和代码块顺序。
- 实验入口由 `data/blog_experiments.json` 管理。行内实验的外层容器使用 `class="blog-experiment"`、`id="try-实验标识"`、`tabindex="-1"`，独立实验使用已有的 `/labs/` 地址。原始 HTML 保留可读的默认输入、结果和解释。
- 单篇有一两个实验时，导读直接显示名称。有三个以上时，导读用“动手实验”展开问题清单，标题和问题均可点按。文章卡片的 `#article-experiments` 指向清单内部，浏览器能直接展开它。保留每项的 `label`、`question` 和原有锚点，检查关闭脚本时的到达和返回。
- 修改学习阶段后，核对 `/learning-paths/` 中的实验入口和 `/experiments/` 返回该阶段的链接。两边的链接都应在脚本关闭时有效。
- 离线练习册由 `layouts/_partials/blog/geometry-practice.html` 生成，复用同目录的 `lento-camera.html`、`path-lab.html` 和 `slot-lab.html`，计算脚本和样式内嵌。修改控件时，同时检查正文的参数链接、离线记录和纸质解答。读者下载的是单个 `downloads/geometry-practice.html`，记录保存在当前标签页，刷新前可导出 TXT。
- 中英文首页共用技术文章、学习路线和动手实验的搜索内容。增加共用目录时，同步检查 `assets/json/search-data.json` 和 `scripts/validate_blog.py`，两个入口中的同一条记录应有相同的地址、标题、语言与章节。分别翻译的项目页仍用各自的地址。

## 两秒小车和 APG 练习包

[物理步长与控制周期](site-reviews/2026-12-29-journey/period.md)列出两套时间安排的读数与检查命令。控制周期实验里的反馈增益由 `velocity.csv` 前两条完整反传记录求出。调整训练样例后，用 `node scripts/test_cart_lab.cjs` 核对网页、CSV 和闭式解。跨页参数与浏览器前进、后退分别由 `check_carry.py` 和 `check_lab_history.py` 检查。

[两张照片和一次投球](site-reviews/2026-12-29-journey/reading-back.md)列出当前离线读本的页码和检查命令。用 `cart.py --trace` 比较起点和速度误差互相抵消的例子。用 `compare_updates.py --move 2` 区分重放得分、旧记录的策略项和期望得分。

[三辆车、两次决定和一道门](site-reviews/2026-12-29-journey/first-decisions.md)给出速度调到每秒 2 米、增益调到 0.51、落点调到 +2.5 的预期结果。投球实验展开「换成一道门」，保持标准差为 1、半径为 0.5。用 `python3 -B content/posts/robotics/dynamics/analytic-policy-gradient/compare_updates.py --check --gate` 复算每万球过门次数。更新这组例子时，核对网页和两份 ZIP 的数值，并按[读本说明](site-reviews/2026-12-29-journey/reader/README.md)重新导出，确认 PDF 目录中的章节和随文实验页码。

从[两车对照、投球和靶宽的复算记录](site-reviews/2026-12-29-journey/pairs.md)可以直接找到三组输入和预期读数。改动小车实验时，先在两篇正文分别点「还原」，检查匀速车的两个终点是否关于目标对称、反馈车的两个终点是否重合。再把米换成厘米，核对调速度和调比例时学习率的换算。同步检查网页、随文练习包和独立读本中各自包含的实验。

可微仿真与 APG 两篇共用一份 `gradient-lab.zip`。修改 `scripts/package_gradient_lab.py` 列出的文件后，执行 `python3 -B scripts/package_gradient_lab.py` 同时刷新两篇的附件。用 `python3 -B scripts/package_gradient_lab.py --check --test` 对照解压内容并运行标准库示例。安装 PyTorch 后可加 `--torch` 检查 CPU 训练。在单独的 MJX-JAX 环境中，追加 `--mjx` 核对相同电机模型的两次选力。

网页短版位于 `/experiments/two-second-cart/`。网页和练习包内的 `first-steps.html` 共用[源文件](../assets/lessons/first-steps.html)、`assets/js/cart-primer.js` 和 `assets/css/cart-primer.css`。打包时内嵌两幅图、样式和计算代码。短版从网页接回正文时，链接带上读者选的车速或增益。离线使用时可另开 `comparison.html`，比较一次动作对 APG 和 PPO 的贡献。

同一套材料也可以制作成[离线读本](site-reviews/2026-12-29-journey/reader/README.md)。它还收录强化学习正文、选路练习、六道自测及可打印的答案。先生成网站，再从构建结果制作读本，网站本身无需分发这些 PDF。

APG 的投球数轴与[单独练习](site-reviews/2026-12-28-stopping/comparison.html)共用 `assets/css/shot-scale.css`。源码预览从仓库读取样式，打包时将它写入 HTML。修改数轴后重新打包，运行 `node scripts/check_cart_labs.cjs "$preview" "$port" "$work/cart"`，再用 [check_comparison.py](site-reviews/2026-12-28-stopping/check_comparison.py) 的 `--page` 检查实际解压的 HTML。两项检查串行执行。两个端点、当前落点和得分区间都需要核对，尤其是 +2.4 和 +2.5 跨越平均分时的方向。最后用 [check_shot_print.py](site-reviews/2026-12-29-journey/check_shot_print.py) 核对 Chrome 导出的两种纸幅上的实际刻度和指针。

“到线与停车”和“刹车策略”分别使用 `cart-stop` 的 `arrival` 和 `brake` 模式。落球实验使用 `cart-bounce`，物理步数实验使用 `cart-force`，发令频率对照使用 `cart-period`。投球实验 `target-width` 对照 20 种靶宽与 5 种每批投球次数。运行 `python3 -B content/posts/robotics/dynamics/analytic-policy-gradient/target_width.py --check --width 2 0.5 0.1` 独立核对平均斜率与标准误。安装 PyTorch 后可加 `--torch` 检查每次投球的两种梯度。修改后运行 `node scripts/test_cart_lab.cjs`、`node scripts/test_gradient_labs.cjs` 和 `node scripts/test_lab_links.cjs`。核对关闭脚本时的默认结果和开启脚本后的参数恢复。

两页的模型区别见[短读路线](site-reviews/2026-12-28-stopping/short-course.md)。速度、位置和停车的复算步骤见[小车实验记录](site-reviews/2026-12-28-stopping/README.md)。落球、接触、物理步数和两关节机械臂的引擎对照，以及可选的浏览器检查，见[从短版到正文](site-reviews/2026-12-29-journey/README.md)。

短版末尾的[六道练习](../content/cart-practice.md)取自 [data/cart_practice.json](../data/cart_practice.json)。先用 `python3 -B scripts/test_article_practice.py CartPractice` 核对数字，再运行 `python3 -B docs/site-reviews/2026-12-29-journey/check_cart_practice.py "$preview" --out "$work/worksheet"`。检查覆盖六次带参数跳转、无脚本说明、键盘、原生 A4 和 Letter 打印。屏幕与纸面共用同一份答案。修改题目后，请检查每道题的答案仍留在第二页。题目 ID 同时用于文章引用和两个搜索入口。

## 强化学习里的左右转实验

选路练习包 `content/posts/rl/fork-examples.zip` 收录正文里四个可单独下载的脚本和[使用说明与参考输出](site-reviews/2026-12-29-journey/fork-examples/)。用 `python3 -B scripts/package_blog_projects.py --check` 比对内容，去掉 `--check` 可以重新生成。运行 `python3 -B scripts/test_article_practice.py Practice.test_route_exercises`，直接解压附件，检查说明里的命令并逐行对照四份输出。

送货小车从起点到路口固定扣 1 分。走上路到栏杆再扣 1 分就结束。走下路经过中间站扣 1 分，送达时得 10 分。脚本按动作倒推价值，再按完整奖励序列独立核对 101 种下路概率与 11 种折扣。传入的整数是百分比。

`/posts/rl/#try-policy-baseline` 只需要一次选择。左转得 1 分，右转得 3 分。先试 50% 和 90%，再试 83% 和 84%，检查平均梯度保持相同而方差的变化方向会反转。展开表后的问题，检查两个动作的梯度贡献是否相同。右转概率为 90% 时，应减去 1.2 分，两次都得到 0.18。调整数值时，同时检查短代码里保留的 50% 默认表、分享链接的参数范围和文字说明。

`/posts/rl/#try-route-change` 从路口开始，一趟至多两步，不计折扣。两条路都先扣 1 分。走下路还要在中间站选一次，扫码得 10 分，按错门铃扣 2 分。走下路和进站后扫码的初始概率分别为 25% 和 75%。把前者提高 50 个百分点、后者降低 50 个百分点，按旧频率预计多得 2 分，按新策略重算少得 1 分。[完整路线核对](../content/posts/rl/route_change.py) 枚举三条路径，以分数运算检查 441 组独立概率和 76 种联动设置。这个例子只比较两套给定策略，没有运行 TRPO 优化器。

`/posts/rl/#try-ppo-ratio` 固定原先左右转各 50% 的两条记录，只改变新策略。对比 30% 和 70% 两档。两次的概率比都全部越界，平均目标分别为 −0.4 和 0.2，只有后者落在平台上。精确算术下，40% 和 60% 恰好都没有越界，60% 处的左右斜率分别为 2 和 0。[分数运算脚本](../content/posts/rl/ppo_clip.py) 会核对 99 个整数百分比。三项实验共用脚本。用 `lab` 选择目标，前后两项分别读取自己的 `right`，中间的送货实验读取 `shift`。关闭脚本时，默认值依次为右转 50%、改动 50 个百分点和右转 70%。

```bash
python3 -B content/posts/rl/delivery_value.py --check --lower 50 80
python3 -B content/posts/rl/policy_baseline.py --check
python3 -B content/posts/rl/route_change.py --check --shift 5 33 34 50
python3 -B content/posts/rl/ppo_clip.py --check --right 30 40 50 60 70
node scripts/test_policy_baseline.cjs
node scripts/test_lab_links.cjs
```

在单独的 PyTorch 环境中运行 `python -B content/posts/rl/rl_update_checks.py` 和 `python -B scripts/test_blog_round2.py torch`。前者枚举选路和打分的情形，核对 DQN、REINFORCE、DDPG 和 TD3 的目标与梯度，还用两种温度检查熵奖励的最优概率，并检查动作区间放大后的概率密度。后者执行文章中的代码，包含 DQN 的右转记录和改成左转的练习。在有 NVIDIA Warp 的 CPU 环境中，`python -B scripts/test_blog_round2.py warp` 还会区分清零损失累加器和清零梯度。

## 选择小屏表格样式

先用默认排版。若某列变成每行只有一两个字，在 Markdown 表格紧接的下一行试用样式标记。

| 标记 | 适合的内容 |
| --- | --- |
| `{.table-compact}` | 较短的类别、条件和结果，可在列内换行 |
| `{.table-compact .table-numeric}` | 允许表头换行，数据部分的数值、符号和单位保持在同一行 |
| `{.table-compact .table-readable}` | 一列短标签配两列解释 |
| `{.table-readable}` | 需要较宽列的长句和多项比较 |

脚本只在横向溢出时添加滚动提示。保留原生表格及其名称、作者添加的说明和无脚本键盘入口。打印时让单元格重新换行，尤其要检查长公式、路径和不含空格的代码。见[表格与键盘检查](site-reviews/2026-12-29-journey/README.md#表格与键盘检查)。

## 从源文件验证到浏览器

生成器只负责它列出的示例。改动这些源文件后重新生成，再用下列命令核对产物。依赖环境和硬件范围见各篇文章。

```bash
python3 -B scripts/package_blog_projects.py --check
python3 -B scripts/test_article_practice.py
python3 -B scripts/test_debug_bundle.py
python3 -B scripts/test_blog_examples.py --only cpp cmake modbus network
node scripts/test_path_labs.cjs
node scripts/test_lento_camera.cjs
node scripts/test_lab_links.cjs
node scripts/test_site_search.cjs
python3 -B scripts/test_blog_validation.py
```

网络样例只用回环地址。串口回放使用内存字节、虚拟时钟与线程事件。Isaac Lab 的离线检查用替身验证导入顺序、异常传播和应用关闭，实际环境仍需单独启动验证。

下列命令把生产版和草稿预览分开，避免上一次生成的草稿文件影响结果。

```bash
work=$(mktemp -d)
hugo --minify --destination "$work/site"
python3 -B scripts/validate_blog.py --public "$work/site" \
    --python-snippets --structured-snippets --strict-math
node scripts/test_blog_filter.cjs "$work/site"
node scripts/test_geometry_practice.cjs "$work/site"
python3 -B scripts/test_site_assets.py --public "$work/site"

hugo --minify -D --destination "$work/drafts"
python3 -B scripts/validate_blog.py --public "$work/drafts" \
    --include-drafts --python-snippets --structured-snippets --strict-math
node scripts/test_blog_filter.cjs "$work/drafts" --include-drafts
```

用本地静态服务器提供 `"$work/drafts"`，`base` 指向它的回环地址，`port` 为独立 Chrome 的 CDP 端口。以下检查共用键盘焦点，按涉及的功能选择并依次运行。PDF 检查另需 Poppler 的 `pdftotext` 和 `pdfimages`。

```bash
node scripts/check_blog_discovery.cjs "$base" "$port" "$work/index" --include-drafts
node scripts/check_site_search.cjs "$base" "$port" "$work/search"
node scripts/check_experiment_index.cjs "$base" "$port" "$work/experiments" --drafts
node scripts/check_path_labs.cjs "$base" "$port" "$work/geometry"
node scripts/check_lab_links.cjs "$base" "$port" "$work/shared-links"
node scripts/check_geometry_practice.cjs "$base" "$port" "$work/workbook"
node scripts/check_article_review.cjs "$base" "$port" "$work/review"
node scripts/check_file_search.cjs "$base" "$port" "$work/names" --all
node scripts/check_article_files.cjs "$base" "$port" "$work/files" --all-articles
node scripts/check_blog_reading.cjs "$base" "$port" "$work/reading" --drafts --guide --figures --code
node scripts/check_article_pdfs.cjs "$base" "$port" "$work/pdf" --drafts
```

`check_lab_links.cjs` 会重复激活预设、改动参数、复制链接并检查浏览器后退行为。`check_geometry_practice.cjs` 从实验页下载 HTML，将测试标签页切换到离线模式，再用 `file://` 打开文件。它会导出 TXT 并用 Poppler 检查 A4 和 Letter 的每一页，确认同题的两组记录和解答都在一起。若已在独立目录安装固定版本的 axe-core 4.14.0，可追加 `--axe /path/to/axe.min.js`，分别检查原始页面和填写记录后的页面。

`check_site_search.cjs` 会在两个语言入口分别搜索“动手实验”，检查结果能否指向 `/experiments/`。`check_file_search.cjs` 检查文章索引的文件名匹配、跳转和原生定位。`check_article_files.cjs` 另外检查实际下载的字节、跳回正文和浏览器后退。后两个脚本默认使用样本，加上对应的全量参数可覆盖完整清单。

PDF 检查从桌面屏幕直接导出 Letter，从关闭脚本、放大文字的窄屏导出 A4。脚本比较案例、问答和验收段落的汉字序列，检查单题是否跨页、紧跟末题的验收段落是否与答案同页，以及导出后的折叠状态。

验收后紧邻的参考资料列表也会检查分页。某条引用被拆开或末两条不在同一页时，查看报告中的 `warnings` 和相应 PDF。汉字不足三个的条目列在 `manualReferences`，序号从 1 开始。数学排版、英文、数字和图像仍需抽查。

追加 `--keep` 可保留 PDF。末尾可选填 `docs/blog-editorial-review.json` 中的文章 ID。例如下面的命令只检查 C++ 三维栅格 A* 和 Lento 的大字 A4 样张。每轮使用新目录，防止覆盖已有样张。

```bash
samples=$(mktemp -d)
node scripts/check_article_pdfs.cjs "$base" "$port" "$samples" --a4 --keep 0 120
printf '%s\n' "$samples"
```
