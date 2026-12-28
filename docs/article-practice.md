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
- 修改学习阶段后，核对 `/learning-paths/` 中的实验入口和 `/experiments/` 返回该阶段的链接。两边的链接都应在脚本关闭时有效。
- 离线练习册由 `layouts/_partials/blog/geometry-practice.html` 生成，复用同目录的 `lento-camera.html`、`path-lab.html` 和 `slot-lab.html`，计算脚本和样式内嵌。修改控件时，同时检查正文的参数链接、离线记录和纸质解答。读者下载的是单个 `downloads/geometry-practice.html`，记录保存在当前标签页，刷新前可导出 TXT。
- 中英文首页共用技术文章、学习路线和动手实验的搜索内容。增加共用目录时，同步检查 `assets/json/search-data.json` 和 `scripts/validate_blog.py`，两个入口中的同一条记录应有相同的地址、标题、语言与章节。分别翻译的项目页仍用各自的地址。

## 两秒小车和 APG 练习包

可微仿真与 APG 两篇共用一份 `gradient-lab.zip`。修改 `scripts/package_gradient_lab.py` 列出的文件后，执行 `python3 -B scripts/package_gradient_lab.py` 同时刷新两篇的附件。用 `python3 -B scripts/package_gradient_lab.py --check --test` 对照解压内容并运行标准库示例。安装 PyTorch 后可加 `--torch` 检查 CPU 训练。

“到线与停车”和“刹车策略”分别使用 `cart-stop` 的 `arrival` 和 `brake` 模式。改动时运行 `node scripts/test_cart_lab.cjs`，并核对禁用脚本时的初始状态。练习包内的 [first-steps.html](site-reviews/2026-12-28-stopping/first-steps.html) 提供两页短版，打包时自动内嵌两幅小车插图。两页间的模型区别与核对数值见[短读路线](site-reviews/2026-12-28-stopping/short-course.md)。另有独立的 `comparison.html`，用来比较一次动作对 APG 和 PPO 的贡献。浏览器检查、数值差分方法和 MuJoCo 复算步骤见[两秒小车实验记录](site-reviews/2026-12-28-stopping/README.md)。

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
