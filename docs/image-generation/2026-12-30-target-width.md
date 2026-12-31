# 高分区的宽度与投球落点

这张图用于[解析策略梯度 APG](../../content/posts/robotics/dynamics/analytic-policy-gradient/index.md)的“高分区收窄，哪种估计更稳？”一节。上下两条靶带的中线对齐，两颗球在中线右侧同一位置。上图颜色变化平缓，下图深浅变化集中在一条窄带中。图只帮助辨认得分随落点变化的方式。半径、得分和梯度标准误可以用 [target_width.py](../../content/posts/robotics/dynamics/analytic-policy-gradient/target_width.py) 复算。

2026 年 12 月 30 日用内置 ImageGen 从文字生成，采用首张。核对两条靶带的朝向、中线、落球位置和色带的宽窄。保留 1672 × 941 完整画幅，用 FFmpeg 单线程、libwebp 质量 90 转换格式。

- 原始 PNG 的 SHA-256 为 `d5429ffa5f7847e0835155163932923d4b72172a457402d1a43fdf0b954277e4`。
- [target-width.webp](../../content/posts/robotics/dynamics/analytic-policy-gradient/assets/target-width.webp) 的 SHA-256 为 `e54434ab8f399d3371964a5cb1cc975b1b936f66066b019fa7f9d4da3bb40927`。
