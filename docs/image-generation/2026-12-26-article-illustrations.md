# 动力学文章的插图来源

原有插图只更新了图注和编号，新增的两幅开场图见文末。以下五幅 WebP 均为既有 ImageGen 概念插图，保存在 `content/posts/robotics/dynamics/` 各文章的 `assets/` 目录。图中位置、间距与轨迹不提供测量数据。

## 可微仿真与解析策略梯度

两幅图于 2026 年 12 月 24 日生成，原始 PNG 用 FFmpeg 转为 WebP，质量参数为 90。以下记录生成意图，便于后续维护。

- `differentiable-simulation/assets/bounce.webp` 用测量网格和右侧相机交代观测条件。左侧橙色球影向下，右侧青色球影向上，表现一次碰撞的两个运动阶段。
- `analytic-policy-gradient/assets/apg-ppo.webp` 以四旋翼穿越橙色圆环为共同任务。一侧画出沿航迹回传的箭头，另一侧呈现多条采样轨迹。配图用来区别训练信号的来源。

两篇文章的曲线、算例和复核命令见[数值实验记录](../site-reviews/2026-12-24-gradient-labs/README.md)。

## NeuralActuator

`neural-actuator/assets/` 中的 `contact-cover.webp`、`single-joint-load-illustration.webp` 和 `nad-teleoperation-illustration.webp` 依次展示夹爪接触测力台、单关节悬挂负载和主从臂遥操作。三图的[生成提示词](../site-reviews/2026-11-26-neuralactuator-imagegen/prompts.md)沿用原记录。

## 两秒小车

2026 年 12 月 26 日用内置 ImageGen 生成两幅小车插图。第二张以第一张为外观参考。两幅原图都用 FFmpeg 以质量参数 90 转为 WebP，保持原始画幅。文中的位置、速度和梯度由独立的解析算例和交互控件给出。

### `differentiable-simulation/assets/cart-speed.webp`

Wide landscape 16:9 editorial illustration for a first physics lesson. Clean white background, precise thin dark-blue rounded outlines, pastel cyan and blue fills, warm orange accents, subtle technical 3D shading, very legible at phone size. A charming low-profile blue physics lab cart with two dark rubber wheels seen in side view and a small white stripe, rolls to the right on a straight silver laboratory track extending from the left edge to the right, tiny short motion streaks behind it. The one cart is at about 46 percent across, a single bright orange triangular pennant on a slender grey pole marks the target farther to its right at about 79 percent, with a very clear empty gap between cart and flag. A small charcoal high-speed camera above and to left, lens aimed toward the track, gives the context of measuring the cart's position at one instant. Simplified believable laboratory equipment. The cart is the largest subject. White negative space, restrained understated scientific publication aesthetic. No text of any kind, no symbols, no digits, no arrows, no ticks, no labels, no graph, no logo, no borders, no people, no ghost duplicates. Not a photo.

### `analytic-policy-gradient/assets/cart-feedback.webp`

Create the companion illustration for the second lesson on feedback. Use the provided image as design reference for the blue low wheeled dynamics cart, slim silver linear track, white background, blue and white clean educational illustration style and orange target pennant. In this image remove the separate camera and stand completely. Zoom in moderately on the cart and the target so they fill the central band, keeping a wide 16:9 landscape composition and a clear empty gap. Same single blue cart at the left, now with a small mint green electronics board neatly mounted on its roof, and a compact optical distance sensor with a dark circular aperture facing horizontally right. Same single target flag on the right. Mount a small upright, flat, opaque pale-orange rectangular target plate just below the pennant on its slim flagpole at exactly the sensor height. A single thin dotted teal horizontal line, perfectly level from the front of the optical sensor to the center of the target plate, shows the measured distance. No other rays. Precise dark blue outlines, simple convincing machined forms with rounded corners, soft contact shadows. No text, no digits, no arrows, no symbols, no charts, no duplicate cart, no detached parts, no frames. Keep the same quiet white margins.
