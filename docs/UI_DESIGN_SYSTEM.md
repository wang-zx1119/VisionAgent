# VisionAgent Porcelain

## 色彩与主题

暖中性色构成首页、侧栏、编辑器与表面层。Mineral Blue 用于品牌标记、焦点、选中状态和主操作。点云和热力图在 Viewer 内部保留科学配色。

| Token | Porcelain Light | Porcelain Dark / Mineral |
| --- | --- | --- |
| Base | `#F7F4EE` | `#292A28` |
| Surface | `#FBFAF7` | `#333633` |
| Sidebar | `#F1EEE8` | `#232523` |
| Hover | `#F4F1EB` | `#303330` |
| Border | `#DEDAD2` | `#454943` |
| Strong border | `#C9C5BD` | `#697067` |
| Text | `#262521` | `#E9E7E1` |
| Secondary text | `#6E6A63` | `#B1B4AE` |
| Action | Mineral 600 `#4A6F92` | `#94B9DB` |
| Selected | `#E0E8F0` | `#36434A` |
| Success base | `#6E8B74` | `#7EAA91` |

Mineral 500 `#5D82A6` 是品牌主色，Mineral 300 `#A9C0D8` 是辅助色。正式按钮使用对比度更高的 600 色阶。默认浅色。设置支持深色或跟随系统，写入浏览器本地偏好。

## 字体与尺寸

品牌和展示标题使用 Newsreader 及 Noto Serif SC。界面与正文从 Windows Segoe UI、Microsoft YaHei UI 及系统字体中选择。参数、日志和键盘提示使用 Cascadia Mono 或 Consolas。字体资源由 Vite 打包，本地部署无需连接字体 CDN。中文采用固定 600 字重的简体 WOFF2。 [字体验收与许可](../THIRD_PARTY_NOTICES.md)

首页标题在桌面为 48 px，窄屏下到 30 px。正文和主输入 15 px，操作条、树和标签以 12–13 px 为主。小字号仅用于已编号的日志、量纲或状态栏。布局使用 4、8、12、16、24、32 px 间距和 6、10、14 px 圆角。

## 首页与工作区

- 首页主输入桌面宽度上限 840 px，空白态高度 154 px。独立的长宽约束令大屏保留稳定的视觉焦点。输入、媒体与示例入口位于中央内容列，下方可展开实际项目样例。
- 活动栏 47 px，Explorer 初始 232 px，Agent 初始 340 px，编辑区使用剩余空间。工作区保留来源文件、产物、历史、标签、分屏及可折叠输出。窄屏保留显式面板开关。
- 模型图按依赖层级排列。选中、运行、已完成、失败、已取消、已跳过以标签、图标和颜色组合表达。资源检查器使用运行时读数。
- 输入、行为控件、按钮及可拖动面板沿用共享主题。图像、视频、时间轴、PLY 和表格微调交互由既有 Viewer 保留。字面日志和检查点仍可读取，从键盘可操作主要控件。

## 组件与扩展

`/?components` 展示色板、按钮、焦点、禁用、状态、输入、附件、选项、标签和对话框。开发新组件时从 `porcelain.css` 引用语义 token。悬浮菜单与对话框可以加影，面板依靠层级、细分割线、留白和文字对比。避免发光、全屏渐变、过度圆形和只用颜色表示状态。

至少检查键盘焦点、可见错误文案、浅色及深色对比、窄屏侧栏切换、长文件名、缩放及 reduced motion。实际 Component Gallery 和多视口截图见 [视觉审查记录](UI_VISUAL_REVIEW.md)。

## Step 4 组件

Benchmark Viewer 沿用现有 Porcelain 图标栏、边线、字号及只读报表。首次加载、缺失报告、空筛选和原始 JSON 下载使用页面内状态。Agent 模型用量在对话内展开，区分输入、输出、缓存和估算。测试保留深浅主题、字体、窄屏面板和可键盘访问的组件页。 [工作区与媒体](README_DESIGN.md)
