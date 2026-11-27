# Porcelain 视觉审查

以本机 Step 2 实截 `var/step2-screens/home-light.png` 和用户提供的 Porcelain 设计参考为对照。Step 2 中心内容宽度上限是 695 px，入口文字左对齐。改版将主区域组织为居中的品牌标记、衬线标题、单句说明、输入区和快捷操作，并以浅暖色划分编辑器与辅助面板。

## 两轮修改

1. 首轮在 Edge 实拍首页浅深色与真实检测工作区。确认中文衬线和 840 px Composer 后，将工作区文件分为输入和输出，加大常用工具条及树文字，压缩 Agent 底部控件。窄屏侧栏改为可主动打开的覆盖面板。
2. 第二轮在各目标视口实拍，复审 Workflow、资源和组件。详情面板打开时原图会被裁剪，因此加入按画布尺寸重新 Fit View 和按父节点纵向位置布局。调整窄屏主操作对齐和 Gallery 状态间距，补验主题持久化、字体加载、实体节点和重跑。

## 实际尺寸

Edge 使用 100% 缩放。以下 CSS 视口由浏览器记录，所有视口的 DPR 和 VisualViewport 缩放均为 1。桌面输入框占主要工作区宽度的 72.6%、51.3% 和 36.9%。标题、输入和入口共同定位在中心。宽屏仍保持输入可读行宽。 [视口原始读数](step3-evidence/viewports.json)

| CSS viewport | 主区域宽度 px | 空白态 Composer 宽 × 高 px |
| --- | ---: | ---: |
| 1440 × 900 | 1157 | 840 × 154 |
| 1920 × 1080 | 1637 | 840 × 154 |
| 2560 × 1440 | 2277 | 840 × 154 |
| 860 × 720 | 645.6 | 576.8 × 154 |
| 460 × 760 | 423 | 391 × 175 |

## 实拍文件

文件均在本地 `var/step3-screens/`，由 Playwright 实际访问 Studio 生成。

- 首页 `home-light.png`、`home-dark.png`、`home-1920x1080.png`、`home-2560x1440.png`、`home-860x720.png`、`home-460x760.png`
- 视觉工作区 `image-detection.png`、`segmentation.png`、`depth.png`、`point-cloud.png`、`traffic.png`、`reconstruction.png`、`inspection.png`、`dataset.png`
- 计划与资源 `workflow.png`、`workflow-replan.png`、`resources-loaded.png`
- 设置、模型与设计系统 `settings.png`、`models.png`、`component-gallery-light.png`、`component-gallery-dark.png`
