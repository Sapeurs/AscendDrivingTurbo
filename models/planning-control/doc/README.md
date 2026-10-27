# nuScenes × nuPlan 讲解材料

用来说明本项目数据侧的两个来源：**nuScenes（看清世界）** 与 **nuPlan（开好车）**。
讲数据管线（README §15）时配合这里的内容，比对着代码解释省事。

| 文件 | 形态 | 用途 |
|---|---|---|
| `nuScenes与nuPlan快速理解.html` | 动画 + 真实数据查看器 | **对外讲解/演示**时放这个，单文件离线可开 |
| `nuScenes与nuPlan快速理解.md` | 纯文字讲稿 | 照着讲、摘段落贴进文档、diff 都方便；含讲解顺序建议 |
| `assets/` | 视频、查看器数据、相机图 | HTML 的依赖资源 |

两者内容一致：HTML 是视觉版，Markdown 是文字版（末尾多一节「和本模块的关系」与
「讲解顺序建议」，以及数字口径提醒）。

## 怎么打开 HTML

双击 HTML，或用任意浏览器打开：

```bash
# Windows
start doc/nuScenes与nuPlan快速理解.html
# 或
python -m http.server -d doc 8000    # 然后访问 http://localhost:8000/
```

页面是**单文件 + 相对资源**，不需要联网、不需要装任何依赖。直接 `file://` 打开即可，
只是用 `http.server` 打开时视频拖拽更顺。

## 页面结构（15 节）

| 段落 | 内容 |
|---|---|
| 一眼看懂 | 两者在自动驾驶链路里各管哪一环 |
| nuScenes | 传感器套件、6 相机布局、BEV 3D 框标注、真实数据逐帧查看器 |
| nuPlan | 规划器闭环路考的逻辑、四城市数据规模、场景挖掘、驾驶评分体系 |
| 并排对比 | 一个管「看」一个管「开」，以及 nuTonomy / Motional 的数据家族关系 |
| 动手玩 | 切换数据集，逐帧看 BEV 渲染（数据是真实的，见下） |
| 演进时间线 | 从「看清」到「开好」 |

## 内嵌的真实数据

「动手玩」里的两个查看器**不是合成演示**，是从本地 mini 数据集抽帧生成的真值：

| 查看器 | 来源 | 内容 |
|---|---|---|
| `VIEWER_NUSCENES` | nuScenes `v1.0-mini` scene-0061（Parked truck, construction, intersection） | 12 帧 × 6 相机图像 + BEV 3D 框，2 Hz |
| `VIEWER_NUPLAN` | nuPlan mini `2021.05.12.22.00.38_veh-35_01008_01518`（las_vegas） | 12 帧自车位姿 + 他车框 + 车道中心线，2 Hz |

坐标统一转到**自车坐标系**（自车在原点、x 向前、y 向左），与页面渲染器的 BEV 约定一致，
所以真实数据不会跑出画布。这与本模块 `make_window()` 的坐标约定相同（README §15.3）。

数据包是 `assets/viewer-data/<name>/data.js`，本质是一行
`window.VIEWER_NUSCENES = {...}`，在页面 `<body>` 之后、查看器脚本之前注入。

## 重新生成数据包

生成脚本 `make_dataset_pack.py` **不在本仓库**（留在原项目
`D:\PerJoker\code\nuscenes-nuplan-intro\`），因为它依赖本地数据集目录布局、
只在换数据时才用一次。需要重生成时在那边执行：

```bash
python make_dataset_pack.py --dataset nuscenes --root <nuScenes 根目录> --scene 0061 --frames 12
python make_dataset_pack.py --dataset nuplan   --root data/nuplan/raw --frames 12
```

脚本只用标准库 + numpy + Pillow，直接读 v1.0-mini 的 JSON 与 nuPlan 的
`sqlite3`（`.db`）/ GeoPackage（`.gpkg`），不依赖 nuscenes-devkit / nuplan-devkit。

## 体积

8.6 MB / 81 个文件，其中：

| 项 | 体积 | 说明 |
|---|---|---|
| 两段视频（mp4） | 4.9 MB | 官方介绍片与 nuScenes 实车片段，讲解时直接播 |
| 查看器数据（data.js） | 1.6 MB | 上表的两个真实数据包 |
| 相机图像（jpg） | 1.0 MB | nuScenes 12 帧 × 6 相机 |
| 页面本身（html） | 116 KB | 单文件，无外部 CDN 依赖 |
| 其余静态图 | 0.2 MB | 传感器布局图、视频封面 |

原项目的 `_shots/`（页面预览截图，约 4 MB）没有带过来——那是导出图片用的中间产物。
