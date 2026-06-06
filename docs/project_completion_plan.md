# XPBD 3D 倒水项目完成规划

## 1. 当前状态

项目已经完成从零件验证到轻量场景入口的第一轮收敛：

- CUDA-first Taichi 初始化和验证脚本已经存在。
- 已实现通用粒子状态、积分器、distance/density/contact constraints。
- 已实现 3D spatial hash 邻居搜索。
- 已实现 Taichi GGUI GPU 粒子渲染，并支持窗口实时保持。
- 已新增 XPBD-only 轻量场景层：
  - `Scene`
  - `XPBDSimulation`
  - `SceneConfig`
  - `EntityHandle`
  - `ParticleRange`
  - `FluidBlockSpec`
  - `StaticBoxColliderSpec`
- 已实现 phase-aware density，混合 scene 中非流体粒子不会参与流体密度约束。
- 已实现 scene-level 查询接口：
  - entity range
  - density error stats
  - contact stats
  - spatial hash stats
- 已实现第一版通用运动 box collider 和线性 controller。
- `fluid_box_3d` 已迁移到 `scene.step()`。
- 已实现第一版通用弹性开口盒：
  - procedural 粒子壳。
  - stretch distance constraints。
  - 二跳 bend-distance 稳定约束。
  - 可调 stretch/bend compliance。
  - build-time 贪心图着色，避免同色 distance constraint 共享粒子。
- 已实现第一版通用粒子-粒子流固接触：
  - phase-filtered pair contact。
  - XPBD 非穿透约束 `C = distance - radius_sum >= 0`。
  - contact compliance 可调。
  - CUDA Jacobi/atomic 累积位置修正，避免多接触同时直接写同一粒子。
- 已新增 `fluid_elastic_box_3d` example：一团 3D 流体从开口上方落入弹性盒子，并输出接触、密度、形变和 overflow 统计。

当前核心已经具备完整倒水实验所需的弹性容器和第一版流固耦合基础，但还不能认为最终倒水实验完成，因为还缺少旋转双容器场景、连续面/SDF 防漏接触和完整体积统计分析。

## 2. 完成路线

### 阶段 0：保存当前稳定点

目标：把当前轻量场景架构和文档状态提交为稳定基线。

必须完成：

- 提交当前 `Scene + XPBDSimulation` 架构改动。
- 提交 GGUI viewer 保持窗口改动。
- 提交文档更新。
- 保持 smoke tests 通过。

验收标准：

```powershell
python tests\smoke_scene_api.py
python tests\smoke_fluid_box.py
python tests\smoke_xpbd_chain.py
python tests\smoke_contact_box.py
python tests\smoke_particle_viewer.py
python -m compileall src tests
```

### 阶段 1：补齐通用场景能力

状态：第一版已实现。

目标：让 `Scene` 支持多个通用 entity 共存，而不是只适配单一 fluid block。

必须完成：

- phase-aware density：只有流体粒子参与流体密度约束。
- 多 entity particle ranges：每个 build 后对象都有稳定 `ParticleRange`。
- scene-level 查询接口：
  - 总粒子数。
  - entity range。
  - density error。
  - contact count / overflow。
  - spatial hash overflow。
- 保持核心命名不出现 `cup`、`water`、`pour`。

验收标准：

- 一个 scene 可以同时包含流体粒子、非流体粒子和静态 collider。
- 流体密度计算不把固体粒子错误计入 rest density。
- 新增 smoke test 覆盖 mixed phase scene。

### 阶段 2：动态/运动碰撞体

状态：第一版已实现。

目标：支持容器或边界随时间运动，为倒水的旋转动作做准备。

必须完成：

- 通用 kinematic transform 数据结构。
- 通用 controller 接口。
- 支持随时间变化的 box/halfspace 或 procedural collider。
- `XPBDSimulation.step()` 中加入 controller update 阶段。
- 接触生成使用当前帧 transform。

验收标准：

- 一个运动边界可以推动或约束粒子。
- controller 逻辑只处理通用 transform，不出现杯子专用逻辑。
- 接触统计保持可用。

### 阶段 3：通用弹性体

状态：第一版已实现。

目标：建立可以表达软/硬容器的通用 XPBD 弹性体能力。

必须完成：

- 粒子壳或粒子网格生成工具。已完成：`Scene.add_elastic_box(...)`。
- stretch distance constraints。已完成：相邻壳粒子 distance constraints。
- bending constraints 或 shape matching 稳定项。已完成第一版：二跳 bend-distance constraints，属于 lightweight bending approximation。
- 可调 compliance 参数。已完成：`stretch_compliance`、`bend_compliance`。
- 高刚度和低刚度对比示例。已完成：`tests/smoke_fluid_elastic_box.py` 对比硬/软盒形变量。

验收标准：

- 高刚度下弹性体近似刚体。已由硬盒位移较小的 smoke test 覆盖。
- 低刚度下弹性体明显变形但不数值爆炸。已由软盒位移更大的 smoke test 覆盖。
- 与解析或半解析测试做基本对比。已有 `elastic_static_3d` 单段 Hooke 平衡对比，弹性盒子本身暂用软硬参数对比。

### 阶段 4：流固耦合

状态：第一版已实现。

目标：让流体粒子与动态/弹性固体边界稳定交互。

必须完成：

- 流体粒子与固体边界的 contact constraints。已完成第一版：流体 phase 与弹性 phase 的粒子-粒子 radius contact。
- 固体粒子或动态 collider 对流体的非穿透约束。已完成：pair contact 同时修正两个粒子，静态/运动 box collider 仍保留。
- contact compliance 可调。已完成：`Scene.add_particle_pair_contact(..., compliance=...)`。
- CUDA 并行写冲突的受控处理和代码注释。已完成：pair contact 使用 Jacobi/atomic 累积，并在代码注释中说明是对 XPBD Gauss-Seidel 的受控近似。
- 与 XPBD 论文的 compliant constraint update 保持一致。已完成：pair contact 使用相同的 `alpha = compliance / dt^2` 和 `lambda` clamp 结构。

验收标准：

- 流体不会大量穿透容器壁。第一版低分辨率点-点壳接触仍可能漏粒子，后续需要粒子-面或 SDF contact 提升防漏。
- 软容器变形会影响流体运动。已能观察和输出软/硬盒形变差异。
- contact overflow、penetration、density error 均可输出。已完成：example 输出 pair contact overflow、最大 pair violation、density error。

### 阶段 5：3D 倒水场景

状态：第一版 3D 流固耦合组合场景已实现；完整双容器旋转倒水仍待实现。

目标：在 example 中组合完整倒水实验。

必须完成：

- 已完成前置验证场景：`fluid_elastic_box_3d`，流体块从开口上方落入弹性盒。
- 待完成：两个相同 procedural container。
- 待完成：源容器初始半填充 fluid block。
- 待完成：目标容器接收流体。
- 待完成：源容器由 controller 按 keyframe 旋转。
- 参数可切换：
  - 高刚度容器。
  - 低刚度容器。
- 待完成：实时 GGUI 粒子观察中的 phase 分色。

验收标准：

- 已能运行 3D 流体-弹性盒组合 example。
- 已能比较高刚度/低刚度容器形变差异。
- 待完成：能看到流体从源容器流入目标容器。
- 待完成：高刚度容器下倒水行为稳定。
- 待完成：低刚度容器下可以观察到变形、漏液或倾倒失败等差异。
- 场景代码位于 `src/examples/`，核心库不出现杯子/倒水专用命名。

### 阶段 6：体积与误差分析

目标：满足测试要求中“观察倒水前后水体积变化并解释原因”。

必须完成：

- 总流体粒子数统计。
- 理论体积：`particle_count * particle_volume`。
- 源容器区域粒子数。
- 目标容器区域粒子数。
- 外部泄漏区域粒子数。
- density error 统计。
- contact penetration 统计。
- CSV 输出。
- 关键曲线输出。

验收标准：

- 能输出倒水前、倒水后和过程中统计数据。
- 能区分：
  - 粒子数守恒意义下的体积。
  - 密度估计或可视化重建意义下的体积。
  - 由于压缩、迭代不足、接触漏检、估计方法导致的体积误差。

### 阶段 7：渲染与交付

目标：提供可观察、可复现实验结果。

必须完成：

- 实时窗口观察。
- 流体与容器粒子使用不同颜色。
- 硬杯/软杯对比运行参数。
- 保存帧序列或视频。
- README 中给出运行命令。

验收标准：

- 用户可以一条命令运行硬容器倒水。
- 用户可以一条命令运行软容器倒水。
- 输出目录包含统计 CSV 和可视化结果。

## 3. 最终完成定义

项目彻底完成时，应满足以下条件：

- 存在一个 3D XPBD 倒水 example。
- 运行后能看到半杯流体从一个容器倒入另一个容器。
- 容器弹性 compliance 可调。
- 高刚度和低刚度容器表现有可观察差异。
- 输出倒水前后体积、密度误差、泄漏和接触统计。
- 能解释体积变化的数值原因。
- 核心代码保持通用，不与杯子、液体或倒水场景锁死。
- 主要入口使用 Taichi CUDA，不静默 fallback 到 CPU。

## 4. 推荐下一步

下一步进入完整倒水前的防漏与控制阶段：

1. 实现粒子-面或 SDF contact，减少低分辨率粒子壳漏液。
2. 为 `GGUIParticleRenderer` 增加 phase 分色，观察流体/弹性盒交互。
3. 实现 keyframe/rotation controller，为双容器倒水做准备。
4. 基于现有 `add_elastic_box` 和 pair contact 组装 `pouring_cups_3d` 第一版。
