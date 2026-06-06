# CUDA Taichi XPBD 实现路线

## 1. 当前起点

项目当前已经具备：

- Git 仓库。
- 两篇 XPBD / unified particle 参考论文。
- 本地 Taichi API 文档。
- `AGENTS.md` 项目开发约定。
- CUDA-first 的 `verify_taichi.py` 环境验证脚本。
- 总体工程规划文档：`docs/3d_xpbd_simulation_plan.md`。
- XPBD 粒子状态、积分器、distance/density/contact constraints、3D spatial hash。
- Taichi GGUI 粒子渲染。
- 轻量 XPBD-only 场景层：`Scene + XPBDSimulation + Specs + ParticleRange`。
- phase-aware density，支持 fluid particles 与非 fluid particles 共存。
- 通用 scene-level stats：density、contact、spatial hash。
- 第一版 kinematic box collider 和 controller。
- 第一版通用弹性开口盒：procedural particle shell、stretch distance constraints、bend-distance 稳定项和可调 compliance。
- 第一版 phase-filtered 粒子-粒子 pair contact，用于流体粒子和弹性体粒子的非穿透耦合。
- `fluid_elastic_box_3d` example：流体块落入弹性盒，并输出接触、密度、形变和 overflow 统计。

当前阶段已经不再是从零搭建最小闭环，而是把已验证的底层模块收拢成可复用仿真入口，并开始补齐倒水所需的通用场景能力。外部示例应逐步从手写 solver loop 迁移到：

```python
scene = Scene(SceneConfig(...))
scene.add_fluid_block(...)
scene.add_static_box_collider(...)
scene.build()
scene.step()
```

这样倒水场景后续只负责组装 specs 和 controllers，不需要重复写每一步 XPBD 时序。

当前按用户选择先跳过粒子-面或 SDF contact，优先完成粒子壳版本的完整倒水控制：复用已有 pair contact、固体边界粒子密度支持、phase 分色渲染，并在 `src/examples/pouring_cups_3d/` 中用 example-level keyframe tilt driver 组装双容器倒水。后续若低分辨率漏粒子成为主要瓶颈，再补连续面或 SDF contact。

## 2. 实现原则

### 2.1 CUDA-first

所有主要仿真入口都应使用：

```python
ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
```

禁止在主路径中静默 fallback 到 CPU。CPU 只用于用户明确要求的调试、对照或降级实验。

### 2.2 新 Taichi API 先查文档

使用每个新的 Taichi API 前，先查：

```text
docs/taichi_api/
```

本地文档不够时，再查官方 Taichi 文档。不要凭记忆写 API。

### 2.3 核心代码保持通用

`src/xpbd/` 里不出现杯子、水、倒水等场景专用概念。核心库只处理：

- particle state
- body
- material
- constraint
- collision
- controller
- probe
- solver

杯子倒水只放在 `src/examples/pouring_cups_3d/`。

高层场景 API 采用 XPBD-only 轻量结构，不引入 Genesis 风格多 solver/coupler 体系：

```text
Scene            用户组装入口：add/build/step
XPBDSimulation   唯一步进器：调度 XPBD 子步、约束迭代、接触和邻居表
EntitySpec       build 前的对象描述
ParticleRange    build 后对象在全局 SimulationState 中的粒子范围
```

### 2.4 高频逻辑进入 Taichi kernel

Python 只负责：

- 配置加载。
- 场景组装。
- 初始化数据。
- 启动仿真。
- 低频输出。

这些逻辑必须放进 Taichi kernel：

- 积分。
- 约束求解。
- spatial hash。
- 邻居搜索。
- 密度计算。
- 接触生成。
- 接触求解。

## 3. 推荐目录骨架

第一阶段创建以下目录：

```text
src/
  xpbd/
    core/
      __init__.py
      state.py
      solver.py
      material.py
      config.py

    constraints/
      __init__.py
      distance.py
      density.py
      contact.py

    bodies/
      __init__.py
      particle_body.py
      fluid_body.py
      soft_body.py

    collision/
      __init__.py
      spatial_hash.py
      primitive.py

    render/
      __init__.py
      viewer.py

    analysis/
      __init__.py
      probes.py

  examples/
    xpbd_chain_3d/
      run.py
      config.yaml

    fluid_box_3d/
      run.py
      config.yaml

    pouring_cups_3d/
      run.py
      config.yaml

configs/
tests/
```

第一阶段可以先建空包和最小文件，不必一次实现所有模块。

## 4. Milestone 1: CUDA XPBD 粒子链

### 4.1 目标

实现一个最小 3D XPBD solver，用 distance constraints 模拟一串弹性粒子。

这个 milestone 是后续流体、软体、接触和流固耦合的基础。

### 4.2 必须实现

- CUDA Taichi 初始化。
- 粒子状态 field：
  - `x`
  - `x_prev`
  - `v`
  - `inv_mass`
- distance constraint field：
  - `i`
  - `j`
  - `rest_length`
  - `compliance`
  - `lambda`
- 外力积分。
- 预测位置。
- XPBD distance constraint projection。
- 速度回写。
- 简单输出或可视化。

### 4.3 求解流程

```text
for each substep:
  apply gravity
  predict positions
  reset lambdas
  for solver iteration:
    solve distance constraints
  update velocities
```

### 4.4 验收标准

- `python src/examples/xpbd_chain_3d/run.py` 可以运行。
- Taichi 输出显示 `arch=cuda`。
- 粒子链在重力下被约束拉住。
- 改变 compliance 后，链条软硬差异明显。
- 不使用 MPM。

## 5. Milestone 2: 通用数据布局

### 5.1 目标

把临时代码整理成可复用的 state / solver / constraint 数据布局。

### 5.2 需要确定的容量

Taichi CUDA 不适合完全动态的 Python 容器，所以需要预分配：

```text
max_particles
max_bodies
max_distance_constraints
max_density_constraints
max_contacts
max_neighbors_per_particle
max_grid_cells
```

### 5.3 验收标准

- 粒子链 example 使用通用 `SimulationState`。
- distance constraint 不再只写死在 example 中。
- 新 example 可以复用同一个 solver。

## 6. Milestone 3: Spatial Hash

### 6.1 目标

实现 3D uniform grid / spatial hash，用于流体邻居搜索和接触生成。

### 6.2 必须实现

- position 到 grid cell 的映射。
- cell particle count。
- cell particle list。
- 每个粒子的邻居查询。
- 邻居数量统计。

### 6.3 验收标准

- `fluid_box_3d` 中可以构建邻居表。
- 平均邻居数和最大邻居数可打印。
- 邻居搜索在 Taichi kernel 中完成。
- Python 不逐粒子遍历。

## 7. Milestone 4: 流体盒子测试

### 7.1 目标

实现 XPBD/PBF 风格密度约束，让一团 3D 粒子流体在静态盒子里稳定。

### 7.2 必须实现

- `FluidBody`。
- 规则区域采样流体粒子。
- Poly6 kernel 密度估计。
- Spiky kernel gradient。
- density constraint。
- 静态边界盒子碰撞。
- 粒子数和密度误差统计。

### 7.3 验收标准

- 流体在盒子中稳定。
- 总粒子数守恒。
- 平均密度误差可输出。
- 粒子不会大量穿过盒子边界。

## 8. Milestone 5: 通用接触约束

### 8.1 目标

建立接触约束系统，为后续流固耦合做准备。

### 8.2 必须实现

- 粒子-平面接触。
- 粒子-球或粒子-盒接触。
- contact compliance。
- 法向非穿透修正。
- 接触穿透深度统计。

### 8.3 验收标准

- 流体粒子不穿过静态边界。
- 接触残差可记录。
- contact constraint 可以独立于流体密度约束工作。

## 9. Milestone 6: 弹性容器

### 9.1 目标

实现一个通用 soft body，并用 procedural open container 作为测试资产。

### 9.2 必须实现

- 表面粒子生成。
- 容器底部和侧壁粒子。
- distance constraints。
- 可调 stretch compliance。
- 可选 bending constraints。
- 可选 shape matching 辅助稳定。

### 9.3 验收标准

- 高刚度参数下容器近似刚体。
- 低刚度参数下容器明显变形。
- 容器不应数值爆炸。
- 当前第一版已通过 `tests/smoke_fluid_elastic_box.py` 对比硬/软弹性盒形变量；弯曲稳定项采用二跳 distance constraints，后续可替换或补充真实 dihedral bending / shape matching。

## 9.4 当前实现记录

当前实现采用轻量 `ElasticBoxSpec`，由 `Scene.add_elastic_box(...)` 生成开口盒粒子壳。内部约束全部仍是 XPBD distance constraints：

- 一跳邻边：stretch constraints。
- 表面对角线：shear 稳定。
- 二跳邻边：bend-distance 稳定，属于对薄壳 bending 的工程近似。

build 阶段使用贪心图着色，为 distance constraints 分配 color batch，避免同一 batch 中两个约束写同一个粒子。该处理保持了 XPBD distance update 的公式，只改变 CUDA 并行调度。

## 10. Milestone 7: 倒水场景

### 10.1 目标

组合两个容器和一团流体，实现 3D 倒水实验。

### 10.2 必须实现

- 两个相同容器。
- 源容器初始半填充流体。
- 目标容器接收流体。
- keyframe / transform controller 驱动源容器旋转。
- 流体与容器接触。
- 硬容器和软容器参数切换。

### 10.3 验收标准

- 流体能从源容器进入目标容器。
- 可以调节容器弹性系数。
- 软容器下能看到形变影响倒水行为。
- 可以导出视频或帧序列。

### 10.4 前置场景

完整双容器倒水之前，当前已经新增 `src/examples/fluid_elastic_box_3d/run.py`：

```powershell
python src\examples\fluid_elastic_box_3d\run.py
python src\examples\fluid_elastic_box_3d\run.py --stretch-compliance 1e-5 --bend-compliance 1e-4
```

该场景验证三件事：

- 流体 density constraints 可以和弹性体 distance constraints 共存。
- phase-filtered pair contact 可以生成流固非穿透约束。
- 软盒比硬盒产生更大形变。

当前限制：接触是点粒子壳接触，不是连续面接触；低分辨率下仍可能漏粒子。按当前开发决策，先跳过粒子-面或 SDF contact，新增 `src/examples/pouring_cups_3d/run.py` 验证粒子壳版本的双容器倒水；后续如果漏粒子影响实验结论，再回到连续接触能力。

## 11. Milestone 8: 实验统计

### 11.1 目标

满足测试要求中的体积变化观察和解释。

### 11.2 必须实现

- 总流体粒子数。
- 理论体积：`N * particle_volume`。
- 左容器区域粒子数。
- 右容器区域粒子数。
- 外部区域粒子数。
- 密度误差。
- 接触穿透统计。
- CSV 输出。
- 曲线图输出。

### 11.3 验收标准

- 能比较倒水前和倒水后的流体体积。
- 能区分粒子数体积和可视/估计体积。
- 能解释体积变化来自数值压缩、约束迭代不足、接触漏检或估计误差。

## 12. 第一批代码任务

建议下一次开始实现时，直接做这批任务：

1. 创建 `src/xpbd/` 和 `src/examples/xpbd_chain_3d/` 目录。
2. 实现 CUDA 初始化工具。
3. 实现 `SimulationState`。
4. 实现 distance constraint 的 Taichi field。
5. 实现 `XPBDSolver` 的最小 step。
6. 实现 `xpbd_chain_3d/run.py`。
7. 运行并记录输出。
8. 提交 Milestone 1。

## 13. 不要过早做的事情

先不要做：

- 外部 3D 杯子模型。
- 高质量透明水渲染。
- Blender 离线渲染。
- 完整 UI。
- 多材料复杂系统。
- 复杂摩擦。
- 高分辨率粒子数。

原因是这些都依赖 XPBD solver、spatial hash 和 contact 系统先稳定。

## 14. 下一步的最小成功画面

第一个真正成功的画面不是倒水，而是：

```text
一串 3D 粒子在 CUDA Taichi 中被 XPBD distance constraints 稳定拉住，
并且 compliance 改变时软硬行为明显变化。
```

这个画面出现后，再进入流体和容器。否则直接做倒水会把 solver、碰撞、流体、渲染和场景控制的问题全部混在一起。
