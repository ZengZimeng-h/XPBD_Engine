# 3D XPBD 流固耦合仿真工程规划文档

## 1. 项目目标

本项目目标是实现一个基于 XPBD 的 3D 通用物理仿真框架，并在此基础上完成一个流固耦合倒水实验：

- 一个容器中装有半杯流体。
- 源容器按预设轨迹倾倒。
- 流体进入另一个相同容器。
- 容器不是完全刚体，而是高刚度弹性体。
- 容器弹性系数可调，用于观察软容器下的倒水现象。
- 统计倒水前后流体体积、质量、密度误差和泄漏情况。

工程设计上，核心代码不应与“杯子”或“水”锁死。杯子倒水只是一个 example / benchmark，核心框架应能扩展到其他 XPBD 仿真场景，例如 dam break、软体碰撞、布料、果冻、颗粒材料、流体与软体交互等。

## 2. 参考算法

项目主要基于以下两篇工作：

1. Macklin et al., Unified Particle Physics for Real-Time Applications.
   - 本地文件：`papers/Macklin_2014_Unified_Particle_Physics_for_Real-Time_Applications.pdf`
2. Macklin et al., XPBD: Position-Based Simulation of Compliant Constrained Dynamics.
   - 本地文件：`papers/Macklin_Muller_Chentanez_2016_XPBD_Position-Based_Simulation_of_Compliant_Constrained_Dynamics.pdf`

核心思想：

- 使用粒子表示不同类型的物理对象。
- 使用约束统一描述流体、弹性体、接触和耦合。
- 使用 XPBD 的 compliance 参数控制约束软硬程度。
- 使用迭代式约束投影推进仿真。
- 避免继续沿用 MPM 的网格-粒子传输流程。

### 2.1 实现与开发约束

本项目仿真核心代码以 Taichi 作为主要实现语言/runtime，并以 CUDA 作为必需后端。Python 可以用于配置加载、场景组装、数据导出和实验脚本，但高频仿真逻辑应优先放入 Taichi field、kernel 和 data-oriented 结构中实现。

当前环境已通过 `verify_taichi.py` 验证：

```text
Taichi version: 1.7.4
Python: 3.11.14
Backend: CUDA
```

验证脚本和主要仿真入口应显式使用 CUDA，并关闭静默 fallback：

```python
ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
```

CPU 后端不作为正常开发目标。只有在用户明确要求 CPU fallback、对照实验或调试基线时，才增加 CPU 路径。

使用任何新的 Taichi API 前，必须先确认该 API 在当前可用文档中存在并适用于目标版本。优先查本地离线官方文档：

```text
docs/taichi_api/
```

本地文档说明：

```powershell
Get-Content docs\taichi_api\README.txt -Encoding UTF8
```

如果本地文档不足，再查官方 Taichi 文档。不要仅凭记忆假设某个 Taichi API 存在。涉及新 API 的实现，应在代码评审或提交说明中能说明 API 来源。

算法设计以已下载的两篇论文为主。XPBD solver、compliance 更新、密度约束、弹性约束、接触约束和流固耦合都应先从论文中的统一约束思想出发，再结合 Taichi 的数据布局落地。除非明确做对比实验，否则不继续使用 MPM 作为主求解器。

## 3. 总体架构

推荐项目结构如下：

```text
taichi_xpbd/
  AGENTS.md

  assets/
    raw/
    processed/
    generated/

  configs/
    pouring_cups_3d.yaml
    soft_container.yaml
    rigid_container.yaml
    dam_break_3d.yaml

  docs/
    3d_xpbd_simulation_plan.md
    taichi_api/

  papers/
    Macklin_2014_Unified_Particle_Physics_for_Real-Time_Applications.pdf
    Macklin_Muller_Chentanez_2016_XPBD_Position-Based_Simulation_of_Compliant_Constrained_Dynamics.pdf

  outputs/
    runs/
    videos/
    plots/
    caches/

  src/
    xpbd/
      core/
      constraints/
      bodies/
      collision/
      geometry/
      scene/
      controllers/
      render/
      analysis/
      io/

    examples/
      pouring_cups_3d/
      dam_break_3d/
      soft_container_test/

  tests/

  verify_taichi.py
```

核心原则：

- `src/xpbd/` 是可复用仿真库。
- `src/examples/pouring_cups_3d/` 是具体倒水实验。
- 核心模块不出现 `cup`、`water`、`pour` 等场景专用概念。
- 场景层可以出现 `source_container`、`target_container`、`fluid` 等实验概念。
- Taichi API 的使用必须经过本地或官方文档确认。
- Taichi runtime 默认目标是 CUDA，不能静默退回 CPU。
- `papers/` 下的两篇论文是算法设计的主要依据。

### 3.1 轻量 XPBD-only 场景层

本项目可以参考 Genesis 的 `Scene/add_entity/build/step` 使用体验，但不照搬其多 solver、多 coupler、大型 material/morph/options 体系。当前项目只有 XPBD 一个主求解器，因此场景层保持轻量：

```text
Scene
  用户组装入口，负责收集 specs、build 全局 state、对外提供 step。

XPBDSimulation
  唯一仿真步进器，负责调度 XPBD 子步、邻居搜索、接触生成、约束迭代和速度回写。

EntitySpec
  build 前的对象描述，例如 FluidBlockSpec、ParticleLatticeSpec、StaticBoxColliderSpec。

ParticleRange
  build 后对象在全局 SimulationState 中的连续粒子范围，用于分析、渲染和后续控制。
```

第一版场景 API 的目标是：

```python
scene = Scene(SceneConfig(...))
scene.add_fluid_block(...)
scene.add_static_box_collider(...)
scene.build()
scene.step()
```

`Scene` 只做装配，`XPBDSimulation` 只做调度，具体 XPBD 公式仍保留在 `constraints/` 和 `collision/` 等底层模块里。倒水实验后续通过 specs/controllers 组合出来，核心层仍不出现杯子或水的专用命名。

当前轻量场景层已经支持：

- fluid particle 与非 fluid particle 共存。
- density constraints 按 phase 过滤，只作用于流体粒子。
- 静态 box collider。
- 第一版 kinematic box collider。
- controller 在每个 XPBD substep 前更新通用 transform。
- scene-level density/contact/spatial hash stats。
- 第一版 procedural elastic open box：
  - 粒子壳。
  - stretch distance constraints。
  - 表面对角线 shear constraints。
  - 二跳 bend-distance 稳定约束。
  - 可调 `stretch_compliance` / `bend_compliance`。
- 第一版 phase-filtered particle-pair contact：
  - 用于流体粒子和弹性体粒子的非穿透耦合。
  - 使用 XPBD compliant constraint update。
  - CUDA 中采用 Jacobi/atomic 累积修正，避免多接触同时写同一粒子。
- `fluid_elastic_box_3d` 3D 前置场景：流体块落入弹性盒，输出 pair contact、density error、elastic displacement 和 overflow stats。

## 4. 模块职责

### 4.1 core

`core` 是最底层的通用仿真基础设施。

建议文件：

```text
src/xpbd/core/
  state.py
  solver.py
  material.py
  constraint.py
  body.py
  config.py
  math.py
  registry.py
```

职责：

- 管理粒子状态。
- 管理仿真步进。
- 定义 body、constraint、material 的基础接口。
- 提供统一配置和单位约定。
- 提供基础数学工具。

核心数据：

```python
positions
prev_positions
velocities
inv_masses
phases
materials
```

其中 `phases` 用于区分不同 body 或碰撞过滤组，不代表具体的杯子或水。

### 4.2 bodies

`bodies` 管理不同物理对象的通用表达。

建议文件：

```text
src/xpbd/bodies/
  particle_body.py
  fluid_body.py
  soft_body.py
  rigid_body.py
  kinematic_body.py
```

职责：

- 定义 body 的粒子集合。
- 定义 body 的材质。
- 生成 body 内部约束。
- 提供 body 与全局 state 的映射关系。

注意：

- `FluidBody` 是通用流体粒子体，不等于水。
- `SoftBody` 是通用弹性体，不等于杯子。
- `RigidBody` 可以用于刚性容器、搅拌器、地面等。
- `KinematicBody` 用于受动画或控制器驱动的物体。

### 4.3 constraints

`constraints` 是 XPBD 的核心扩展点。

建议文件：

```text
src/xpbd/constraints/
  base.py
  distance.py
  bending.py
  volume.py
  density.py
  contact.py
  friction.py
  shape_matching.py
  attachment.py
```

每个约束应支持统一接口：

```python
class Constraint:
    def prepare(self, state, dt):
        pass

    def project(self, state, dt):
        pass

    def reset_lagrange_multiplier(self):
        pass
```

XPBD 约束投影形式：

```text
alpha_tilde = compliance / dt^2
delta_lambda = (-C(x) - alpha_tilde * lambda) /
               (sum_i w_i |grad_i C|^2 + alpha_tilde)
delta_x_i = w_i * grad_i C * delta_lambda
lambda += delta_lambda
```

约束类型：

- `DistanceConstraint`：弹性边、结构保持。
- `BendingConstraint`：薄壳弯曲。
- `VolumeConstraint`：tet 或封闭软体体积保持。
- `DensityConstraint`：流体近似不可压缩。
- `ContactConstraint`：非穿透接触。
- `FrictionConstraint`：接触切向摩擦。
- `ShapeMatchingConstraint`：刚性或近刚性簇。
- `AttachmentConstraint`：点到目标或点到刚体的绑定。

### 4.4 collision

3D 粒子数量较多，碰撞和邻居搜索必须独立成模块。

建议文件：

```text
src/xpbd/collision/
  spatial_hash.py
  broadphase.py
  narrowphase.py
  primitive.py
  sdf_collider.py
  mesh_collider.py
  contact_generator.py
```

职责：

- 构建 uniform grid / spatial hash。
- 查询粒子邻居。
- 生成粒子-粒子、粒子-面、粒子-SDF 接触。
- 支持碰撞过滤。
- 生成 contact constraints。

推荐第一版：

- 流体邻居搜索：uniform spatial hash。
- 容器碰撞：SDF collider 或三角面近似。
- 软体容器：容器粒子与流体粒子之间做半径接触。

后续增强：

- 连续碰撞检测。
- 更准确的粒子-三角面接触。
- BVH 加速。
- 摩擦和粘附。

### 4.5 geometry

3D 场景对几何预处理依赖较重。

建议文件：

```text
src/xpbd/geometry/
  mesh.py
  sampling.py
  sdf.py
  voxel.py
  tetrahedralize.py
  procedural.py
```

职责：

- 读取 OBJ / GLTF / PLY mesh。
- 生成 procedural container。
- 对 mesh 进行缩放、居中、法线修复。
- 生成 SDF。
- 从体积区域采样流体粒子。
- 从表面或体积采样软体粒子。
- 生成 tet mesh 或 shell 约束拓扑。

倒水 demo 的容器可以先 procedural 生成，避免外部模型清理成本。

第一版容器建议：

- 圆柱形或方形开口容器。
- 由表面粒子和结构边组成。
- 底部封闭，顶部开口。
- 支持调节壁厚、粒子间距、高度、半径。

### 4.6 scene

`scene` 负责组合通用对象，而不是实现物理细节。

建议文件：

```text
src/xpbd/scene/
  scene.py
  builder.py
  loader.py
```

职责：

- 管理 body、collider、constraint、controller、probe。
- 从配置文件构建仿真。
- 提供统一初始化和运行入口。

场景不应直接实现 XPBD 约束投影。

### 4.7 controllers

控制器用于外部驱动，不放进 solver。

建议文件：

```text
src/xpbd/controllers/
  base.py
  gravity.py
  keyframe.py
  transform.py
  emitter.py
```

职责：

- 施加重力。
- 驱动 kinematic body。
- 控制源容器倾倒轨迹。
- 可选地发射粒子或删除粒子。

倒水场景中的倾倒动作应由 `KeyframeController` 或 `TransformController` 表达。

### 4.8 render

渲染模块和物理状态解耦。

建议文件：

```text
src/xpbd/render/
  viewer.py
  debug_draw.py
  surface.py
  offline.py
  camera.py
```

职责：

- 实时查看粒子、约束和碰撞体。
- 渲染流体粒子。
- 可选进行流体表面重建。
- 渲染软体容器 mesh。
- 导出图片、视频或序列帧。

第一版渲染建议：

- 使用 Taichi GUI / GGUI 做粒子和简单 mesh 预览。
- 流体用蓝色球粒子。
- 容器用半透明粒子/边/mesh。
- 后续再考虑 Blender 离线渲染。

### 4.9 analysis

测试要求中包含倒水前后流体体积变化分析，因此分析模块应从一开始设计。

建议文件：

```text
src/xpbd/analysis/
  probes.py
  metrics.py
  volume.py
  logger.py
  plots.py
```

职责：

- 记录总质量。
- 记录总流体粒子数。
- 估计流体体积。
- 统计指定区域内粒子数量。
- 估计左容器、右容器和外部区域的流体量。
- 记录平均密度误差。
- 记录约束残差。
- 输出 CSV 和曲线图。

推荐 probes：

```text
MassProbe
ParticleCountProbe
RegionCountProbe
DensityErrorProbe
ConstraintResidualProbe
VolumeEstimateProbe
```

体积估计建议同时保留两类指标：

1. 粒子数守恒体积：
   ```text
   V = N * particle_volume
   ```
   该值理论上守恒，适合检查粒子丢失。

2. 密度/表面估计体积：
   ```text
   V = occupied_voxel_count * voxel_volume
   ```
   该值更接近可视体积，但会受采样分辨率、自由表面、密度误差影响。

### 4.10 io

建议文件：

```text
src/xpbd/io/
  mesh_loader.py
  cache.py
  export.py
  checkpoint.py
```

职责：

- 加载 mesh 和配置。
- 缓存 SDF、采样点、拓扑。
- 导出仿真状态。
- 保存 checkpoint。

## 5. XPBD 仿真流程

单步仿真建议流程：

```text
1. controller pre_step
2. apply external forces
3. predict positions
4. update spatial hash
5. generate contacts and neighbor lists
6. reset or warm-start lambdas
7. solve constraints for N iterations
   7.1 fluid density constraints
   7.2 solid internal constraints
   7.3 contact constraints
   7.4 coupling constraints
8. update velocities from position delta
9. apply damping / velocity correction
10. controller post_step
11. collect analysis probes
12. render or export frame
```

伪代码：

```python
for frame in range(num_frames):
    for substep in range(substeps):
        scene.controllers.pre_step(state, dt)

        solver.apply_forces(state, dt)
        solver.predict_positions(state, dt)

        collision.update_spatial_hash(state)
        contacts = collision.generate_contacts(state, scene.colliders)
        constraints.set_dynamic_contacts(contacts)

        solver.solve_constraints(state, constraints, dt, iterations)
        solver.update_velocities(state, dt)
        solver.apply_velocity_damping(state, dt)

        scene.controllers.post_step(state, dt)
        scene.analysis.sample(state, frame, substep)

    renderer.draw(state)
```

## 6. 通用抽象设计

### 6.1 Material

材料不应绑定具体物体名称。

示例：

```python
Material(
    name="nearly_incompressible_fluid",
    density=1000.0,
    particle_radius=0.015,
    density_compliance=1e-8,
    viscosity=0.02,
)

Material(
    name="stiff_elastic_shell",
    density=1200.0,
    stretch_compliance=1e-9,
    bend_compliance=1e-7,
    contact_compliance=0.0,
    damping=0.02,
)
```

### 6.2 Body

通用 body 接口：

```python
class Body:
    def add_to_state(self, state):
        pass

    def create_constraints(self):
        pass

    def create_collision_proxy(self):
        pass
```

场景代码可以这样组合：

```python
fluid_body = FluidBody(...)
source_container = SoftBody(...)
target_container = SoftBody(...)

scene.add_body(fluid_body)
scene.add_body(source_container)
scene.add_body(target_container)
```

### 6.3 Constraint

solver 只依赖抽象约束接口，不依赖具体约束类型。

```python
class XPBDSolver:
    def solve_constraints(self, state, constraints, dt):
        for _ in range(self.iterations):
            for constraint in constraints:
                constraint.project(state, dt)
```

### 6.4 Probe

分析系统也应通用。

```python
class Probe:
    def sample(self, state, t):
        pass
```

倒水实验只是配置了若干 probe：

```python
scene.add_probe(ParticleCountProbe(body=fluid))
scene.add_probe(RegionCountProbe(body=fluid, region=target_container_region))
scene.add_probe(DensityErrorProbe(body=fluid))
```

## 7. 倒水场景设计

倒水场景只放在 example 中。

建议路径：

```text
src/examples/pouring_cups_3d/
  run.py
  scene.py
  config.yaml
  cup_geometry.py
  README.md
```

尽管文件名中可以出现 `cup`，但这属于示例层，不属于核心库。

场景内容：

- 创建两个相同开口容器。
- 左容器初始装入半体积流体。
- 右容器固定或低速可动。
- 左容器由控制器驱动旋转。
- 容器材质参数可调。
- 流体材质参数可调。
- 记录倒水过程数据。

源容器控制：

```text
t = 0.0s - 0.5s: 静置稳定
t = 0.5s - 2.0s: 逐渐旋转
t = 2.0s - 4.0s: 保持倾倒角
t = 4.0s - 5.0s: 可选回正
```

实验变量：

- 容器 stretch compliance。
- 容器 bend compliance。
- 流体 density compliance。
- solver iterations。
- particle radius。
- substeps。

## 8. 流固耦合设计

流固耦合应通过通用 contact / coupling constraints 实现。

第一版建议：

- 流体粒子与软体容器粒子进行半径接触。当前第一版已实现为 phase-filtered particle-pair contact。
- 容器表面粒子形成三角面或边界壳。
- 接触约束同时修正流体和容器粒子。当前 pair contact 已按 inverse mass 分配修正。
- 修正量根据 inverse mass 分配。
- 容器刚度由内部 stretch/bend constraints 控制。

接触约束形式：

```text
C(x) = distance(p_i, p_j) - r_i - r_j >= 0
```

如果穿透：

```text
C(x) < 0
```

则生成非穿透修正。

增强版本：

- 流体粒子对容器三角面的 signed distance contact。
- 容器内部使用 SDF 防漏。
- 添加摩擦约束。
- 添加双向压力耦合。

当前限制：

- 点粒子壳接触不是连续面接触，低分辨率下会出现漏粒子。
- pair contact 为 CUDA 并行使用 Jacobi/atomic 累积修正，不是完全串行 Gauss-Seidel。
- 完整倒水前应优先实现粒子-三角面或 SDF contact，用于减少容器壁和底面的漏液。

## 9. 流体模型设计

流体采用 PBF/XPBD 风格的密度约束。

每个流体粒子的约束：

```text
C_i = rho_i / rho_0 - 1 = 0
```

密度估计：

```text
rho_i = sum_j m_j W(x_i - x_j, h)
```

建议实现：

- Poly6 kernel 用于密度估计。
- Spiky kernel gradient 用于约束梯度。
- 使用 spatial hash 查找邻居。
- 使用 density compliance 控制可压缩性。
- 使用 XSPH 或 vorticity confinement 作为后续增强。

第一版目标：

- 能在静态盒子中保持体积和稳定自由表面。
- 能在倾倒时流动。
- 不追求工业级流体表面质量。

## 10. 弹性容器设计

容器是高刚度弹性体，不直接写成刚体。

第一版建议使用薄壳粒子模型：

- 容器壁由表面粒子组成。
- 邻近粒子之间添加 distance constraints。
- 网格三角面之间添加 bending constraints。
- 底部和侧壁封闭，顶部开口。
- 可选添加 shape matching，提高整体稳定性。

材质参数：

```text
stretch_compliance: 控制拉伸软硬
bend_compliance:    控制弯曲软硬
damping:            控制振荡
thickness:          控制碰撞半径或壳厚
```

刚杯子：

```text
stretch_compliance = 1e-9 到 1e-10
bend_compliance    = 1e-8 到 1e-9
```

软杯子：

```text
stretch_compliance = 1e-5 到 1e-7
bend_compliance    = 1e-4 到 1e-6
```

具体数值需根据粒子尺度、dt 和迭代次数调参。

当前第一版实现：

- `Scene.add_elastic_box(...)` 生成方形开口弹性盒。
- 底部可固定为零 inverse mass，用于稳定接水测试。
- 一跳邻边使用 stretch distance constraints。
- 表面对角线用于 shear 稳定。
- 二跳邻边作为 bend-distance 稳定项，后续可替换为 dihedral bending 或 shape matching。
- build 阶段对 distance constraints 做贪心图着色，同色约束不共享粒子，避免 CUDA 并行写冲突。

验证入口：

```powershell
python src\examples\fluid_elastic_box_3d\run.py
python tests\smoke_fluid_elastic_box.py
```

## 11. 资产处理流程

第一阶段建议 procedural 生成容器，减少不确定性。

流程：

```text
1. 输入容器参数：半径、高度、壁厚、粒子间距。
2. 采样圆柱壳表面粒子。
3. 采样底部粒子。
4. 生成三角拓扑或邻接边。
5. 生成 stretch constraints。
6. 生成 bending constraints。
7. 缓存 processed asset。
```

后续如果使用外部 3D 模型：

```text
1. raw mesh 放入 assets/raw/
2. 修复法线和非流形问题。
3. 缩放到仿真单位。
4. 生成 SDF 或表面采样。
5. 生成约束拓扑。
6. 缓存到 assets/processed/
```

## 12. 配置系统

建议使用 YAML 管理实验参数。

示例：

```yaml
simulation:
  dt: 0.004
  substeps: 2
  iterations: 8
  gravity: [0.0, -9.81, 0.0]

fluid:
  particle_radius: 0.015
  rest_density: 1000.0
  density_compliance: 1.0e-8
  viscosity: 0.02

container:
  radius: 0.35
  height: 0.65
  thickness: 0.03
  particle_spacing: 0.025
  stretch_compliance: 1.0e-9
  bend_compliance: 1.0e-8
  damping: 0.03

scene:
  source_position: [-0.45, 0.4, 0.0]
  target_position: [0.45, 0.0, 0.0]
  fill_ratio: 0.5

pouring:
  start_time: 0.5
  end_time: 2.0
  max_angle_degrees: 105

output:
  run_name: pouring_cups_3d_stiff
  save_video: true
  save_csv: true
```

## 13. 实验与验证指标

必须记录：

- 总流体粒子数。
- 理论流体体积。
- 左容器区域内流体粒子数。
- 右容器区域内流体粒子数。
- 外部区域流体粒子数。
- 平均密度误差。
- 最大密度误差。
- 接触穿透深度统计。
- 每帧约束残差。

倒水前后体积变化解释：

- 粒子数守恒体积不应变化，除非有粒子被删除或数值爆炸。
- 可视体积或密度估计体积可能变化。
- 变化原因包括：
  - 密度约束迭代次数不足。
  - density compliance 过大导致流体可压缩。
  - 粒子分辨率低，自由表面误差较大。
  - 接触约束不足导致粒子穿透容器。
  - 时间步过大导致碰撞漏检。
  - 表面重建或 voxel 估计精度不足。

## 14. 里程碑计划

### Milestone 1: 基础 XPBD 框架

目标：

- 实现通用 state。
- 实现 solver 主循环。
- 实现 distance constraint。
- 实现简单粒子渲染。

验收：

- 一串弹性粒子在重力下稳定摆动。
- compliance 改变后软硬效果明显不同。

### Milestone 2: 3D 空间哈希与流体密度约束

目标：

- 实现 spatial hash。
- 实现流体邻居搜索。
- 实现 density constraint。
- 实现静态盒子中的流体稳定测试。

验收：

- 流体粒子在容器内不明显爆炸。
- 总粒子数守恒。
- 密度误差可记录。

### Milestone 3: 通用碰撞与接触约束

目标：

- 实现粒子-平面、粒子-SDF 或粒子-三角面接触。
- 实现 contact constraint。
- 实现 contact compliance。

验收：

- 流体粒子不会穿过静态容器。
- 接触残差可记录。

### Milestone 4: 弹性容器

目标：

- procedural 生成 3D 开口容器。
- 生成 stretch/bend constraints。
- 容器可以在重力和接触下变形。

验收：

- 高刚度参数下容器近似刚体。
- 低刚度参数下容器明显变形但不数值崩溃。

### Milestone 5: 倒水场景

目标：

- 实现两个容器。
- 实现源容器倾倒控制器。
- 实现流体从源容器进入目标容器。

验收：

- 能输出完整倒水过程视频。
- 能统计左容器、右容器、外部区域流体量。

### Milestone 6: 参数扫描与实验报告

目标：

- 扫描容器刚度。
- 输出曲线图。
- 对比硬容器和软容器倒水行为。

验收：

- 给出至少三组刚度结果。
- 给出体积变化解释。
- 给出软容器现象分析。

### Milestone 7: 质量提升

目标：

- 改善渲染效果。
- 增加离线输出。
- 可选加入 mesh/SDF 外部资产。

验收：

- 输出更清晰的视频或图片。
- 有可复现实验配置。

## 15. 技术风险

### 15.1 流体漏出容器

原因：

- 时间步过大。
- 接触半径过小。
- 容器粒子间距过大。
- 接触迭代不足。

缓解：

- 增加 substeps。
- 增加 contact iterations。
- 使用 SDF 或粒子-三角面接触。
- 增大容器厚度。

### 15.2 高刚度容器数值不稳定

原因：

- compliance 太小。
- dt 太大。
- 迭代次数不足。

缓解：

- 增加迭代次数。
- 使用 shape matching 辅助。
- 对容器做 kinematic/elastic hybrid。
- 增加阻尼。

### 15.3 流体过于可压缩

原因：

- density compliance 太大。
- 邻居数量不足。
- kernel 半径不合理。

缓解：

- 降低 compliance。
- 增加粒子分辨率。
- 调整 smoothing radius。
- 增加 solver iterations。

### 15.4 性能不足

原因：

- 3D 粒子数量较多。
- Taichi kernel 设计不合理。
- 邻居搜索成本过高。

缓解：

- 从低分辨率开始。
- 使用 uniform grid。
- 避免 Python 循环处理粒子。
- 关键逻辑写成 Taichi kernels。

### 15.5 CUDA/Taichi 后端限制

原因：

- Taichi kernel 内不能直接使用任意 Python 动态结构。
- 通用约束系统需要和静态 field 布局折中。
- 粒子邻居表、接触表和约束表需要预分配容量。
- CPU/GPU 数据频繁往返会拖慢仿真。
- 原子操作、排序和空间哈希在 CUDA 上需要谨慎设计。

缓解：

- 先为每类约束设计固定容量 Taichi field。
- 高频循环全部留在 Taichi kernel 内。
- Python 只负责配置、初始化、调度和低频 IO。
- 每个新增 Taichi API 先用小脚本验证 CUDA 支持。
- `verify_taichi.py` 必须保持 CUDA 初始化且关闭 fallback。

## 16. 第一版参数建议

为了先跑通，不建议一开始追求高分辨率。

建议起始参数：

```text
fluid particles:      5k - 20k
container particles:  2k - 8k
dt:                   0.003 - 0.006
substeps:             2 - 4
iterations:           6 - 12
particle radius:      0.012 - 0.02
kernel radius:        2.5 * particle_radius
```

先保证行为正确，再提升粒子数量和渲染质量。

## 17. 开发优先级

优先做：

1. 确认 Taichi CUDA 运行环境，并维护 `verify_taichi.py` 作为最小 API 可用性检查。
2. 为每个新增 Taichi API 查本地 `docs/taichi_api/` 或官方文档。
3. 通用 XPBD solver。
4. spatial hash。
5. density constraint。
6. contact constraint。
7. procedural soft container。
8. pouring example。
9. probes and logging。

暂缓做：

- 高质量水面重建。
- 复杂外部杯子 mesh。
- Blender 级离线渲染。
- 高级湍流细节。
- 复杂摩擦模型。

## 18. 最小可行版本

MVP 应包含：

- 基于 Taichi CUDA 的可运行仿真入口，且禁止静默 fallback 到 CPU。
- 3D 粒子流体。
- XPBD density constraint。
- 一个可复用 solver。
- 一个通用 soft body。
- 一个 procedural 开口容器。
- 两个容器倒水场景。
- 容器刚度可配置。
- 粒子数和体积统计。
- 基础视频或实时预览。

MVP 不要求：

- 真实透明水材质。
- 高精度自由表面。
- 复杂外部杯子资产。
- 工业级流体真实性。

## 19. 推荐开发顺序

第一周目标：

- 建立项目结构。
- 验证 Taichi 1.7.4 CUDA 运行环境，并确认 `enable_fallback=False` 下可以执行 kernel。
- 阅读本地 Taichi API 文档入口，确认 field、kernel、GUI/GGUI 等基础能力。
- 实现 state / solver / distance constraint。
- 完成简单 3D 粒子可视化。

第二周目标：

- 实现 spatial hash。
- 实现 fluid density constraint。
- 完成 box fluid test。

第三周目标：

- 实现 contact constraint。
- 实现 procedural container。
- 流体能稳定留在容器中。

第四周目标：

- 实现 soft container。
- 实现倾倒 controller。
- 完成倒水 demo。

第五周目标：

- 做刚度参数扫描。
- 输出 CSV、曲线和视频。
- 写实验分析。

## 20. 最终交付物

建议最终交付：

- 可运行源码。
- README 中说明 Taichi 版本、CUDA 运行方式和本地 API 文档位置。
- 至少一个倒水 demo 配置。
- 至少三组容器刚度实验。
- 每组实验视频。
- 倒水前后流体体积统计曲线。
- 体积变化原因解释。
- 软容器现象分析。
- 简短 README，说明如何运行和调参。

## 21. 成功标准

项目可认为成功，如果满足：

- 核心仿真代码基于 Taichi CUDA 实现，并能通过最小环境验证脚本。
- 仿真入口显式使用 CUDA，且不会静默 fallback 到 CPU。
- 新使用的 Taichi API 已经过本地或官方文档确认。
- 仿真主循环基于 XPBD，而不是 MPM。
- 核心代码不绑定杯子或水。
- 倒水场景能完整运行。
- 流体能从源容器进入目标容器。
- 容器刚度参数改变后现象有明显差异。
- 能解释倒水前后体积变化。
- 输出结果可复现。
