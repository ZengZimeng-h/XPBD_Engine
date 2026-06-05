import taichi as ti


ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)

x = ti.field(dtype=ti.i32, shape=4)


@ti.kernel
def fill():
    for i in x:
        x[i] = i * i


fill()
print("taichi_version", ti.__version__)
print("taichi_arch", "cuda")
print("kernel_result", x.to_numpy().tolist())
