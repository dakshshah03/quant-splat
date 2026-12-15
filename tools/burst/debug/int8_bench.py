"""Why is torchao int8 so slow in ReSplat's point networks? Time Linear layers by token count,
then profile the int8 recurrent module in the real model."""
import sys, time
import torch
from torch import nn
from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

torch.set_float32_matmul_precision("high")


def bench(fn, n=5):
    fn(); torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3


for k, nout in () if "--skip-micro" in sys.argv else ((512, 512), (64, 64), (512, 2048)):
    for m in (1024, 16384, 65535, 65536, 131072, 524288):
        x = torch.randn(m, k, device="cuda")
        lin = nn.Linear(k, nout).cuda()
        f32 = bench(lambda: lin(x))
        q = nn.Sequential(nn.Linear(k, nout)).cuda()
        quantize_(q, Int8DynamicActivationInt8WeightConfig(version=2))
        i8 = bench(lambda: q(x))
        print(f"K={k:4d} N={nout:4d} M={m:7d}  fp32 {f32:8.2f} ms  int8 {i8:9.2f} ms", flush=True)

# The real model: profile the int8 recurrent module on one scene.
sys.path.insert(0, "src"); sys.path.insert(0, "tools")
import evaluate as ev  # noqa: E402
from harness import load_model  # noqa: E402
from precision import apply_precision, linear_fqns  # noqa: E402

model = load_model("resplat", "src/models/resplat/pretrained/resplat-base-re10k-256x256-view2-b90d1b53.pth", "re10k_view2").cuda().eval()
from collections import Counter
shapes, calls = {}, Counter()


def _hook(m, a, n):
    calls[n] += 1
    shapes.setdefault(n, set()).add(tuple(a[0].shape))


for name, mod in model.named_modules():
    if isinstance(mod, nn.Linear):
        mod.register_forward_pre_hook(lambda m, a, n=name: _hook(m, a, n))
root = ev.find_checkout("resplat") if hasattr(ev, "find_checkout") else None
from harness import find_checkout  # noqa: E402
batch = next(iter(ev.test_batches(find_checkout("resplat"), "re10k_view2", 1)))[1]
with torch.no_grad():
    ev.run_scene(model, batch)
for n, c in calls.most_common(25):
    sh = sorted(shapes[n])
    print(f"calls {c:6d}  {n:60s} shapes {len(sh)}: {sh[:3]}")
print("total Linear calls per scene:", sum(calls.values()), "| encoder.update*:", sum(c for n, c in calls.items() if n.startswith("encoder.update")))
fqns = [f for t in ("encoder.update_module", "encoder.update_head") for f in linear_fqns(model, t)]
apply_precision(model, fqns, "int8")
with torch.no_grad():
    ev.run_scene(model, batch)
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        out = ev.run_scene(model, batch)
print("int8 encode ms", out["encode_ms"])
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15))
