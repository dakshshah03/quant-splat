import os
import sysconfig

# quant-splat: build with the CUDA toolkit from the nvidia-cuda-nvcc wheel when it is
# in the build environment (see the workspace root pyproject.toml), as the MVSplat
# rasterizer does, and read OPT through sysconfig (distutils is gone in Python 3.12).


def _pip_cuda_home():
    try:
        import nvidia
    except ImportError:
        return None
    for base in nvidia.__path__:
        candidate = os.path.join(base, "cu13")
        if os.path.isfile(os.path.join(candidate, "bin", "nvcc")):
            return candidate
    return None


_here = os.path.dirname(os.path.abspath(__file__))
_cuda_home = _pip_cuda_home()
_extra_library_dirs = []
if _cuda_home is not None:
    # torch.utils.cpp_extension reads CUDA_HOME at import time.
    os.environ["CUDA_HOME"] = _cuda_home
    # The wheel ships only libcudart.so.13; torch links with -lcudart.
    if not os.path.exists(os.path.join(_cuda_home, "lib", "libcudart.so")):
        _shim = os.path.join(_here, "build", "cuda-lib")
        os.makedirs(_shim, exist_ok=True)
        _link = os.path.join(_shim, "libcudart.so")
        if os.path.lexists(_link):
            os.remove(_link)
        os.symlink(os.path.join(_cuda_home, "lib", "libcudart.so.13"), _link)
        _extra_library_dirs.append(_shim)
# No GPU on the build node: compile for A100 (8.0), L4/L40S (8.9) and H100 (9.0).
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0;8.9;9.0")

from setuptools import setup  # noqa: E402
from torch.utils.cpp_extension import BuildExtension, CUDAExtension  # noqa: E402

opt = sysconfig.get_config_var("OPT") or ""
os.environ["OPT"] = " ".join(flag for flag in opt.split() if flag != "-Wstrict-prototypes")

os.chdir(_here)  # sources are listed relative to this directory
src = "src"
sources = [
    os.path.join(root, file)
    for root, dirs, files in os.walk(src)
    for file in files
    if file.endswith(".cpp") or file.endswith(".cu")
]

setup(
    name="pointops",
    version="1.0",
    install_requires=["torch", "numpy"],
    packages=["pointops"],
    package_dir={"pointops": "functions"},
    ext_modules=[
        CUDAExtension(
            name="pointops._C",
            sources=sources,
            library_dirs=_extra_library_dirs,
            extra_compile_args={"cxx": ["-g"], "nvcc": ["-O2"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
