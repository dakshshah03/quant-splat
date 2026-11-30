#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os


def _pip_cuda_home():
    """Return the CUDA toolkit installed from the nvidia-cuda-nvcc wheel, if any."""
    try:
        import nvidia
    except ImportError:
        return None
    for base in nvidia.__path__:
        candidate = os.path.join(base, "cu13")
        if os.path.isfile(os.path.join(candidate, "bin", "nvcc")):
            return candidate
    return None


# Prefer the toolkit pinned in the build environment over the system one, so the
# build does not depend on /usr/local/cuda or the system compiler's support
# window. torch.utils.cpp_extension reads CUDA_HOME at import time, so this must
# run first.
_cuda_home = _pip_cuda_home()
_extra_library_dirs = []
if _cuda_home is not None:
    os.environ["CUDA_HOME"] = _cuda_home
    # The wheel ships only libcudart.so.13, but torch links with -lcudart, which
    # needs the unversioned name. Provide it from a directory under build/.
    _cudart = os.path.join(_cuda_home, "lib", "libcudart.so")
    if not os.path.exists(_cudart):
        _shim = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "cuda-lib")
        os.makedirs(_shim, exist_ok=True)
        _link = os.path.join(_shim, "libcudart.so")
        if os.path.lexists(_link):
            os.remove(_link)
        os.symlink(os.path.join(_cuda_home, "lib", "libcudart.so.13"), _link)
        _extra_library_dirs.append(_shim)

from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension

setup(
    name="diff_gaussian_rasterization",
    packages=['diff_gaussian_rasterization'],
    ext_modules=[
        CUDAExtension(
            name="diff_gaussian_rasterization._C",
            sources=[
            "cuda_rasterizer/rasterizer_impl.cu",
            "cuda_rasterizer/forward.cu",
            "cuda_rasterizer/backward.cu",
            "rasterize_points.cu",
            "ext.cpp"],
            library_dirs=_extra_library_dirs,
            extra_compile_args={"nvcc": ["-I" + os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party/glm/")]})
        ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
