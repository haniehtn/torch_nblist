"""Build script for the torch_nblist C++/CUDA extension.

    pip install --no-build-isolation -e .

Environment variables:
    USE_CUDA   "auto" (default): build the CUDA kernels if a matching toolkit is found.
               "1": require them.  "0": CPU-only build.
    CUDA_HOME  CUDA toolkit to compile with (must contain bin/nvcc). Its major
               version has to match the CUDA version PyTorch was built with.
    DEBUG      "1" for an unoptimized build with debug symbols.
"""

import glob
import os
import re
import subprocess
import sys
import warnings

import torch
from setuptools import find_packages, setup
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CppExtension, CUDAExtension

NAME = "torch_nblist"
ROOT = os.path.dirname(os.path.abspath(__file__))


def read(*parts):
    with open(os.path.join(ROOT, *parts)) as f:
        return f.read()


def read_version():
    return re.search(r'__version__ = "([^"]+)"', read(NAME, "__init__.py")).group(1)


def nvcc_major():
    """Major CUDA version of the nvcc in CUDA_HOME, or None if there is none."""
    if not CUDA_HOME:
        return None
    nvcc = os.path.join(CUDA_HOME, "bin", "nvcc")
    if not os.path.exists(nvcc):
        return None
    out = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout
    match = re.search(r"release (\d+)\.", out)
    return int(match.group(1)) if match else None


def want_cuda():
    flag = os.getenv("USE_CUDA", "auto")
    if flag == "0":
        return False
    problem = None
    if torch.version.cuda is None:
        problem = "this PyTorch build has no CUDA support"
    else:
        major = nvcc_major()
        if major is None:
            problem = "nvcc was not found (set CUDA_HOME to a CUDA toolkit)"
        elif major != int(torch.version.cuda.split(".")[0]):
            problem = (
                f"nvcc in {CUDA_HOME} is CUDA {major}.x, but PyTorch was built with "
                f"CUDA {torch.version.cuda}"
            )
    if problem is None:
        return True
    if flag == "1":
        raise RuntimeError(f"USE_CUDA=1, but {problem}")
    warnings.warn(f"torch_nblist: building the CPU-only extension because {problem}.", stacklevel=2)
    return False


def cudart_link_dir():
    """Directory that provides the name ``libcudart.so`` for the link step.

    CUDA toolkits installed from the ``nvidia-*`` pip packages ship only the
    versioned ``libcudart.so.<major>``; the linker flag ``-lcudart`` needs the
    plain name. Returns None when the toolkit already has it.
    """
    for sub in ("lib64", "lib"):
        if os.path.exists(os.path.join(CUDA_HOME, sub, "libcudart.so")):
            return None
    versioned = sorted(glob.glob(os.path.join(CUDA_HOME, "lib*", "libcudart.so.*")))
    if not versioned:
        return None
    shim = os.path.join(ROOT, "build", "cudart")
    os.makedirs(shim, exist_ok=True)
    link = os.path.join(shim, "libcudart.so")
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(versioned[0], link)
    return shim


def get_extensions():
    debug = os.getenv("DEBUG", "0") == "1"
    use_cuda = want_cuda()

    opt = "-O0" if debug else "-O3"
    # The list is built in two passes that must find exactly the same pairs, so
    # the compilers may not contract a * b + c into a fused multiply-add in one
    # pass and not in the other.
    extra_compile_args = {
        "cxx": [opt, "-ffp-contract=off", "-DPy_LIMITED_API=0x030A0000"],  # CPython >= 3.10
        "nvcc": [opt, "--fmad=false"],
    }
    extra_link_args = []
    if sys.platform.startswith("linux"):
        # at::parallel_for only runs in parallel in translation units compiled
        # with OpenMP. At run time the extension shares PyTorch's OpenMP runtime,
        # so torch.set_num_threads() applies to it.
        extra_compile_args["cxx"].append("-fopenmp")
        extra_link_args.append("-fopenmp")
    if debug:
        extra_compile_args["cxx"].append("-g")
        extra_compile_args["nvcc"].append("-g")
        extra_link_args += ["-O0", "-g"]

    csrc = os.path.join(NAME, "csrc")
    sources = sorted(glob.glob(os.path.join(csrc, "*.cpp")))
    library_dirs = []
    define_macros = []
    if use_cuda:
        sources += sorted(glob.glob(os.path.join(csrc, "cuda", "*.cu")))
        define_macros.append(("TORCH_NBLIST_WITH_CUDA", None))
        shim = cudart_link_dir()
        if shim:
            library_dirs.append(shim)

    extension = CUDAExtension if use_cuda else CppExtension
    print(f"torch_nblist: building {'with' if use_cuda else 'without'} CUDA kernels")
    return [
        extension(
            f"{NAME}._C",
            sources,
            library_dirs=library_dirs,
            define_macros=define_macros,
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
            py_limited_api=True,
        )
    ]


setup(
    name=NAME,
    version=read_version(),
    description="Cell-list neighbor lists for PyTorch on CPU and GPU: triclinic cells, "
    "mixed periodic boundaries and cutoffs larger than the cell",
    long_description=read("README.md"),
    long_description_content_type="text/markdown",
    author="Hanieh Toutouni",
    license="MIT",
    python_requires=">=3.10",
    packages=find_packages(include=[NAME, f"{NAME}.*"]),
    package_data={NAME: ["csrc/*.h", "csrc/*.cpp", "csrc/cuda/*.cu"]},
    ext_modules=get_extensions(),
    install_requires=["torch>=2.6"],
    extras_require={"test": ["pytest", "numpy", "ase"], "examples": ["matplotlib", "numpy"]},
    cmdclass={"build_ext": BuildExtension},
    options={"bdist_wheel": {"py_limited_api": "cp310"}},
)
