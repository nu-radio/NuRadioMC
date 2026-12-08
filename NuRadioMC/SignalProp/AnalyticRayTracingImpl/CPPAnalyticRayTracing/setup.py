from setuptools import setup
from Cython.Build import cythonize
from distutils.extension import Extension
from Cython.Distutils import build_ext
import numpy
import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile

OPENMP_TEST = r'''
#include <omp.h>
int main() {
    int n = 0;
    #pragma omp parallel for reduction(+:n) num_threads(2)
    for (int i = 0; i < 4; i++) n += omp_get_thread_num() >= 0;
    return n == 4 ? 0 : 1;
}
'''


def _libomp_prefixes():
    """ Installation directories of libomp on macOS (Apple's clang has no OpenMP runtime of its own). """
    prefixes = []
    if os.environ.get('LIBOMP_PREFIX'):
        prefixes.append(os.environ['LIBOMP_PREFIX'])
    if shutil.which('brew'):
        try:
            prefixes.append(subprocess.run(['brew', '--prefix', 'libomp'], capture_output=True, text=True,
                                           check=True).stdout.strip())
        except (subprocess.CalledProcessError, OSError):
            pass
    prefixes += ['/opt/homebrew/opt/libomp', '/usr/local/opt/libomp']
    return [p for p in prefixes if p and os.path.isdir(p)]


def openmp_flags():
    """
    Compile and link flags for OpenMP, or empty lists if the compiler cannot build an OpenMP program.

    Without OpenMP the ray tracer is built as before and computes the attenuation in one thread.
    Set ``NURADIOMC_OPENMP=0`` to build without OpenMP.
    """
    if os.environ.get('NURADIOMC_OPENMP', '1') == '0':
        print('NURADIOMC_OPENMP=0: building the C++ ray tracer without OpenMP')
        return [], []

    compiler = shlex.split(os.environ.get('CXX') or sysconfig.get_config_var('CXX') or 'c++')
    candidates = [(['-fopenmp'], ['-fopenmp'])]  # GCC, and clang with its own OpenMP runtime (e.g. on Linux)
    for prefix in _libomp_prefixes():
        candidates.append((['-Xpreprocessor', '-fopenmp', '-I' + os.path.join(prefix, 'include')],
                           ['-L' + os.path.join(prefix, 'lib'), '-lomp',
                            '-Wl,-rpath,' + os.path.join(prefix, 'lib')]))

    with tempfile.TemporaryDirectory() as tmp:
        source = os.path.join(tmp, 'test_openmp.cpp')
        with open(source, 'w') as f:
            f.write(OPENMP_TEST)
        for compile_args, link_args in candidates:
            binary = os.path.join(tmp, 'test_openmp')
            try:
                build = subprocess.run(compiler + compile_args + [source, '-o', binary] + link_args,
                                       capture_output=True)
                if build.returncode == 0 and subprocess.run([binary], capture_output=True).returncode == 0:
                    print('building the C++ ray tracer with OpenMP: ' + ' '.join(compile_args + link_args))
                    return compile_args, link_args
            except OSError:
                pass

    print('OpenMP not found: building the C++ ray tracer without it (the attenuation is computed in one thread). '
          'On macOS, install libomp (brew install libomp) for OpenMP.')
    return [], []


if __name__ == "__main__":
    gsl_dir = os.environ.get('GSLDIR')
    if not gsl_dir:
        sys.exit('$GSLDIR is not set: set it to your GSL installation, e.g. export GSLDIR=$(gsl-config --prefix). See '
                 '"GSL speed-boost" in https://nu-radio.github.io/NuRadioMC/NuRadioMC/pages/Manuals/signal_propagation.html')
    print('Your $GSLDIR = ' + gsl_dir)

    omp_compile_args, omp_link_args = openmp_flags()

    extensions = [
        Extension('wrapper', ['wrapper.pyx'],
                include_dirs=[numpy.get_include(), '../../../utilities/', gsl_dir + '/include/'],
                library_dirs=[gsl_dir + '/lib/'],
                extra_compile_args=['-O3'] + omp_compile_args,
                extra_link_args=omp_link_args,
                define_macros = [('NPY_NO_DEPRECATED_API', 'NPY_1_7_API_VERSION')],
                libraries=['gsl', 'gslcblas'],
                language='c++'
                ),
    ]

    setup(
        ext_modules=cythonize(extensions, language_level=3),
        cmdclass = {'build_ext': build_ext}
    # extra_compile_args=["-mfpmath=sse"]
    )
