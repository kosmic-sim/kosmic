#!/usr/bin/env fish

set -l script_dir (cd (dirname (status -f)); and pwd)
set -l build_dir "$script_dir/build"
set -l prefix ""
set -l build_type "Release"
set -l generator ""
set -l with_python "AUTO"
set -l with_hdf5 "ON"
set -l with_openmp "OFF"
set -l with_mpi "OFF"
set -l with_cuda "OFF"
set -l with_kokkos "OFF"
set -l with_tests "OFF"
set -l pip_install "OFF"

set -l jobs 4
if type -q nproc
    set jobs (nproc)
else if type -q sysctl
    set jobs (sysctl -n hw.ncpu 2>/dev/null; or echo 4)
end

function _kosmic_usage
    echo "Usage: ./install.fish [OPTIONS]"
    echo ""
    echo "Builds the unified Kosmic monorepo and installs bin/kosmic, C++20 headers,"
    echo "shared libraries, CMake package configs, pkg-config, and Python modules."
    echo ""
    echo "By default, everything is staged into <build-dir>/install so it is ready to"
    echo "use immediately or re-install to any target path with:"
    echo "  cmake --install <build-dir> --prefix /your/path"
    echo ""
    echo "Options:"
    echo "  --prefix <PATH>        Install prefix (default: <build-dir>/install)"
    echo "  --build-dir <DIR>      CMake build directory (default: ./build)"
    echo "  --build-type <TYPE>    Release | Debug | RelWithDebInfo (default: Release)"
    echo "  --generator <GEN>      CMake generator (default: Ninja if available, else Unix Makefiles)"
    echo "  --with-python          Build native C++20 Python extension (kosmic._native)"
    echo "  --no-python            Disable native Python extension"
    echo "  --with-hdf5            Enable Kodat HDF5 C++ persistence (default: ON)"
    echo "  --no-hdf5              Disable Kodat HDF5 C++ persistence"
    echo "  --with-openmp          Enable OpenMP backend"
    echo "  --with-mpi             Enable MPI backend"
    echo "  --with-cuda            Enable CUDA backend"
    echo "  --with-kokkos          Enable Kokkos backend"
    echo "  --with-tests           Build and register C++ unit/integration tests"
    echo "  --no-tests             Disable C++ tests (default)"
    echo "  --pip-install          Also install kosmic-platform into the active Python env"
    echo "  -j, --jobs <N>         Parallel build jobs"
    echo "  -h, --help             Show this help message"
end

set -l i 1
set -l argc (count $argv)
while test $i -le $argc
    set -l arg $argv[$i]
    switch $arg
        case --prefix
            set i (math $i + 1)
            set prefix $argv[$i]
        case --build-dir
            set i (math $i + 1)
            set build_dir $argv[$i]
        case --build-type
            set i (math $i + 1)
            set build_type $argv[$i]
        case --generator
            set i (math $i + 1)
            set generator $argv[$i]
        case --with-python
            set with_python "ON"
        case --no-python
            set with_python "OFF"
        case --with-hdf5
            set with_hdf5 "ON"
        case --no-hdf5
            set with_hdf5 "OFF"
        case --with-openmp
            set with_openmp "ON"
        case --with-mpi
            set with_mpi "ON"
        case --with-cuda
            set with_cuda "ON"
        case --with-kokkos
            set with_kokkos "ON"
        case --with-tests
            set with_tests "ON"
        case --no-tests
            set with_tests "OFF"
        case --pip-install
            set pip_install "ON"
        case --cmake-arg
            set -a EXTRA_CMAKE_ARGS $argv[2]
            set argv $argv[3..-1]
        case -j --jobs
            set i (math $i + 1)
            set jobs $argv[$i]
        case -h --help
            _kosmic_usage
            exit 0
        case '*'
            echo "Unknown option: $arg" >&2
            _kosmic_usage >&2
            exit 1
    end
    set i (math $i + 1)
end

mkdir -p "$build_dir"; or exit 1
set build_dir (cd "$build_dir"; and pwd)

if test -z "$prefix"
    set prefix "$build_dir/install"
end

if test -z "$generator"
    if type -q ninja
        set generator "Ninja"
    else
        set generator "Unix Makefiles"
    end
end

if test "$with_python" = "AUTO"
    if type -q python3; and python3 -c "import numpy, sysconfig, pathlib; assert pathlib.Path(sysconfig.get_paths()['include'], 'Python.h').is_file()" >/dev/null 2>&1
        set with_python "ON"
    else
        set with_python "OFF"
    end
end

echo "==> Configuring Kosmic unified build"
echo "    Source dir      : $script_dir"
echo "    Build dir       : $build_dir"
echo "    Install prefix  : $prefix"
echo "    Generator       : $generator"
echo "    Build type      : $build_type"
echo "    Python _native  : $with_python"
echo "    HDF5            : $with_hdf5"

cmake -S "$script_dir" -B "$build_dir" \
    -G "$generator" \
    -DCMAKE_BUILD_TYPE="$build_type" \
    -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DKOSMIC_BUILD_TESTS="$with_tests" \
    -DKOSMIC_BUILD_PYTHON_BINDINGS="$with_python" \
    -DKOSMIC_WITH_HDF5="$with_hdf5" \
    -DKOSMIC_WITH_OPENMP="$with_openmp" \
    -DKOSMIC_WITH_MPI="$with_mpi" \
    -DKOSMIC_WITH_CUDA="$with_cuda" \
    -DKOSMIC_WITH_KOKKOS="$with_kokkos"; or exit $status

echo "==> Building Kosmic ($jobs jobs)"
cmake --build "$build_dir" -j "$jobs"; or exit $status

if test "$with_tests" = "ON"
    echo "==> Running CTest suite"
    ctest --test-dir "$build_dir" --output-on-failure; or exit $status
end

echo "==> Installing into $prefix"
cmake --install "$build_dir" --prefix "$prefix"; or exit $status

if test "$pip_install" = "ON"
    echo "==> Installing kosmic-platform into active Python environment"
    python3 -m pip install --no-build-isolation --no-deps -e "$script_dir"; or exit $status
end

echo ""
echo "Kosmic installed successfully to: $prefix"
echo "  CLI binary   : $prefix/bin/kosmic"
echo "  Headers      : $prefix/include/Kosmic  &  $prefix/include/Kodat"
echo "  Libraries    : $prefix/lib (or lib64)"
echo "  CMake config : $prefix/lib/cmake/kosmic"
echo ""
echo "To use immediately in fish:"
echo "  fish_add_path $prefix/bin"
echo "  set -gx KOSMIC_PREFIX $prefix"
echo ""
echo "To install from this build into another specific path:"
echo "  cmake --install $build_dir --prefix /your/target/path"
