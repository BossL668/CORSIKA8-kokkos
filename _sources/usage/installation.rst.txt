Installation
============

The build helper creates an independent installation for each backend. Choose
OpenMP for CPU execution, CUDA for NVIDIA GPUs, or HIP for a compatible ROCm/DTK
system. You do not need an OpenMP installation before building a GPU backend.
The application is a native binary; Python supplies build and optional analysis
tools.

The examples below use Bash on Ubuntu 22.04/24.04 or WSL2. Follow the sections
in order: host tools and FLUKA, one build-tool environment, source/dependencies,
then the backend you intend to use. The same walkthrough is available in the
`English README <https://github.com/BossL668/CORSIKA8-kokkos/blob/CORSIKA8-kokkos/README.md#install-on-linux>`_
and `Chinese README <https://github.com/BossL668/CORSIKA8-kokkos/blob/CORSIKA8-kokkos/README_CN.md>`_.

Prepare the host tools and FLUKA
--------------------------------

The documented build uses C++17, GCC 11 or newer with a compatible GFortran,
CMake 3.24--3.x and Conan 2. The repository pins Kokkos to 4.7.03. Start with one
compile job and allow space for source, dependency caches and model data in
addition to simulation output. Check ``df -h`` and ``free -h`` before building;
on WSL also check free space on the Windows drive holding the virtual disk.

On Ubuntu, install the host tools:

.. code-block:: bash

   sudo apt-get update
   sudo apt-get install -y build-essential gfortran git curl ca-certificates \
     python3-venv python3-dev pkg-config autoconf automake libtool bison flex \
     patch unzip bzip2 xz-utils perl
   export CC=/usr/bin/gcc
   export CXX=/usr/bin/g++
   export FC=/usr/bin/gfortran

On a cluster, use the site's matching compiler modules. Keep these compilers
consistent with the Conan profile, including when Conda supplies the build tools.

FLUKA is enabled by default for OpenMP, CUDA and HIP. Before continuing, follow
:doc:`fluka`: register at the publisher, choose a matching Linux/GFortran binary
and data package, extract both into one installation directory, and run the
supplied makefile. The helper does not download this separately licensed
dependency. The guide explains release selection, compiler/glibc compatibility,
directory layout and how to diagnose missing libraries or data.

After completing that guide, restore and check the installation:

.. code-block:: bash

   source "$HOME/.config/corsika8/fluka.sh"
   test -r "$FLUPRO/libflukahp.a"
   ar t "$FLUPRO/libflukahp.a" | grep -x ndmhep.o

The archive check must print ``ndmhep.o``. ``FLUPRO`` names the complete
installation directory, while ``C8_FLUKALIB`` can explicitly select its
``libflukahp.a`` file. Keep the matching data under ``FLUPRO`` at runtime too;
C8's ``CORSIKA_DATA`` directory does not replace it. The :doc:`fluka` guide
also supplies a proton-shower check after C8 has been installed.

For an intentional build without FLUKA, append ``-DWITH_FLUKA=OFF`` to both the
check and build commands below. The air application then uses UrQMD for its
low-energy hadronic model, so the physics configuration changes.

Choose one build-tool environment
---------------------------------

Use either Conda or a Python virtual environment, not both at the same time.
Python runs Conan and build-time code generation; the installed simulation
program is a native binary. Keep the system/site compilers selected above.

Miniconda or Miniforge
~~~~~~~~~~~~~~~~~~~~~~

If Conda is already available, skip its installer. Otherwise, for Linux
x86-64, including x86-64 WSL2, download Miniconda:

.. code-block:: bash

   mkdir -p "$HOME/Downloads"
   cd "$HOME/Downloads"
   curl -fLO https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
   sha256sum Miniconda3-latest-Linux-x86_64.sh

Compare the checksum with the same filename in the `official installer index
<https://repo.anaconda.com/miniconda/>`_, then install:

.. code-block:: bash

   bash Miniconda3-latest-Linux-x86_64.sh
   source "$HOME/miniconda3/etc/profile.d/conda.sh"

Follow the installer prompts. The second command uses the default installation
directory; adjust it if you chose another. Do not overwrite an existing Conda
installation. For other platforms, use the matching `Miniconda installer
<https://www.anaconda.com/docs/getting-started/installation>`_.
`Miniforge <https://github.com/conda-forge/miniforge#install>`_ is an alternative;
source its own ``etc/profile.d/conda.sh``. Create the build environment:

.. code-block:: bash

   conda create -n corsika8 --override-channels -c conda-forge \
     python=3.11 pip cmake=3.31 ninja numpy=1.26.4 pyyaml lxml
   conda activate corsika8
   python -m pip install 'conan>=2,<3' particle==0.25.1 hepunits==2.4.1

If ``corsika8`` already exists, inspect it before reusing it or choose a new
environment name. A second set of Conda C/C++/Fortran compilers is not needed
for the system-compiler route used here.

Python venv instead of Conda
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On Ubuntu 22.04/24.04, use the system Python and the ``python3-venv`` package
installed above:

.. code-block:: bash

   python3 -m venv "$HOME/venvs/corsika8"
   source "$HOME/venvs/corsika8/bin/activate"
   python -m pip install --upgrade pip
   python -m pip install 'conan>=2,<3' 'cmake>=3.24,<4' ninja \
     particle==0.25.1 hepunits==2.4.1 numpy==1.26.4 pyyaml lxml

Verify the active tools
~~~~~~~~~~~~~~~~~~~~~~~

For either environment, check:

.. code-block:: bash

   python -c 'import particle, hepunits, numpy; print("Build Python packages OK")'
   cmake --version
   conan --version
   "$CXX" --version
   "$FC" --version

Require Conan 2 and CMake 3.24--3.x. ``particle`` and ``hepunits`` are build
dependencies; plotting packages are optional and can be installed later.

Get the source
--------------

Use a recursive clone so the required submodules are present:

.. code-block:: bash

   mkdir -p "$HOME/corsika8-workspace"
   cd "$HOME/corsika8-workspace"
   git clone --recursive --branch CORSIKA8-kokkos \
     https://github.com/BossL668/CORSIKA8-kokkos.git
   cd CORSIKA8-kokkos
   git submodule status --recursive
   conan profile path default || conan profile detect
   conan profile show -pr:h default -pr:b default
   conan remote list

A leading ``-`` in submodule status indicates a missing submodule; run
``git submodule update --init --recursive``. Use a recursive clone instead of
a GitHub source ZIP, which omits the submodules. The helper detects a Conan
default profile only when it is missing; it does not replace an existing one.
Check that the Conan compiler
version matches the active C++ compiler. With GCC, the profile should use
``libstdc++11``. If ConanCenter is absent, add it once:

.. code-block:: bash

   conan remote add conancenter https://center2.conan.io

The helper exports this repository's dependency recipes and prepares the model
data. IGRF14 coefficients are bundled and installed in the normal ``GeoMag``
resource directory. Do not combine headers from these recipes with unrelated
older PROPOSAL libraries.
The first build needs network access for dependencies and model data. Pythia
and TAUOLA are also downloaded and built by CMake in the default configuration;
copying another machine's build directory is not part of this procedure.

Build the selected backend
--------------------------

Run these commands from the source directory. ``--check`` checks prerequisites
without fetching dependencies or compiling. The full command prepares data,
resolves dependencies, configures, compiles and installs the program.

The helper defaults to FLUKA enabled. To specify the library explicitly, add
``-DWITH_FLUKA=ON -DC8_FLUKALIB="$FLUPRO/libflukahp.a"`` to both the check
and build commands. Configuration must report ``FLUKA support is enabled.``
See :doc:`fluka` for cached-path checks when changing FLUKA installations.

**CPU / OpenMP**

.. code-block:: bash

   bash tools/build_kokkos.sh openmp --check
   C8_BUILD_JOBS=1 bash tools/build_kokkos.sh openmp

**NVIDIA / CUDA**

A working driver and a compatible development toolkit containing ``nvcc`` are
required. Check both; the version displayed by ``nvidia-smi`` is not the
installed compiler version.

.. code-block:: bash

   nvidia-smi
   nvcc --version

If the toolkit is missing, follow `NVIDIA's installation and host-compiler
requirements <https://docs.nvidia.com/cuda/archive/12.8.1/cuda-installation-guide-linux/index.html>`_.
For the Conda environment above, CUDA 12.8.1 is one option covering the listed
Volta through Blackwell build targets:

.. code-block:: bash

   conda install --override-channels -c nvidia/label/cuda-12.8.1 -c conda-forge cuda
   nvcc --version

This installs development tools, not a system GPU driver. Under WSL2, use the
Windows NVIDIA driver and follow `NVIDIA's WSL instructions
<https://docs.nvidia.com/cuda/wsl-user-guide/index.html>`_; do not install a
Linux display driver inside WSL. Keep toolkit headers, libraries and ``nvcc``
from the same installation. A runtime-only package is insufficient to compile.
V100/V100S require CUDA 12.x compilation support; RTX 50 requires CUDA 12.8 or
newer. The helper checks the selected compiler's supported target architectures.

Once the driver and compiler are available, build from the C8 source directory:

.. code-block:: bash

   bash tools/build_kokkos.sh cuda --check
   C8_BUILD_JOBS=1 bash tools/build_kokkos.sh cuda

The helper detects the local NVIDIA GPU architecture. On a mixed-GPU host,
set ``C8_CUDA_DEVICE`` to the intended build target, for example
``C8_CUDA_DEVICE=0 bash tools/build_kokkos.sh cuda``. This selects the build
target, not the device used by a later simulation. A known target can also be
selected with ``C8_KOKKOS_PROFILE``, for example ``cuda-volta70`` for V100/V100S.
The toolkit must support that target.

**HIP / ROCm or Hygon DTK**

Activate the site's GPU software environment and select a profile matching
both its compiler and GPU architecture. For the supplied Z100L / DTK 22.10.1
profile:

.. code-block:: bash

   source /opt/dtk-22.10.1/env.sh
   hipcc --version
   python tools/check_hip_runtime.py
   export C8_KOKKOS_PROFILE=hip-vega906-dtk221001
   bash tools/build_kokkos.sh hip --check
   C8_BUILD_JOBS=1 bash tools/build_kokkos.sh hip

Adjust the environment path to the installation on your machine. Before building,
the runtime check above loads ``libamdhip64.so`` and queries visible devices; it
does not compile the application. A library-loading error points to the SDK or
its shared-library dependencies. A no-device error requires checking the kernel
driver, device permissions and visibility settings. This query does not validate
kernel execution; run the installed device helper and a small event afterward.

The kernel driver is separate from DTK. Seeing a card in ``lspci`` or successfully
compiling HIP code does not prove that the driver is loaded. Check ``lspci -nnk``
for a driver bound to the intended device. If no compute driver is bound, an
administrator must install the vendor package compatible with the GPU, operating
system and running kernel; unpacking DTK or changing user groups cannot replace
this step.

``hip-vega906-dtk221001`` declares Clang 14. For a gfx906 target with DTK 26.04
and Clang 17, ``hip-vega906-dtk2604`` supplies the matching compiler settings.
The latter has passed compiler/profile preflight only; complete application
and GPU validation are pending. Confirm the device architecture through the
runtime helper once the driver is working. Do not reuse an old build directory
after changing DTK. The build helper rejects directly declared compiler-major
mismatches; inspect ``conan profile show`` for inherited custom profiles.

``--check`` verifies build prerequisites without requiring a working GPU. It is
separate from ``tools/check_hip_runtime.py`` and the eventual event test.

The ``hip-vega90a`` profile is an example for a different ROCm/compiler setup;
it is not a universal HIP profile. The account also needs access to the GPU
device files, normally ``/dev/kfd`` and ``/dev/dri/renderD*``. Ask the system
administrator if compilation works but device access is denied.

Locate the installation
-----------------------

With the default workspace, the result is:

.. code-block:: text

   corsika8-workspace/
   ├── CORSIKA8-kokkos/          source
   ├── build/<backend>/deps/    dependency and build configuration
   └── install/<backend>/
       ├── bin/c8_air_shower
       └── share/corsika/data/

``C8_BUILD_JOBS`` controls compilation concurrency, not shower threads.
``C8_WORKSPACE`` changes the build/install root, while ``CONAN_HOME`` changes
Conan's separate cache. Set these before building when using another disk.
Use separate build directories after changing toolchain or GPU architecture.

The helper prints the native executable and model-data paths on successful
completion. It performs installation as part of the build command; no separate
``sudo make install`` is required for this user-owned workspace.

.. _installation-restore-environment:

Restore the environment in a new terminal
-----------------------------------------

For the Miniconda setup above:

.. code-block:: bash

   source "$HOME/miniconda3/etc/profile.d/conda.sh"
   conda activate corsika8

For venv, use this instead:

.. code-block:: bash

   source "$HOME/venvs/corsika8/bin/activate"

Then restore the common settings:

.. code-block:: bash

   export CC=/usr/bin/gcc
   export CXX=/usr/bin/g++
   export FC=/usr/bin/gfortran
   source "$HOME/.config/corsika8/fluka.sh"

Use your actual Conda and compiler paths if they differ. Omit the FLUKA source
command only for a build explicitly configured without FLUKA. For HIP, also
source the same ROCm/DTK environment used for the build. Include these commands
in batch-job scripts too, before selecting the executable and model-data path.

Check the installed program
---------------------------

For the OpenMP installation:

.. code-block:: bash

   export C8_INSTALL="$HOME/corsika8-workspace/install/openmp"
   export CORSIKA_DATA="$C8_INSTALL/share/corsika/data"
   test -x "$C8_INSTALL/bin/c8_air_shower"
   ldd "$C8_INSTALL/bin/c8_air_shower"
   "$C8_INSTALL/bin/c8_air_shower" --help

Use ``install/cuda`` or ``install/hip`` for the backend you built. Resolve any
``not found`` libraries before running. A successful ``--help`` only checks
the executable and option parser: continue with :doc:`first-shower` and the
:ref:`FLUKA proton-shower check <fluka-hadronic-check>` to check model
initialization and event completion. The first event can take longer while
PROPOSAL tables are prepared.

From the source directory, run the tests for the installed backend:

.. code-block:: bash

   ctest --test-dir ../build/openmp --output-on-failure -j1

Adapt the build path if ``C8_WORKSPACE`` differs. CUDA/HIP tests need the
matching GPU and runtime environment. Keep the first failure's full output
when diagnosing a build or test; rerunning with more compile jobs will not
resolve missing dependencies or insufficient memory.

Common installation failures
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 33 67

   * - Symptom
     - Action
   * - ``conan``, ``cmake`` or a Python module is missing
     - Restore the selected Conda/venv environment and repeat the tool checks.
   * - FLUKA library or runtime data cannot be found
     - Follow :doc:`fluka`; check both archives, ``FLUPRO`` and any cached
       ``C8_FLUKALIB`` path.
   * - CUDA compilation cannot find ``nvcc`` or rejects the GPU target
     - Install a development toolkit supporting that target and verify its
       host-compiler requirements. Check the driver separately.
   * - HIP compiles but cannot see a device
     - Restore ROCm/DTK, run ``tools/check_hip_runtime.py`` and check the
       system driver and device-file permissions.
   * - Compiler is killed or disk space runs out
     - Use ``C8_BUILD_JOBS=1`` and inspect RAM, disk and Conan-cache space.
       On WSL check the host Windows drive as well.
   * - Model or geomagnetic data are missing
     - Check submodules and point ``CORSIKA_DATA`` to the selected backend's
       installed ``share/corsika/data`` directory.
   * - Output directory already exists
     - Choose a new ``--filename``; do not create the final output directory
       before starting the event.

Update an existing installation
-------------------------------

Inspect ``git status`` and preserve local changes before updating. With the
build environment restored, run from the source directory:

.. code-block:: bash

   git pull --ff-only
   git submodule update --init --recursive
   bash tools/build_kokkos.sh openmp --check
   C8_BUILD_JOBS=1 bash tools/build_kokkos.sh openmp

Use the backend you installed. For HIP, restore its profile selection too.
Rebuild and install the complete backend so the executable, libraries and
device helper remain consistent; do not replace only the binary in an older
installation. Use a new build directory after changing the compiler or GPU
architecture.

Continue with :doc:`first-shower` to select the executable and runtime data.
The `build helper
<https://github.com/BossL668/CORSIKA8-kokkos/blob/d5297c43c041a22b43c65c322d9b51bc7ec8e397/tools/build_kokkos.sh>`_
and `backend profiles
<https://github.com/BossL668/CORSIKA8-kokkos/tree/d5297c43c041a22b43c65c322d9b51bc7ec8e397/externals/conan>`_
are the source references for this page.
