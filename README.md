# CORSIKA8-kokkos

[中文说明](README_CN.md) · [Application and backend guide](documentation/kokkos.rst)
· [Online installation tutorial](https://bossl668.github.io/CORSIKA8-kokkos/usage/installation.html)

CORSIKA 8 air-shower simulations with optional Kokkos electromagnetic
transport and radio calculation. The native `c8_air_shower` application uses
library interfaces for execution, particle scheduling, environment conversion
and output. This is an independent
research repository, not an official CORSIKA release.

## Latest changes (2026-11-28)

- Add optional spherical straight-ray radio propagation with
  `--radio-propagator curved` on native and Kokkos paths. It uses radial
  refractivity, precomputed slant integrals and numerical fallback, following
  the C7/CoREAS curved-atmosphere prescription. The default remains `flat`.
  See [model, configuration and tests](documentation/spherical_radio_propagation.rst).

## Changes (2026-11-25)

- Normalize layered Gladstone–Dale refractivity with the complete atmosphere's
  sea-level density. Pass the immutable reference density to every layer at
  construction, including USStdBK.
- Read independent refractivity with `--refractivity-file` on native, OpenMP and
  CUDA paths. The file specifies refractivity directly and bypasses the GD model.
  See [refractivity configuration](documentation/atmosphere_refractivity.rst).

## Changes (2026-11-12)

- Keep air-shower configuration and the event loop in `main`. Select direct or
  coordinated execution before model initialization, while retaining
  `make_sequence(...)` and `EAS.run()`.
- Obtain event processes and their writers from the existing process sequence;
  pass geometry and run settings separately through the application interface.
  Physics algorithms, backend defaults and persistent worker behavior are unchanged.

## Changes (2026-11-07)

- Tune HIP photon transport and radio kernel launch policies, including the
  tiled ZHS / CoREAS+ZHS path, while retaining the shared Kokkos physics code.
- Reuse GPU worker processes, models and device sessions across coordinated
  `kokkos-proposal` events (`-N > 1`) on CUDA and HIP. Each event has separate
  inputs, outputs and counters. GPU initialization starts with the first real
  request after the CPU prefix; early GPU initialization is disabled.
- Set the default `--gpu-min-batch` to **16384** particles. This is a dispatch
  threshold; static import size remains a separate scheduling control.

## Changes (2026-11-02)

- Add HIP device selection and multi-GPU coordination through the shared Kokkos
  backend, including PROPOSAL transport, optional EGS4 and device radio.
- Add a Hygon Z100 / DTK 22.10.1 build profile and installation checks. Preserve
  the shared physics algorithms while fixing HIP compiler and device-library
  compatibility in random numbers, geometry and numerical utilities.

## Changes (2026-10-29)

- Scale the automatic CPU-prefix splitting threshold with `--prefix-workers`,
  independently of the GPU count. A positive `--prefix-split-energy` still
  overrides the automatic value; serial-prefix behavior is unchanged.
- Record the resolved CPU splitting and GPU handoff energies in `CONFIG.json`.

## Changes (2026-10-28)

- Reorganize the code into shared Kokkos library modules, with public headers,
  inline implementations and compiled sources in their respective directories.
- Simplify application connections through shared adapters while retaining the
  native process sequence and `EAS.run()` entry. Update the installation helpers
  for this layout and the native application binaries.

## Source layout

```text
applications/c8_air_shower.cpp  native air-shower entry point
corsika/kokkos/                 public library headers
  application/cascade/         shared application adapters and runner
    atmosphere/                air scene policy
  environment/                 C8 environment export and geometry search
  em/                          electromagnetic models and native table queries
  radio/                       shared radio support and medium-specific propagation
  scheduling/                  particle exchange and CPU/device coordination
corsika/detail/kokkos/          corresponding inline/template implementations
src/kokkos/                    compiled library implementations
externals/conan/               dependency recipes and backend profiles
tests/kokkos/                  subsystem tests
```

See [library responsibilities](corsika/kokkos/README.md). The application constructs
the environment, models and observers; `CascadeExtension` connects those objects
to the selected backend. Numerical implementations and scheduling stay in the
library. Public headers are `.hpp`; inline implementations are `.inl` under
`corsika/detail/`. There is no Python application launcher.

## Install on Linux

The following steps start from a fresh Linux account (Ubuntu 22.04/24.04 or WSL2
examples). Choose **Miniconda/Miniforge or venv**, then **OpenMP, CUDA or HIP**; you
do not need to build OpenMP before a GPU backend. All use **FLUKA by default**.
Prepare FLUKA before starting a dependency build. Commands run in Bash.

Requirements: a C++17 compiler (GCC 11+), compatible GFortran, CMake 3.24–3.x,
Conan 2 and Python build tools. Kokkos is pinned to 4.7.03. Allow tens of GiB for
source, dependency caches and builds, plus simulation data; multiple backends
need more space. On WSL check free space on the Windows drive holding the VHDX
as well as `df -h` and `free -h`. Start with **one compile job**.

### 1. System tools and FLUKA

On Ubuntu, install the host tools (no GPU driver is installed by this command):

```bash
sudo apt-get update
sudo apt-get install -y build-essential gfortran git curl ca-certificates \
  python3-venv python3-dev pkg-config autoconf automake libtool bison flex \
  patch unzip bzip2 xz-utils perl
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export FC=/usr/bin/gfortran
```

Without sudo, use the site's compiler modules or ask the administrator for these
tools. Keep C++, Fortran and the Conan compiler profile consistent; this guide
uses system compilers even when Conda supplies the build tools.

#### Download the FLUKA binary and data packages

FLUKA supplies the default low-energy hadronic model on the CPU, including in
CUDA and HIP builds. It is separately licensed and **not downloaded by the
build helper**. Follow the
[official C8 FLUKA instructions](https://gitlab.iap.kit.edu/AirShowerPhysics/corsika/-/blob/main/README.md#enabling-fluka-support)
and the steps below. The
[Wiki: install and configure FLUKA](https://bossl668.github.io/CORSIKA8-kokkos/usage/fluka.html)
provides more detail and troubleshooting.

1. Check the machine and compiler: `uname -m`, `"$FC" --version`, and
   `ldd --version` (glibc).
2. Register at the [FLUKA collaboration download portal](https://www.fluka.eu/Fluka/www/htmls/fluka.php?id=secured_intro).
   After receiving a FLUKA user ID, sign in to **Download FLUKA binary packages**.
3. Select the **Linux x86-64 GFortran binary package** matching the target
   compiler and glibc requirements, plus the **data package for that release**.
   Download both, for example into `$HOME/Downloads/fluka/`. WSL2 uses the Linux
   package too. Full FLUKA source and Flair are not required.

**Which version?** On **1 December 2026**, the portal lists **FLUKA 2025.1.4**
(released 9 June 2026). Use that release for a new installation if its package
matches your compiler/host, then complete the checks below. Official C8 does
not prescribe a specific release. This is a download recommendation, not a
claim that the new release has passed this project's physics validation:
the existing local library checked for this guide reports `2025.0.0` through
C8's version probe. To reproduce an existing study, retain its exact binary
and data packages rather than upgrading silently.

The required archive is `libflukahp.a` containing `ndmhep.o`. The separate
CERN FLUKA distribution is not a drop-in replacement for this interface.
Use the actual archive filenames from the portal; a respin can share its base
release's data package. Older filenames in installation examples do not pin
the version required by C8.

#### Extract, configure and check FLUKA

Use a new directory for each installation; do not extract over an older release.
The example uses `$HOME/opt/fluka/2025.1.4`, separate from C8 and its output.
Create an environment file (edit it instead if it already exists):

```bash
mkdir -p "$HOME/.config/corsika8"
cat > "$HOME/.config/corsika8/fluka.sh" <<'EOF'
export FLUPRO="$HOME/opt/fluka/2025.1.4"
export FLUFOR=gfortran
export GFORFLU=/usr/bin/gfortran
export FC="$GFORFLU"
EOF
source "$HOME/.config/corsika8/fluka.sh"
mkdir -p "$FLUPRO"
```

Adjust the release directory and compiler path to the packages you selected.
At the prompts below enter each downloaded file's absolute path, starting
with `/`, without surrounding quotes. Inspect and extract **both** archives:

```bash
read -r -e -p "Binary archive (absolute path): " c8_fluka_binary
read -r -e -p "Data archive (absolute path): " c8_fluka_data
tar -tf "$c8_fluka_binary" | sed -n '1,12p'
tar -tf "$c8_fluka_data" | sed -n '1,12p'
tar -xf "$c8_fluka_binary" -C "$FLUPRO"
tar -xf "$c8_fluka_data" -C "$FLUPRO"
sha256sum "$c8_fluka_binary" "$c8_fluka_data" > "$FLUPRO/package-sha256.txt"
```

`FLUPRO` must directly contain `libflukahp.a`, the supplied `makefile` (or
`Makefile`), `flutil/` and the runtime data. If extraction adds an outer
directory, point `FLUPRO` to the directory containing the library and ensure
the data are there too. Keep the entire data package, including subdirectories.
The checksum file records the packages used; compare against the publisher's
checksums too if provided. Then build the supplied utilities and check:

```bash
(cd "$FLUPRO" && make -j1)
test -r "$FLUPRO/libflukahp.a" && echo "FLUKA library found"
ar t "$FLUPRO/libflukahp.a" | grep -x ndmhep.o
test -x "$FLUPRO/flukahp" && echo "FLUKA executable built"
ldd "$FLUPRO/flukahp"
```

Require successful `make`, a printed `ndmhep.o`, and no `not found` libraries.
This follows the [FLUKA installation manual](https://www.fluka.eu/Fluka/www/html/content/manuals/online/3.2.1.html).
C8 links the library; it does not launch the standalone `flukahp` executable
per interaction. Do not modify the original library to remove random-number
routines: C8 prepares its own copy during the build.

**In every build/run terminal and batch job**, restore the compiler environment
and run `source "$HOME/.config/corsika8/fluka.sh"`. You may add that line once
to `~/.bashrc` for interactive Bash. `FLUPRO` is still required at runtime;
installing C8 does not copy the licensed FLUKA data into `CORSIKA_DATA`.

The build helper enables FLUKA by default. After preparing the build tools and
source in the next sections, its check/build commands must find this installation.
To specify it explicitly, append
`-DWITH_FLUKA=ON -DC8_FLUKALIB="$FLUPRO/libflukahp.a"` to both commands.
`C8_FLUKALIB` is a **library file**, while `FLUPRO` is the **complete directory**.
When changing installations, pass the new library path explicitly and rebuild
so an old CMake cache cannot select a different library. Configuration must
report `FLUKA support is enabled.` The Wiki also provides a
[small proton-shower check](https://bossl668.github.io/CORSIKA8-kokkos/usage/fluka.html#fluka-hadronic-check)
after installation.

If you deliberately want a learning build without FLUKA, append
`-DWITH_FLUKA=OFF` to **both the check and build commands** below. The air-shower
low-energy hadronic model then uses UrQMD. This changes the physics configuration.
The default high-energy model is SIBYLL-2.3d; other models remain selectable.

### 2. Choose one build-tool environment

Miniconda/Miniforge and Python `venv` are alternative ways to install the tools.
Python is still needed for Conan and build-time particle-property generation;
the shower application is a **native binary**, with no Python launcher.
Do not activate Conda and venv simultaneously.

#### Option A: Miniconda or an existing Conda installation

If Conda already works, skip the installer and create the environment below.
Otherwise, for **Linux x86-64** (including x86-64 WSL), download Miniconda:

```bash
mkdir -p "$HOME/Downloads"
cd "$HOME/Downloads"
curl -fLO https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
sha256sum Miniconda3-latest-Linux-x86_64.sh
```

Compare the checksum with the same file in the
[official installer index](https://repo.anaconda.com/miniconda/), then run:

```bash
bash Miniconda3-latest-Linux-x86_64.sh
# With the default installation directory:
source "$HOME/miniconda3/etc/profile.d/conda.sh"
```

Follow the installer prompts; do not overwrite an existing Conda installation.
For ARM or other systems, select the matching installer from the
[installation guide](https://www.anaconda.com/docs/getting-started/installation).
[Miniforge](https://github.com/conda-forge/miniforge#install) is also suitable;
source its own `etc/profile.d/conda.sh` instead. The remaining commands are the same:

```bash
conda create -n corsika8 --override-channels -c conda-forge \
  python=3.11 pip cmake=3.31 ninja numpy=1.26.4 pyyaml lxml
conda activate corsika8
python -m pip install 'conan>=2,<3' particle==0.25.1 hepunits==2.4.1
```

Use another environment name if `corsika8` already exists. Installing Conda
compilers as well as the system compilers is unnecessary for this route.

#### Option B: Python venv, without Conda

```bash
python3 -m venv "$HOME/venvs/corsika8"
source "$HOME/venvs/corsika8/bin/activate"
python -m pip install --upgrade pip
python -m pip install 'conan>=2,<3' 'cmake>=3.24,<4' ninja \
  particle==0.25.1 hepunits==2.4.1 numpy==1.26.4 pyyaml lxml
```

With either route, check the active tools:

```bash
python -c 'import particle, hepunits, numpy; print("Build Python packages OK")'
cmake --version
conan --version
"$CXX" --version
"$FC" --version
```

In each new terminal, reactivate the selected environment and restore the compiler
and FLUKA variables before building/running. `particle` and `hepunits` are build
requirements, not plotting packages. Optional analysis tools such as `matplotlib`
and `pyarrow` can be installed later.

#### Resume in a new terminal

For the Miniconda installation above:

```bash
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate corsika8
```

For the venv alternative, use this instead:

```bash
source "$HOME/venvs/corsika8/bin/activate"
```

Then restore the system compilers and the FLUKA environment created in step 1:

```bash
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export FC=/usr/bin/gfortran
source "$HOME/.config/corsika8/fluka.sh"
```

For a site-provided Conda installation or compiler module, use its actual paths.
Omit the FLUKA line only if you deliberately built with `-DWITH_FLUKA=OFF`.
For HIP, also source the same ROCm/DTK environment used for compilation. Include
these steps in batch-job scripts too; the executable still needs its runtime
libraries and model-data paths after the build has finished.

### 3. Get the source and check Conan

```bash
mkdir -p "$HOME/corsika8-workspace"
cd "$HOME/corsika8-workspace"
git clone --recursive --branch CORSIKA8-kokkos \
  https://github.com/BossL668/CORSIKA8-kokkos.git
cd CORSIKA8-kokkos
git submodule status --recursive
conan remote list
```

A leading `-` in submodule status means it is missing: run
`git submodule update --init --recursive`. GitHub source ZIPs omit submodules;
use a recursive clone for these instructions. Pinned model data and CONEX must
be present, even if you are not using CONEX. IGRF14 is bundled in
`resources/GeoMag/IGRF14.COF` and automatically copied/installed into the standard
`GeoMag` data directory.

The helper creates a **missing** default Conan profile with `conan profile detect`;
it never overwrites an existing one. You can inspect/create it beforehand:

```bash
# Run only if no default profile exists:
conan profile path default || conan profile detect
conan profile show -pr:h default -pr:b default
```

Check that the compiler major version matches `g++ --version`. With GCC, use
`libstdc++11`; the helper requests C++17 for host dependencies. Existing profiles
must be reviewed after changing compilers. If ConanCenter is absent from the
remote list, add it once:

```bash
conan remote add conancenter https://center2.conan.io
```

The helper exports the recipes in `externals/conan/` and builds missing packages,
including Kokkos and PROPOSAL's native-table export interface. This recipe export
is a build operation, not physics-table generation. CMake also downloads/builds
Pythia and TAUOLA by default. You do not need another machine's `build/external`
or preinstalled model paths. Initial installation needs access to the dependency
and model download sites; do not mix old PROPOSAL libraries with new headers.

### 4. NVIDIA toolkit (CUDA users only)

OpenMP users skip this step. CUDA builds need a working NVIDIA driver **and** the
development toolkit containing `nvcc`. Check them separately:

```bash
nvidia-smi
nvcc --version
```

The CUDA version shown by `nvidia-smi` is driver capability, not the installed
compiler version. If a compatible toolkit already exists, use it. Otherwise
follow [NVIDIA's installation guide](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-installation-guide-linux/index.html)
for the toolkit and supported host compiler. In the Conda environment above,
one toolkit option supporting the listed Volta through Blackwell targets is:

```bash
conda install --override-channels -c nvidia/label/cuda-12.8.1 -c conda-forge cuda
nvcc --version
```

This does not install a system driver. WSL uses the Windows NVIDIA driver; follow
[NVIDIA's WSL guidance](https://docs.nvidia.com/cuda/wsl-user-guide/index.html).
A runtime-only CUDA package does not replace `nvcc`. Do not mix headers and
libraries from different toolkit installations. V100/V100S need CUDA 12.x for
compilation; CUDA 13 removed these targets. RTX 50 needs CUDA 12.8 or newer.
The helper checks whether the selected `nvcc` supports the target before building.

### 5. Check, build and install

**HIP users:** first complete the [ROCm / Hygon DTK setup](#hip-rocm--hygon-dtk)
below instead of the NVIDIA toolkit step. The common host tools, FLUKA and
Conda/venv setup above still apply.

Run from the source directory, with the selected environment active and FLUKA
ready. `--check` prints the selected profile and checks prerequisites without
fetching dependencies, compiling, or installing. Select the backend you need:

```bash
# CPU-only: no NVIDIA driver/toolkit required
bash tools/build_kokkos.sh openmp --check
C8_BUILD_JOBS=1 bash tools/build_kokkos.sh openmp

# NVIDIA: detect the local GPU architecture, then build and install
bash tools/build_kokkos.sh cuda --check
C8_BUILD_JOBS=1 bash tools/build_kokkos.sh cuda
```

The full command performs **data preparation → Conan dependencies → CMake
configuration → compilation → installation**. It prints the binary and data
paths on completion. `C8_BUILD_JOBS=1` limits build concurrency, not simulation
threads. Increase it only when RAM permits. No `sudo make install` is needed.

CUDA auto-detection selects one of the supplied profiles:

| GPU example | Compute capability | Profile |
|---|---|---|
| V100 / V100S | 7.0 | `cuda-volta70` |
| T4 / RTX 20 | 7.5 | `cuda-turing75` |
| A100 | 8.0 | `cuda-ampere80` |
| A10 / RTX 30 | 8.6 | `cuda-ampere86` |
| L20 / RTX 40 | 8.9 | `cuda-ada89` |
| H100 | 9.0 | `cuda-hopper90` |
| RTX 50 | 12.0 | `cuda-blackwell120` |

On a mixed-GPU host, select the physical `nvidia-smi` index/UUID used as the
**build target**. This does not set the device used by a later simulation:

```bash
C8_CUDA_DEVICE=0 bash tools/build_kokkos.sh cuda
```

For a known target on a build host without that GPU, choose the profile explicitly;
a compatible CUDA toolkit is still required:

```bash
C8_KOKKOS_PROFILE=cuda-volta70 bash tools/build_kokkos.sh cuda
```

Unknown/mixed capabilities are rejected rather than guessed. GPU profiles here
inherit the default compiler profile. `C8_KOKKOS_PROFILE` also accepts a custom
profile path; `C8_KOKKOS_OPENMP_PROFILE` and `C8_BUILD_PROFILE` override CPU-host
and build-tool profiles. HIP/SYCL require their toolchains and explicit profiles;
the automatic GPU detection in this helper is for NVIDIA CUDA.

Default layout:

```text
corsika8-workspace/
├── CORSIKA8-kokkos/                 source
├── build/{openmp,cuda,hip}/deps/    independent dependency descriptors
└── install/{openmp,cuda,hip}/
    ├── bin/c8_air_shower            native executable
    └── share/corsika/data/          installed model/geomagnetic data
```

To put builds/installations on a larger disk, set `C8_WORKSPACE=/path/to/workspace`
in every helper invocation. Conan's separate cache is under `~/.conan2` by default;
set `CONAN_HOME=/path/to/conan-cache` **before** detecting profiles/installing
packages if that cache also needs relocating. Inspect disk space before a full
build. Use fresh backend directories after changing compiler, architecture or ABI.

`openmp,cuda` builds both independent installations in sequence. The optional
`cuda-openmp` backend builds one combined binary in a separate prefix; it still
requires a working NVIDIA runtime even when selecting OpenMP. A CPU-only server
should use the independent `openmp` build.

For manual CMake integration with an externally installed Kokkos, see the
[backend guide](documentation/kokkos.rst). Add `-DWITH_FLUKA=ON` to manual CMake
commands when using the default scientific configuration described here.

### HIP: ROCm / Hygon DTK

The tested Hygon configuration uses **DTK 22.10.1**, its HIP compiler
(Clang 14), **gfx906 / Z100L**, GCC/GFortran 11 and Kokkos 4.7.03. A newer
ROCm installation needs its own matching compiler profile; the bundled
`hip-vega90a` profile is an example, not a validation claim for that hardware.
The installer does not replace a system GPU driver or install DTK. Source builds
of dependencies also need Perl with `IPC::Cmd` (`perl-core` / `perl-IPC-Cmd`
on RPM-based systems); check with `perl -MIPC::Cmd -e 1`.

The kernel driver and the DTK user-space SDK are separate prerequisites. A card
listed by `lspci` does not establish that its compute driver is loaded. Check
`lspci -nnk` for a driver bound to the intended card, and use the vendor's driver
package for the installed GPU, distribution and running kernel. Unpacking DTK
or adding the account to a group cannot supply a missing kernel driver.

Activate the Conda/venv build environment prepared above, then source the
site's DTK environment (adjust this path if needed):

```bash
source /opt/dtk-22.10.1/env.sh
hipcc --version
hipconfig -R
hipconfig -l
python tools/check_hip_runtime.py
ls -l /dev/kfd /dev/dri/renderD*
id
```

Run the Python check from the source directory. It calls the HIP runtime's
device query without compiling CORSIKA. A missing runtime library indicates an
environment/library setup problem; zero devices or a runtime error requires
checking the driver, device permissions and visibility settings before a shower
test. Device discovery alone does not validate kernel execution.

The account must have read/write access to the GPU device files at runtime.
On systems that use `video` and `render` groups, an administrator can add the
account with `sudo usermod -aG video,render "$USER"`; log out and back in
afterward. A successful compilation alone does not establish GPU access.

Select the profile matching the **active compiler**, not just the card name:

| GPU target | SDK/compiler | Profile | Validation scope |
| --- | --- | --- | --- |
| gfx906 | DTK 22.10.1 / Clang 14 | `hip-vega906-dtk221001` | Previously tested Z100L configuration |
| gfx906 | DTK 26.04 / Clang 17 | `hip-vega906-dtk2604` | Compiler/profile preflight only; full application and GPU validation pending |

The helper rejects a compiler-major mismatch declared directly in a profile.
For an inherited custom profile, also inspect `conan profile show` and verify
the resolved compiler settings. Do not reuse an old build/cache configuration
after changing the toolkit. On a new card, confirm its architecture using the
runtime device query rather than inferring it from the product name alone.

From the source directory, with `FLUPRO` still pointing to the complete licensed
FLUKA installation:

```bash
export C8_KOKKOS_PROFILE=hip-vega906-dtk221001
# For DTK 26.04 / Clang 17 targeting gfx906, use hip-vega906-dtk2604 instead.
bash tools/build_kokkos.sh hip --check
C8_BUILD_JOBS=1 bash tools/build_kokkos.sh hip
```

The helper selects the HIP compiler, supplies the DTK CMake search paths and
sets the architecture for HIP and `hipcc` compilation. The Kokkos recipe enables
explicit HIP kernel launch bounds needed by this toolchain. Build and installation
directories are `build/hip` and `install/hip`; use a fresh directory after changing
DTK/ROCm, the compiler or GPU architecture. Python is only a build dependency;
the application entry remains a native binary.

`--check` checks build prerequisites and the selected profile; it does not run
a GPU kernel or verify the device driver. Keep the runtime check above separate
from this build-only check, especially when compiling on a host without GPU access.

From the workspace directory, first check the installed helper and run a small
single-GPU event:

```bash
source /opt/dtk-22.10.1/env.sh
export CORSIKA_DATA="$PWD/install/hip/share/corsika/data"
install/hip/bin/c8_hip_devices
install/hip/bin/c8_air_shower --pdg 22 --energy 10 --nevent 1 \
  --em-backend kokkos-proposal --radio-backend kokkos \
  --kokkos-execution hip --device 0 --gpu-memory-fraction 0.9 \
  --filename hip-smoke
```

Use a new output name each time. Keep `c8_hip_devices` beside `c8_air_shower`;
the coordinator queries devices in a separate process before creating workers.
For eight GPUs **cooperating on one shower**, select the listed device ordinals:

```bash
install/hip/bin/c8_air_shower --pdg 2212 --energy 1e5 --nevent 1 \
  --em-backend kokkos-proposal --radio-backend kokkos --kokkos-execution hip \
  --device 0,1,2,3,4,5,6,7 --prefix-workers 16 \
  --gpu-memory-fraction 0.9 --filename hip-eight-gpu
```

The CPU-prefix worker count is independent of the GPU count. To process independent
showers instead, launch separate commands with a single `--device` each and distinct
seeds/output directories. The listed memory fraction applies to each selected GPU.
`--em-backend kokkos-egs4` is available when EGS4 was enabled at build time with
`-DCORSIKA_ENABLE_EGS4=ON`; PROPOSAL remains the explicit choice in these examples.

## Run the native binary

Start with one **10 GeV photon** to check installation and output; this is not a
performance or physics acceptance test. From the workspace directory, run the
example for the backend you installed. Keep the build environment activated and
`FLUPRO` set. The final output directory must not already exist:

```bash
cd "$HOME/corsika8-workspace"   # or your C8_WORKSPACE
mkdir -p results

# OpenMP installation
export CORSIKA_DATA="$PWD/install/openmp/share/corsika/data"
install/openmp/bin/c8_air_shower --help
install/openmp/bin/c8_air_shower --pdg 22 --energy 10 --nevent 1 \
  --seed 18641 --filename results/smoke-openmp \
  --em-backend kokkos-proposal --kokkos-execution openmp \
  --kokkos-num-threads 1 --radio-backend kokkos

# CUDA installation
export CORSIKA_DATA="$PWD/install/cuda/share/corsika/data"
install/cuda/bin/c8_air_shower --help
install/cuda/bin/c8_air_shower --pdg 22 --energy 10 --nevent 1 \
  --seed 18641 --filename results/smoke-cuda \
  --em-backend kokkos-proposal --kokkos-execution cuda --device 0 \
  --gpu-memory-fraction 0.70 --radio-backend kokkos
```

For either run, check that it exits successfully and inspect the output directory
and run log. Low-energy radio can be weak or empty; that alone is not an
installation failure. The first run may spend time preparing native PROPOSAL
tables and caches; subsequent runs reuse compatible data. No hand-prepared
`.c8emrt` file is needed. Retain the same environment for shared-library lookup:
`ldd install/cuda/bin/c8_air_shower` (or the OpenMP path) should show no `not found`.

The default EM/radio selections are scalar PROPOSAL/CPU; select Kokkos explicitly
as above. `--pdg 2212 --energy 1e4` instead requests a 10 TeV proton shower. Extra
photons from positrons removed at the tracking cut are disabled by default;
in-flight annihilation is retained. Use `--help` for physical settings and outputs.

For atmospheric showers, `--device 0,1,2,3` distributes one shower across four
GPUs. `--prefix-workers 16` enables the independent CPU prefix stage.
For `P` prefix workers, the automatic CPU splitting energy is
`primary_energy / (96 * P)`; use `--prefix-split-energy <GeV>` to override it.
This threshold is independent of the GPU handoff threshold. Changing it can
change subshower grouping and subsequent random histories.
`--gpu-min-batch` defaults to **16384** particles and controls GPU dispatch and
small-batch checkpoints. `C8_STATIC_FRONTIER_IMPORT_BATCH` separately controls
how many static roots a worker imports at a time (1–65536). These settings do not
change physics cuts or specify a fixed GPU batch size or thread count. Tune them
for the workload and device; a larger value is not always faster.

### Multiple events and worker reuse

For CUDA/HIP coordinated `kokkos-proposal` runs, `-N > 1` reuses GPU workers by
default. Coordination is used with multiple GPUs, or with one GPU and a positive
`--prefix-workers` value. For example, from the workspace directory:

```bash
export CORSIKA_DATA="$PWD/install/cuda/share/corsika/data"
install/cuda/bin/c8_air_shower --pdg 2212 --energy 1e5 --nevent 10 \
  --seed 18641 --filename results/cuda-four-gpu \
  --em-backend kokkos-proposal --radio-backend kokkos --kokkos-execution cuda \
  --device 0,1,2,3 --gpu-memory-fraction 0.90
```

For HIP, use `install/hip`, `--kokkos-execution hip` and device indices reported
by `c8_hip_devices`. Add `--prefix-workers 16` if CPU prefix parallelism is
appropriate; it is independent of the GPU count. All events use the same selected
devices. Independent one-GPU showers instead need separate commands with distinct
device indices, seeds and output directories.

The first CPU prefix completes before GPU workers start. Their first real request
initializes the GPU backend; later events reuse it, with event-local state reset.
Native CPU random streams continue within each worker, so compare with separate
cold-start events statistically, not by requiring identical particle histories.
Use `--persistent-workers=false` for fresh workers per coordinated event. EGS4
still uses fresh workers. A direct single-process run already reuses its models
and backend through its event loop and does not use this coordinator option.

Coordinated results are under `seed_<seed>/merged/` for `-N > 1`, with event
`TIMING.json` files and a top-level batch total. Persistent-process timings and
logs are under `worker_pool/`; per-request times exclude process startup and
must not be presented as full-run wall time. The first event can include table
and device initialization. Keep it separate when reporting steady-state timings.

`--gpu-memory-fraction` budgets a fraction of available device memory when the
backend initializes, not a fixed fraction of the card's total capacity. See the
[backend guide](documentation/kokkos.rst) and
[multi-GPU guide (Chinese)](documentation/native_multigpu_CN.md) for details.

## Checks, troubleshooting and updates

```bash
# From the source directory; use your actual build path if C8_WORKSPACE differs
ctest --test-dir ../build/openmp --output-on-failure -j1
# CUDA/HIP tests require a working GPU and the matching build directory.
```

| Symptom | What to check |
|---|---|
| `conan`, `cmake` or Python module missing | Reactivate the chosen Conda/venv environment; install the build packages above. |
| FLUKA missing or incompatible | Follow the [FLUKA installation and troubleshooting guide](https://bossl668.github.io/CORSIKA8-kokkos/usage/fluka.html): check both packages, `FLUPRO`, `ndmhep.o`, compiler compatibility and the cached library path. |
| `nvcc` missing / target unsupported | Install the full compatible toolkit; check `nvcc --version` separately from `nvidia-smi`. |
| Mixed GPU architectures | Use `C8_CUDA_DEVICE` or an explicit target profile; use a separate build for another target. |
| HIP device query or runtime fails | Source the same DTK/ROCm environment used to build; check device-file permissions and run the installed `c8_hip_devices`. |
| Conan downloads fail | Check the remote list and network/proxy settings; rerun the same command after fixing access. |
| `Killed`, OOM or disk-full error | Keep `C8_BUILD_JOBS=1`, check RAM, build/Conan-cache space and the Windows disk on WSL. |
| Runtime library `not found` | Activate the build environment; inspect `ldd`, without copying arbitrary libraries from another installation. |
| Data file / IGRF error | Set `CORSIKA_DATA` to the installed backend's `share/corsika/data`; check recursive submodules. |
| Output directory already exists | Choose a new `--filename`; do not overwrite a previous shower. |

To update an existing checkout, first review local edits with `git status`, then:

```bash
git pull --ff-only
git submodule update --init --recursive
bash tools/build_kokkos.sh openmp   # or the backend you installed
```

For HIP updates, source DTK/ROCm again and restore `C8_KOKKOS_PROFILE` before
running `bash tools/build_kokkos.sh hip`. The helper re-exports the bundled Conan
recipes, including the Kokkos HIP launch configuration, and installs the matching
device-query helper. Rebuild and install the backend as a unit instead of copying
only the executable into an older installation.

Use new build/install directories when changing compilers, architecture or the
dependency ABI. Keep simulation data outside source/build directories. Rebuilding
a backend does not require deleting unrelated simulation results.

## CORSIKA references and license

CORSIKA 8 is distributed under the [BSD 3-Clause license](LICENSE). Additional
models and dependencies retain their own licenses; FLUKA is not redistributed.
Please read [USING_COLLABORATING.md](USING_COLLABORATING.md) and
[CONTRIBUTING.md](CONTRIBUTING.md).

When using CORSIKA 8, cite [the framework paper](https://doi.org/10.1007/s41781-018-0013-0)
and [the radio paper](https://doi.org/10.1016/j.astropartphys.2024.103072), together
with the applicable physics models.

## Earlier updates

These entries retain the published timeline and describe the versions released
on their respective dates; use the instructions above for the current layout.

Changes (2026-10-23):

- Reduce global atomic traffic for GPU radio diagnostic counters by accumulating
  them locally and combining them within each team on tiled ZHS/CoREAS+ZHS work.
  CoREAS-only, small-track and sparse-observer paths retain their existing
  counter updates. No new command-line option is required.
- Radio formulas, propagation, waveform accumulation, physics cuts and thinning
  are unchanged. CPU/OpenMP radio execution retains its existing implementation.

Changes (2026-10-20):

- Installation fixes: use versioned Miniforge installer/checksum assets; add
  RTX 50-series compute-capability 12.0 profiles (`BLACKWELL120`, CUDA 12.8+).
- Preserve Conan's backend and architecture selection when configuring with
  a toolchain file, so the build flags and installed manifest agree.
- Fix compilation of read-only particle adapters when stopped-positron
  annihilation is disabled; its default and all physics algorithms are unchanged.
- Clarify FLUKA checks and first CUDA-run diagnostics. See the
  [installation feedback and fixes](documentation/installation_feedback_20261020_CN.md).

Changes (2026-10-19):

- Optional **static CPU-parallel prefix**: `--prefix-workers N` advances
  independent CPU subshowers before handing their combined EM/muon frontier
  to the selected GPUs. The CPU process count is independent of the GPU count;
  both one-GPU and multi-GPU continuation are supported with `kokkos-proposal`.
  The default remains the serial prefix; no dynamic redistribution is added.
- `--prefix-split-energy` controls the CPU splitting threshold, not a physics
  cut. `C8_STATIC_FRONTIER_IMPORT_BATCH` optionally controls static GPU-root
  import chunks independently of `--gpu-min-batch`; unset retains the old rule.
- CPU handoff preserves particle species (including nuclei and hadrons), kinetic
  energy, weights, transport identity and logical environment ownership. CPU
  and GPU descendants use disjoint history ranges; signed radio fields and
  profiles include the bootstrap and every completed worker exactly once.
- The coordinator no longer reserves the large shower stack frame, and SHA256
  file reads use a heap buffer. Added handoff, namespace and small-stack tests.
  Physics models, CDF algorithms, cuts, thinning and stopped-positron defaults
  are unchanged. Parallel splitting changes subsequent random histories and
  may be slower for low-energy events; it is not enabled automatically.

See [prefix options and examples](documentation/native_multigpu_CN.md#静态-cpu-并行前缀2026-10-19).

Changes (2026-10-15):

- The air-shower Kokkos path now exports C8's environment-node hierarchy,
  including parent/child and excluded-node relations, and shares C8's ordered
  boundary-search logic. The observation plane remains a separate step limit.
- Curved sphere intersections use stable quartic factorization; the parallel-field
  transport projection is corrected. No per-step residual scan or bisection
  fallback is introduced. This does not promise bitwise-identical trajectories.
- Logical environment-node IDs survive device queues, CPU fallback and static
  multi-GPU handoff. Full-tree runs require the new V2 frontier format; regenerate
  older V1 frontiers before using them with this path.
- Extra two-photon emission from positrons removed at the energy cut is now
  **disabled by default**, matching original C8, on both scalar and shared Kokkos
  cut paths. **In-flight positron annihilation remains enabled.** Rebuild both
  CPU and GPU binaries; do not mix samples with different stopped-cut policies.
- The existing native-CDF policy is retained: photon pair production and muon
  bremsstrahlung use native-table inversion on the accelerated path; electron
  and muon direct electron-pair final states use CPU PROPOSAL because their
  conditional asymmetry tables are unavailable. No pair-splitting rejection
  sampler or experimental CDF-derivative/inverse-loss optimization is enabled.

Application interfaces retained from the previous release:

- The air application selects EM physics with `--em-backend proposal`,
  `kokkos-proposal` or `kokkos-egs4`; execution hardware is selected separately.
- Unified `--device`: one GPU ID selects a single-GPU shower; multiple IDs
  select native C++ multi-GPU coordination for the same shower.
- The optional C++/Kokkos EGS4 backend is a regular CORSIKA module, with its
  AIR-NTP table bundled and embedded at build time. No external C7 installation
  or runtime table-path argument is required.
- Application bindings and run sessions encapsulate backend setup and reuse;
  the main air-shower application remains the entry point for both EM backends.

Tiny-batch CPU fallback and tail-repartitioning experiments are not production
defaults. Module-level speedups must not be interpreted as whole-shower speedups.

Air application update (2026-09-23): `c8_air_shower` now defaults to
`--profile-crossings original-c8` (forward crossings, closed endpoints).
`forward` selects forward half-open counts; `both` selects positive weighted
crossings in either direction. CPU writers and Kokkos CUDA/OpenMP share the
policy; transport, radio tracks, cuts and deposited energy are unchanged.
Rebuild and reinstall; do not mix profile cohorts using different conventions.
See [counting semantics and runnable examples](documentation/profile_crossings_CN.md).

Historical note (2026-09-20): an additional stopped-positron two-photon model
was introduced at the energy cut. Its implementation is retained, but the
2026-10-15 default disables it to match original C8. The
[original implementation note](documentation/stopped_positron_annihilation_20260920_CN.md)
describes the earlier enabled policy, not the current default.
