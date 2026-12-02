Install and configure FLUKA
===========================

FLUKA provides the air-shower application's low-energy hadronic interactions
when FLUKA support is enabled. It is a CPU library and is needed for the default
OpenMP, CUDA and HIP builds alike. It is separate from the electromagnetic
backend and the GPU driver.

Follow this page after installing the host compilers in :doc:`installation`.
The procedure follows the `official CORSIKA 8 instructions`_ and the
`FLUKA installation manual`_. FLUKA is separately licensed: register and
download it from its publisher; the CORSIKA build helper does not download it.

1. Select the distribution and version
--------------------------------------

Use the **FLUKA collaboration distribution from fluka.eu**. The current C8
interface requires ``libflukahp.a`` with the archive member ``ndmhep.o``.
The separately distributed CERN FLUKA package is not a drop-in replacement
for this interface; renaming its library does not make it compatible.

As checked on **1 December 2026**, the `FLUKA download portal`_ advertises
**FLUKA 2025.1.4**, released on 9 June 2026. For a new installation, select that
release and the matching data package, then perform the checks below. The
official C8 installation instructions do not prescribe a specific FLUKA
release. Older release numbers in FLUKA's installation examples are examples
of filenames, not a C8 version requirement.

.. note::

   Availability and project validation are different. The existing local
   installation checked for this guide reports ``2025.0.0`` through C8's
   library-version probe; a fresh installation of the advertised 2025.1.4
   package has not been validated here. For reproduction of an existing
   study, use its recorded binary and data packages. Retain their exact
   filenames and checksums: an embedded version string alone need not
   distinguish every download respin.

Check the target machine and the Fortran compiler **before downloading**:

.. code-block:: bash

   uname -m
   /usr/bin/gfortran --version
   ldd --version

These instructions assume ``x86_64`` Linux. WSL2 also uses the Linux package.
On a cluster, load the site's compiler module first and substitute its
GFortran executable for ``/usr/bin/gfortran`` throughout this page. Choose the
64-bit GFortran binary package whose stated compiler and glibc requirements
match that machine. Do not select a 32-bit g77 or macOS package. If no offered
package matches the host, consult the FLUKA distribution documentation or the
site administrator before building C8.

2. Register and download both archives
--------------------------------------

1. Open the `FLUKA download portal`_ and register as an educational/research
   user if you do not already have a FLUKA user ID (FUID).
2. Complete the publisher's registration and sign in to **Download FLUKA
   binary packages**.
3. Download the compatible **Linux x86-64 GFortran binary archive** and the
   **data archive for that release**. Both are required. Full FLUKA source
   access and the Flair graphical interface are not needed to build C8.
4. Save both archives in, for example, ``$HOME/Downloads/fluka/``. If you
   download through a desktop browser for a cluster build, copy both archives
   to your own account on that cluster before proceeding.

The binary filename identifies the compiler/platform; the data filename
contains ``data``. Use the actual names from the download portal. A release
respin may share a data archive with its base release, so follow the portal's
pairing rather than guessing filenames or download URLs.

3. Set the installation directory and extract
---------------------------------------------

Keep FLUKA separate from the C8 source, build and simulation output. For this
example the directory layout will be:

.. code-block:: text

   ~/Downloads/fluka/                 downloaded binary and data archives
   ~/opt/fluka/2025.1.4/              FLUPRO: complete FLUKA installation
   ~/corsika8-workspace/              C8 source, builds and installed backends
   ~/corsika8-runs/                   simulation output

Use a new, empty installation directory for a different release; do not
extract over an older installation. For the system-GFortran setup, create a
small environment file. If this file already exists, edit it instead of
overwriting settings for an existing installation.

.. code-block:: bash

   mkdir -p "$HOME/.config/corsika8"
   cat > "$HOME/.config/corsika8/fluka.sh" <<'EOF'
   export FLUPRO="$HOME/opt/fluka/2025.1.4"
   export FLUFOR=gfortran
   export GFORFLU=/usr/bin/gfortran
   export FC="$GFORFLU"
   EOF
   source "$HOME/.config/corsika8/fluka.sh"
   mkdir -p "$FLUPRO"

``FLUPRO`` is an absolute **directory** path. ``FLUFOR`` selects the compiler
family; ``GFORFLU`` selects the executable used by FLUKA's tools. ``FC`` makes
the same Fortran compiler available to the C8 build. Keep the C/C++ compiler
and Conan profile compatible with it as described in :doc:`installation`.

Enter the full paths to the two files at the prompts, starting with ``/`` and
without surrounding quotes. Bash filename completion is available. Inspect
the archive contents, then extract both into the same directory:

.. code-block:: bash

   read -r -e -p "Binary archive (absolute path): " c8_fluka_binary
   read -r -e -p "Data archive (absolute path): " c8_fluka_data
   tar -tf "$c8_fluka_binary" | sed -n '1,12p'
   tar -tf "$c8_fluka_data" | sed -n '1,12p'
   tar -xf "$c8_fluka_binary" -C "$FLUPRO"
   tar -xf "$c8_fluka_data" -C "$FLUPRO"
   sha256sum "$c8_fluka_binary" "$c8_fluka_data" > "$FLUPRO/package-sha256.txt"

The checksum file records what you installed; when the publisher supplies
checksums, also compare against those. The installation root must directly
contain ``libflukahp.a``, the supplied ``makefile`` (or ``Makefile``),
``flutil/`` and the extracted runtime data. Common data files include
``random.dat``, ``sigmapi.bin`` and ``elasct.bin``; retain the entire data
package, including its subdirectories. If an archive adds an outer directory,
adjust ``FLUPRO`` in the environment file to the directory containing the
library and put the data there too. Do not point it at the download directory
or at ``libflukahp.a`` itself.

4. Build the FLUKA utilities and check the library
--------------------------------------------------

Run the supplied makefile, as in the official C8 instructions:

.. code-block:: bash

   (cd "$FLUPRO" && make -j1)

This links the standalone ``flukahp`` executable and builds the supplied
utilities. C8 itself links the FLUKA library; it does not start ``flukahp``
for every interaction. No system-wide installation or ``sudo make install``
is required for this user-owned directory.

Check the result before starting C8's dependency build:

.. code-block:: bash

   test -r "$FLUPRO/libflukahp.a" && echo "FLUKA library found"
   ar t "$FLUPRO/libflukahp.a" | grep -x ndmhep.o
   test -x "$FLUPRO/flukahp" && echo "FLUKA executable built"
   ldd "$FLUPRO/flukahp"

The archive check must print ``ndmhep.o``. The library listing must contain
no ``not found`` entries. A successful ``make`` and these checks establish
installation prerequisites, not statistical physics validation. Keep the
original archive unchanged: C8's build makes its own copy with the FLUKA
random-number routines replaced by the C8 interface.

5. Configure and build C8 with FLUKA
------------------------------------

Return to :doc:`installation` to prepare Conda or venv, clone the C8 source
and configure Conan. After those steps, run from the source directory:

.. code-block:: bash

   source "$HOME/.config/corsika8/fluka.sh"
   bash tools/build_kokkos.sh openmp --check \
     -DWITH_FLUKA=ON -DC8_FLUKALIB="$FLUPRO/libflukahp.a"
   C8_BUILD_JOBS=1 bash tools/build_kokkos.sh openmp \
     -DWITH_FLUKA=ON -DC8_FLUKALIB="$FLUPRO/libflukahp.a"

Replace ``openmp`` with ``cuda`` or ``hip`` after preparing that backend's
toolchain. FLUKA remains enabled for all three. ``--check`` validates build
prerequisites without fetching dependencies or compiling the application.
The full build also checks that the library can be linked. Its CMake output
should identify the selected library and say:

.. code-block:: text

   libflukahp.a found at /absolute/path/libflukahp.a via C8_FLUKALIB
   FLUKA support is enabled.

When discovery uses ``FLUPRO`` instead, the first message says that the
library was found via the ``FLUPRO`` environment variable. The helper already
defaults to ``-DWITH_FLUKA=ON``; the explicit options above make the chosen
installation unambiguous.

For a manual CMake workflow, pass those same two ``-D`` options to its normal
configure command. ``C8_FLUKALIB`` is a **file** path, not a directory. A valid
cached ``C8_FLUKALIB`` takes precedence over ``FLUPRO`` in CMake; after moving
or changing FLUKA, explicitly pass the new file path and rebuild. Check the
resolved configuration, adapting the backend/workspace path if necessary:

.. code-block:: bash

   grep -E '^(WITH_FLUKA|C8_FLUKALIB|C8_FLUKA_ENABLED):' \
     "$HOME/corsika8-workspace/build/openmp/CMakeCache.txt"

``WITH_FLUKA`` should be on and ``C8_FLUKA_ENABLED`` should be ``enabled``.
``C8_FLUKALIB`` identifies the library selected in the explicit-path build
above. Supplying that path does **not** replace the runtime data directory.

.. _fluka-hadronic-check:

6. Restore the environment and run a hadronic check
---------------------------------------------------

In every new terminal, restore the build/runtime environment and source the
FLUKA file. Include the same command in batch-job scripts; do not assume an
interactive shell's variables are inherited by a scheduler.

.. code-block:: bash

   source "$HOME/.config/corsika8/fluka.sh"

You can add that line once to ``~/.bashrc`` for interactive Bash sessions.
If using compiler modules, load them before sourcing the file. ``FLUPRO``
must remain set when running C8 and must point to the data for the linked
FLUKA library. C8 explicitly rejects FLUKA initialization when it is unset.
``CORSIKA_DATA`` serves a different purpose: it points to C8's installed
model data, not to FLUKA's data package.

After installation, use a small proton shower to exercise the hadronic
configuration. The ordinary first-shower photon example mainly checks the
electromagnetic path. Here the native CPU path is intentional; it also works
with a CUDA/HIP installation while testing the CPU FLUKA dependency.

.. code-block:: bash

   export C8_INSTALL="$HOME/corsika8-workspace/install/openmp"
   export C8_BIN="$C8_INSTALL/bin/c8_air_shower"
   export CORSIKA_DATA="$C8_INSTALL/share/corsika/data"
   source "$HOME/.config/corsika8/fluka.sh"
   mkdir -p "$HOME/corsika8-runs"
   cd "$HOME/corsika8-runs"
   "$C8_BIN" --pdg 2212 --energy 1000 --nevent 1 --seed 18641 \
     --zenith 0 --azimuth 0 --emthin 0 --ring 1 \
     --em-backend proposal --radio-backend cpu \
     --filename first-fluka > first-fluka.log 2>&1
   c8_run_status=$?
   printf 'C8 exit status: %s\n' "$c8_run_status"
   tail -n 30 first-fluka.log
   cat first-fluka/summary.yaml

Select the installation you actually built and use a new output name on
each attempt. Require exit status zero and a completed one-event summary;
the existence of an output directory alone is insufficient. Initial model
and PROPOSAL-table preparation may take additional time. Then follow
:doc:`first-shower` to test the chosen Kokkos execution path. This short run
does not replace validation when changing a physical model or its version.

Troubleshooting
---------------

.. list-table::
   :header-rows: 1
   :widths: 33 67

   * - Symptom
     - Check or correction
   * - Download requires a login
     - Complete FLUKA registration and download both archives through the
       registered-user area. The C8 build helper cannot bypass that step.
   * - ``libflukahp.a`` is missing
     - Check that you downloaded the binary package as well as the data.
       ``FLUPRO`` must name the directory directly containing the library.
   * - Archive lacks ``ndmhep.o``
     - Verify the distribution and package. Use the FLUKA collaboration
       archive expected by this interface; do not rename an unrelated library.
   * - ``GLIBC_*`` / ``GFORTRAN_*`` version error, or ``ldd`` reports missing libraries
     - Use a binary package compatible with the host and selected compiler,
       and restore its runtime environment. Do not fake compatibility by
       renaming shared libraries or making version-number symlinks.
   * - ``make`` cannot find its compiler or makefile
     - Check ``GFORFLU``, compiler modules and the extraction root. The supplied
       filename may be lowercase ``makefile``. Inspect the first build error.
   * - CMake finds an older library
     - Inspect ``C8_FLUKALIB`` in the backend's CMake cache. Configure again
       with the intended absolute library path and rebuild.
   * - ``FLUPRO not set; required to initialize FLUKA``
     - Source the environment file in the terminal or job script that actually
       starts C8, not only in the terminal used to compile it.
   * - FLUKA cannot open a runtime data file
     - Restore the matching complete data package under ``FLUPRO`` and check
       permissions. C8's installation step does not supply these licensed data.
   * - FLUKA support is disabled
     - Remove an unintended ``-DWITH_FLUKA=OFF`` and configure/build with
       ``-DWITH_FLUKA=ON``. Choosing UrQMD instead changes the physics setup.

Source references
-----------------

The external instructions and advertised release were checked on 1 December
2026. For subsequent releases, recheck the download portal and its package
requirements.

* `Official CORSIKA 8 instructions`_: registration, compiler/glibc selection,
  binary and data archives, ``make``, and enabling FLUKA in CMake.
* `FLUKA download portal`_: registration, available release and binary platforms.
* `FLUKA installation manual`_: archive layout and environment variables.
* `C8 FLUKA build configuration
  <https://github.com/BossL668/CORSIKA8-kokkos/blob/20965705/modules/fluka/CMakeLists.txt>`_:
  library discovery, enablement and linking.
* `C8 FLUKA runtime initialization
  <https://github.com/BossL668/CORSIKA8-kokkos/blob/20965705/corsika/detail/modules/fluka/InteractionModel.inl>`_:
  the runtime ``FLUPRO`` requirement.

.. _official CORSIKA 8 instructions: https://gitlab.iap.kit.edu/AirShowerPhysics/corsika/-/blob/main/README.md#enabling-fluka-support
.. _FLUKA download portal: https://www.fluka.eu/Fluka/www/htmls/fluka.php?id=secured_intro
.. _FLUKA installation manual: https://www.fluka.eu/Fluka/www/html/content/manuals/online/3.2.1.html
