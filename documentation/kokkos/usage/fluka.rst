Install and configure FLUKA
===========================

FLUKA is the default low-energy hadronic model. Install it before building
CORSIKA8-Kokkos, whether you select OpenMP, CUDA or HIP. The steps below follow
the `official C8 README`_.

1. Open the download page
-------------------------

Go to the `FLUKA download page`_. Register under **Educational/research users**.
After registration, choose **Download FLUKA binary packages** and sign in.
The C8 build helper does not download these packages.

The portal currently lists **FLUKA 2025.1.4** (3 December 2026). Official C8
does not pin a particular FLUKA release. Select that release's Linux package
matching the compiler requirements below and its associated data package.

2. Download the two archives
----------------------------

For a Linux x86-64 machine, including WSL2, choose **Linux 64-bit GFortran**.
As instructed by C8, identify the compiler and glibc versions so you can select
the matching binary variant:

.. code-block:: bash

   gfortran --version
   ldd --version

Download **both** of these files:

* **Binary package**: ``fluka<VERSION>-linux-gfor64bit-<COMPILER>-glibc<GLIBC>-<BUILD>.tar.gz``.
  This contains ``libflukahp.a`` and the FLUKA utilities.
* **Data package**: ``fluka<VERSION>-data.tar.gz``.
  This contains the data required when FLUKA runs.

The bracketed fields describe the filename, not literal text to type.
These formats follow the `FLUKA installation manual`_; use the actual names
and binary/data pairing shown after login. A respin may reuse its base
release's data archive. Full source and the Flair graphical interface are
not required.

Save the two archives in ``$HOME/Downloads/fluka/``. Keep only the selected
binary archive and its matching data archive there for the extraction commands
below. If building on a server, first copy these two downloaded files to that
server.

3. Extract and set the installation path
----------------------------------------

This example uses ``$HOME/opt/fluka/2025.1.4``. Create an environment file
(or update the paths in an existing one):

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

Extract **both** archives into that directory, then run the supplied makefile:

.. code-block:: bash

   cd "$HOME/Downloads/fluka"
   tar -xf fluka*-linux-gfor64bit-*.tar.gz -C "$FLUPRO"
   tar -xf fluka*-data.tar.gz -C "$FLUPRO"
   (cd "$FLUPRO" && make)

``FLUPRO`` is the directory directly containing ``libflukahp.a`` and the
extracted data. ``FLUFOR=gfortran`` selects the compiler type; adjust
``GFORFLU`` if your compiler is elsewhere. ``FC`` selects the same compiler
for the C8 build.

4. Continue with the C8 installation
------------------------------------

Return to :doc:`installation` to prepare the build tools and build your chosen
backend. The helper enables FLUKA by default and uses ``FLUPRO`` to locate it.
If you want to give the library path explicitly, append these options to the
backend's build command:

.. code-block:: text

   -DWITH_FLUKA=ON -DC8_FLUKALIB="$FLUPRO/libflukahp.a"

When opening a new terminal or starting a batch job, restore the FLUKA settings:

.. code-block:: bash

   source "$HOME/.config/corsika8/fluka.sh"

Keep the installation directory and its data available when running C8.
After building, continue with :doc:`first-shower`.

If installation fails
---------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Problem
     - Solution
   * - Download asks for a login
     - Complete FLUKA registration, then sign in to the binary download area.
   * - C8 cannot find ``libflukahp.a``
     - Download and extract the binary package as well as the data. Set
       ``FLUPRO`` to the directory directly containing the library.
   * - FLUKA reports missing data or ``FLUPRO``
     - Extract the matching data package into the same directory and source
       ``fluka.sh`` in the terminal or job script that runs C8.
   * - Compiler or glibc version error
     - Select the binary variant matching the host's compiler and glibc.
   * - CMake still selects an old FLUKA installation
     - Reconfigure with ``-DC8_FLUKALIB="$FLUPRO/libflukahp.a"`` and rebuild.

.. _official C8 README: https://gitlab.iap.kit.edu/AirShowerPhysics/corsika/-/blob/main/README.md#enabling-fluka-support
.. _FLUKA download page: https://www.fluka.eu/Fluka/www/htmls/fluka.php?id=secured_intro
.. _FLUKA installation manual: https://www.fluka.eu/Fluka/www/html/content/manuals/online/3.2.1.html
