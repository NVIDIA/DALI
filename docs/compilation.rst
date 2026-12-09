Compiling DALI from Source
==========================

.. _DockerBuilderAnchor:

Using Docker builder - recommended
----------------------------------

Following these steps, it is possible to recreate Python wheels in a similar fashion as we provide as an official prebuilt binary.

Prerequisites
^^^^^^^^^^^^^

.. _NVIDIA Container Toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html

.. table::

  +-----------------------------------------------------------------------+----------------------------------------------------------------------------------------+
  | Linux x64                                                             |                                                                                        |
  +-----------------------------------------------------------------------+----------------------------------------------------------------------------------------+
  | `Docker <https://docs.docker.com/install/>`_                          | Follow installation guide and manual at the link (version 17.05 or later is required). |
  +-----------------------------------------------------------------------+----------------------------------------------------------------------------------------+
  | `NVIDIA Container Toolkit`_                                          | Follow the installation guide for your Linux distribution.                              |
  |                                                                       |                                                                                        |
  |                                                                       |                                                                                        |
  |                                                                       | Using NVIDIA Container Toolkit is recommended as nvidia-docker2 is deprecated          |
  |                                                                       | but both are supported.                                                                |
  |                                                                       |                                                                                        |
  |                                                                       |                                                                                        |
  |                                                                       | Required for building DALI TensorFlow Plugin.                                          |
  +-----------------------------------------------------------------------+----------------------------------------------------------------------------------------+
  | `Git LFS <https://git-lfs.com/>`_                                     | Follow installation manual appropriate for your operating system.                      |
  |                                                                       |                                                                                        |
  |                                                                       | Note: If Git LFS was installed after cloning the DALI repository, please update        |
  |                                                                       | submodules to ensure that the binary blobs were downloaded.                            |
  +-----------------------------------------------------------------------+----------------------------------------------------------------------------------------+

Building Python Wheel
^^^^^^^^^^^^^^^^^^^^^

Change directory (``cd``) into ``docker`` directory and run ``./build.sh``. If needed,
set the following environment variables:

* | CUDA_VERSION - CUDA toolkit version (12.9 and 13.5 are officially supported,
    12.0, 12.1, 12.2, 12.3, 12.4, 12.5, 12.6, 12.8, 13.0, 13.1, 13.2, 13.3 and 13.4 are deprecated
    and may not work).
  | The default is ``13.5``. Thanks to CUDA extended compatibility mode, CUDA 12.x wheels are named as
    CUDA 12.0 because it can work with the CUDA 12.0 R525.x driver
    family. Same applies to CUDA 13.x. Please update to the latest recommended driver version in that family.
  | Prefix ``CUDA_VERSION`` with a dot (``.XX.Y``) to bypass the version check. Provide
    ``docker/Dockerfile.cudaXXY.<arch>.deps``, with ``<arch>`` set by ``ARCH`` (default: ``x86_64``).
* | NVIDIA_BUILD_ID - Custom ID of the build.
  | The default is ``12345``.
* | CREATE_WHL - Create a standalone wheel.
  | The default is ``YES``.
* | BUILD_TF_PLUGIN - Create a DALI TensorFlow plugin wheel as well.
  | The default is ``NO``.
* | PREBUILD_TF_PLUGINS - Whether to prebuild DALI TensorFlow plugin.
  | It should be used together
    with BUILD_TF_PLUGIN option. If both options are set to ``YES`` then DALI TensorFlow plugin
    package is built with prebuilt plugin binaries inside. If PREBUILD_TF_PLUGINS is set to
    ``NO`` then the wheel is still built but without prebuilding binaries - no prebuilt binaries
    are placed inside and the user needs to make sure that he has proper compiler version present
    (aligned with the one used to build present TensorFlow) so the plugin can be built during the
    installation of DALI TensorFlow plugin package. If is BUILD_TF_PLUGIN is set to ``NO``
    PREBUILD_TF_PLUGINS value is disregarded. The default is ``YES``.
* | CREATE_RUNNER - Create Docker image with cuDNN, CUDA and DALI installed inside.
  | It will create the ``Docker_run_cuda`` image, which needs to be run using
  | `NVIDIA docker runtime <https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html>`_
    and place the DALI wheel (and optionally the TensorFlow plugin if compiled) in the ``/opt/dali``
    directory.
  | The default is ``NO``.
* | PYVER - Python version used to create the runner image with DALI installed inside mentioned above.
  | The default is ``3.10``.
* DALI_BUILD_FLAVOR - adds a suffix to DALI package name and put a note about it in the whl package
  description, i.e. `nightly` will result in the `nvidia-dali-nightly`
* | CMAKE_BUILD_TYPE - build type, available options: Debug, DevDebug, Release, RelWithDebInfo.
  | The default is ``Release``.
* | STRIP_BINARY - when used with CMAKE_BUILD_TYPE equal to Debug, DevDebug, or RelWithDebInfo it
    produces bare wheel binary without any debug information and the second one with \*_debug.whl
    name with this information included.
  | In the case of the other build configurations, these two wheels will be identical.
* | BUILD_INHOST - ask docker to mount source code instead of copying it.
  | Thank to that consecutive builds are reusing existing object files and are faster
    for the development. Uses $DALI_BUILD_DIR as a directory for build objects. The default is ``YES``.
* | REBUILD_BUILDERS - if builder docker images need to be rebuild or can be reused from
    the previous build.
  | The default is ``NO``.
* | DALI_BUILD_DIR - where DALI build should happen.
  | Used when ``BUILD_INHOST=YES``. The default is
    ``build-docker-${CMAKE_BUILD_TYPE}-${CUDA_VER}_${ARCH}``, where ``CUDA_VER`` is
    ``CUDA_VERSION`` without dots (for example, ``135`` for CUDA 13.5).
* | ARCH - architecture that DALI is build for, x86_64 and aarch64
    (SBSA - Server Base System Architecture) are supported.
  | The default is ``x86_64``.
* | WHL_PLATFORM_NAME - the name of the Python wheel platform tag.
  | The default is ``manylinux_2_28_x86_64``.

It is worth to mention that build.sh should accept the same set of environment variables as the project CMake.

For example, to build with CUDA 13.5:

.. code-block:: bash

  CUDA_VERSION=13.5 ./build.sh

The build places the DALI wheel in ``wheelhouse`` at the repository root. The DALI wheel and
the optional TensorFlow plugin support all Python versions supported by DALI.

----

Bare Metal build
----------------

Prerequisites
^^^^^^^^^^^^^

DALI has several open-source dependencies. We keep them in two locations. First of all, the `main DALI repository <https://github.com/NVIDIA/DALI>`_ contains a ``third_party`` directory, which lists the source code based dependencies. Secondly, we maintain a `separate DALI_deps repository <https://github.com/NVIDIA/DALI_deps>`_, with the links to remaining dependencies. Please refer to the `DALI_deps README file <https://github.com/NVIDIA/DALI_deps/blob/main/README.rst>`_ for instructions, how to install the dependencies from that repository.

Check out DALI_deps at the commit recorded in ``DALI_DEPS_VERSION`` at the root of your
DALI checkout before building the dependencies.

`**nvJPEG library** <https://developer.nvidia.com/nvjpeg>`_, `**GPU Direct Storage** <https://developer.nvidia.com/gpudirect-storage>`_,
`**libjpeg-turbo** <_jpegturbo link: https://github.com/NVIDIA/DALI_deps>`_ and  `**libtiff** <https://github.com/NVIDIA/DALI_deps>`_
have an *unofficial* option to disable them.


.. table::

  +-----------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
  | Required Component                                                                | Notes                                                                                                           |
  +===================================================================================+=================================================================================================================+
  | Linux x64                                                                         |                                                                                                                 |
  +-----------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
  | `GCC <https://www.gnu.org/software/gcc/>`_                                        |                                                                                                                 |
  +-----------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
  | `clang <https://apt.llvm.org/>`_                                                  | clang and python-clang bindings are needed for compile time code generation.                                    |
  |                                                                                   | The easiest way to obtain them is 'pip install clang libclang'                                                  |
  +-----------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
  | `NVIDIA CUDA <https://developer.nvidia.com/cuda-downloads>`_                      |                                                                                                                 |
  +-----------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
  | `nvJPEG library <https://developer.nvidia.com/nvjpeg>`_                           | *This can be unofficially disabled. See below.*                                                                 |
  +-----------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
  | (Optional) `liblmdb <https://github.com/NVIDIA/DALI_deps>`_                       | The currently supported version can be check `**DALI_deps** <https://github.com/NVIDIA/DALI_deps>`_ repository. |
  +-----------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
  | (Optional) `GPU Direct Storage <https://developer.nvidia.com/gpudirect-storage>`_ | Only libcufile is required for the build process, and the installed header needs to land                        |
  |                                                                                   | in `/usr/local/cuda/include` directory. For CUDA 11.4 it can be installed as a part of CUDA                     |
  |                                                                                   | toolkit.                                                                                                        |
  +-----------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
  | One or more of the following Deep Learning frameworks:                                                                                                                                              |
  |     * `PaddlePaddle <https://www.paddlepaddle.org.cn/en>`_                                                                                                                                          |
  |     * `PyTorch <https://pytorch.org>`_                                                                                                                                                              |
  |     * `TensorFlow <https://www.tensorflow.org>`_                                                                                                                                                    |
  |     * `JAX <https://github.com/google/jax>`_                                                                                                                                                        |
  +-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+

.. note::

  TensorFlow installation is required to build the TensorFlow plugin for DALI.

.. note::

  Items marked *"unofficial"* are community contributions that are believed to work but not officially tested or maintained by NVIDIA.

.. note::

  This software uses the FFmpeg licensed code under the LGPLv2.1. Its source can be downloaded `from here<https://github.com/NVIDIA/DALI_deps>`__.

  .. __: `ffmpeg link`_

  FFmpeg was compiled using the following command line:

  .. code-block:: bash

    ./configure \
    --prefix=/usr/local \
    --disable-static \
    --disable-programs \
    --disable-doc \
    --disable-avdevice \
    --disable-swresample \
    --disable-w32threads \
    --disable-os2threads \
    --disable-dwt \
    --disable-error-resilience \
    --disable-lsp \
    --disable-faan \
    --disable-pixelutils \
    --disable-autodetect \
    --disable-iconv \
    --enable-shared \
    --enable-avformat \
    --enable-avcodec \
    --enable-avfilter \
    --disable-encoders \
    --disable-hwaccels \
    --disable-muxers \
    --disable-protocols \
    --enable-protocol=file \
    --disable-indevs \
    --disable-outdevs  \
    --disable-devices \
    --disable-filters \
    --disable-bsfs \
    --disable-decoder=ipu \
    --disable-decoder=hevc \
    --disable-decoder=h264 \
    --disable-decoder=aac \
    --disable-decoder=aac_fixed \
    --disable-decoder=aac_latm \
    --enable-bsf=h264_mp4toannexb,hevc_mp4toannexb,mpeg4_unpack_bframes \
    --disable-lzma && \
    # adds "| sed 's/\(.*{\)/DALI_\1/' |" to the version file generation command - it prepends "DALI_" to the symbol version
    sed -i 's/\$\$(M)sed '\''s\/MAJOR\/\$(lib$(NAME)_VERSION_MAJOR)\/'\'' \$\$< | \$(VERSION_SCRIPT_POSTPROCESS_CMD) > \$\$\@/\$\$(M)sed '\''s\/MAJOR\/\$(lib$(NAME)_VERSION_MAJOR)\/'\'' \$\$< | sed '\''s\/\\(\.*{\\)\/DALI_\\1\/'\'' | \$(VERSION_SCRIPT_POSTPROCESS_CMD) > \$\$\@/' ffbuild/library.mak \
    make

.. note::

  This software uses the libsnd licensed under the LGPLv2.1. Its source can be downloaded `from here <https://github.com/NVIDIA/DALI_deps>`__.

  .. __: `libsnd link`_

  libsnd was compiled using the following command line:

  .. code-block:: bash

    ./configure && make


Build DALI
^^^^^^^^^^

Install CMake 3.25.2 or newer for a bare-metal build. Check the installed version with
``cmake --version`` before configuring the build.

1. Get DALI source code:

    .. code-block:: bash

      git clone --recursive https://github.com/NVIDIA/DALI
      cd DALI

2. Create a directory for CMake-generated Makefiles. This will be the directory, that DALI's built in.

    .. code-block:: bash

      mkdir build
      cd build

3. Run CMake. For additional options you can pass to CMake, refer to :ref:`OptionalCmakeParamsAnchor`.

    .. code-block:: bash

      cmake -D CMAKE_BUILD_TYPE=Release ..

4. Build. You can use ``-j`` option to execute it in several threads

    .. code-block:: bash

      make -j"$(nproc)"

.. _PythonBindingsAnchor:

Install Python Bindings
+++++++++++++++++++++++

In order to run DALI using Python API, you need to install Python bindings

.. code-block:: bash

    cd build
    pip install dali/python

.. note::

  Although you can create a wheel here by calling ``pip wheel dali/python``, we don't really recommend doing so. Such whl is not self-contained (doesn't have all the dependencies) and it will work only on the system where you built DALI bare-metal. To build a wheel that contains the dependencies and might be therefore used on other systems, follow :ref:`DockerBuilderAnchor`.

Verify the Build (Optional)
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Obtain Test Data
++++++++++++++++

Install `Git LFS <https://git-lfs.com/>`__ before cloning the
`DALI_extra repository <https://github.com/NVIDIA/DALI_extra>`__. From the root of your DALI
checkout, check out the matching data revision and set ``DALI_EXTRA_PATH``.

.. code-block:: bash

  git lfs install
  git clone https://github.com/NVIDIA/DALI_extra.git ../DALI_extra
  git -C ../DALI_extra checkout --detach "$(cat DALI_EXTRA_VERSION)"
  export DALI_EXTRA_PATH="$(cd ../DALI_extra && pwd)"

Run Tests
+++++++++

From the repository root, run the C++ tests with the ``check-gtest`` build target. Replace
``build`` with your CMake build directory and configure with ``BUILD_TEST=ON``.

.. code-block:: bash

  cmake --build build --target check-gtest

For Python, ``cmake --build build --target check-python`` builds the Python bindings and
their dependencies. To execute the core Python QA suite, :ref:`install the bindings from your
build <PythonBindingsAnchor>` in an active virtual environment, set ``DALI_EXTRA_PATH`` as
shown above, and use a supported GPU and driver. Run the suite from the repository root as
follows. The script installs its Python test dependencies in the active environment.

.. code-block:: bash

  (cd qa/TL0_python-self-test-core && ./test.sh)

The Nose2 invocations print ``Ran ... tests`` and ``OK`` when they pass. The script exits
with status zero when the suite succeeds. See the `contribution guide
<https://github.com/NVIDIA/DALI/blob/main/CONTRIBUTING.md>`__ for the other sanity suites.

Building DALI with Clang (Unofficial)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. note::

  This build is unofficial. It is neither maintained nor tested. It is not guaranteed to work.
  We recommend using GCC for production builds.


.. code-block:: bash

  cmake -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_C_COMPILER=clang  ..
  make -j"$(nproc)"

.. _OptionalCmakeParamsAnchor:

Optional CMake Build Parameters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

-  ``BUILD_PYTHON`` - build Python bindings (default: ON)
-  ``BUILD_TEST`` - include building test suite (default: ON)
-  ``BUILD_BENCHMARK`` - include building benchmarks (default: ON)
-  ``BUILD_LMDB`` - build with support for LMDB (default: ON, forced OFF when ``BUILD_DALI_NODEPS=ON``)
-  ``BUILD_NVTX`` - build with NVTX profiling enabled (default: ON for CUDA 10.0 and later, OFF otherwise)
-  ``BUILD_NVJPEG`` - build the ``nvJPEG`` extension for ``nvImageCodec`` (default: ON, see note below)
-  ``BUILD_NVJPEG2K`` - build the ``nvJPEG2k`` extension for ``nvImageCodec`` (default: ON, see note below)
-  ``BUILD_LIBJPEG_TURBO`` - build the ``libjpeg-turbo`` extension for ``nvImageCodec`` (default: ON, see note below)
-  ``BUILD_LIBTIFF`` - build the ``libtiff`` extension for ``nvImageCodec`` (default: ON, see note below)

.. note::

   ``BUILD_NVJPEG``, ``BUILD_NVJPEG2K``, ``BUILD_LIBJPEG_TURBO`` and ``BUILD_LIBTIFF`` only take effect
   when ``nvImageCodec`` is statically linked (``WITH_DYNAMIC_NVIMGCODEC=OFF``); they select which
   extensions are built into and registered with the bundled ``nvImageCodec``. With dynamic linking
   (the default), ``nvImageCodec`` discovers and loads extensions at runtime from the installed
   ``nvidia-nvimgcodec-cuXX`` package and these flags have no effect on the resulting DALI binary.

-  ``BUILD_FFTS`` - build with ``ffts`` support (what includes GPU operator based on cuFFT) (default: ON)
-  ``BUILD_CFITSIO`` - build with ``CFITSIO`` support (default: ON)
-  ``BUILD_LIBSND`` - build with libsnd support (default: ON)
-  ``BUILD_LIBTAR`` - build with libtar support (default: ON)
-  ``BUILD_NVOF`` - build with ``NVIDIA OPTICAL FLOW SDK`` support (default: ON)
-  ``BUILD_NVDEC`` - build with ``NVIDIA NVDEC`` support (default: ON)
-  ``BUILD_NVML`` - build with ``NVIDIA Management Library`` (``NVML``) support (default: ON)
-  ``BUILD_CUFILE`` - build with ``GPU Direct Storage`` support (default: OFF). Requires external
   dependencies (``BUILD_DALI_NODEPS=OFF``) and CUDA 12.2 or later on aarch64.
-  ``BUILD_NVIMAGECODEC`` - build with ``NVIDIA nvImageCodec library`` support (default: ON)
-  ``VERBOSE_LOGS`` - enables verbose logging in DALI. (default: OFF)
-  ``WERROR`` - treat all build warnings as errors (default: OFF)
-  ``BUILD_DALI_NODEPS`` - disables support for third party libraries that are normally expected to be available in the system

.. warning::

  Enabling this option effectively results in only the most basic parts of DALI to compile (C++ core and kernels libraries).
  It is useful when wanting to use DALI processing primitives (kernels) directly without the need to use DALI's executor infrastructure.

-  ``LINK_DRIVER`` - enables direct linking with driver libraries or an appropriate stub instead of dlopen
   it in the runtime (removes the requirement to have clang-python bindings available to generate the stubs)
-  ``BUILD_WITH_ASAN`` - build with ASAN support (default: OFF).
-  ``BUILD_WITH_LSAN`` - build with LSAN support (default: OFF).
-  ``BUILD_WITH_UBSAN`` - build with UBSAN support (default: OFF).

To run with sanitizers enabled issue:

.. code-block:: bash

  LD_LIBRARY_PATH=. ASAN_OPTIONS=symbolize=1:protect_shadow_gap=0 ASAN_SYMBOLIZER_PATH=$(shell which llvm-symbolizer)
  LD_PRELOAD=PATH_TO_LIB_ASAN/libasan.so.X PATH_TO_LIB_STDC/libstdc++.so.STDC_VERSION*PATH_TO_BINARY*

  Where X depends on used compiler version, for example GCC 10.x uses 6. Tested with GCC 10.2.1, CUDA 12.0
  and libasan.6. Any earlier version may not work.

  STDC_VERSION used by the system. Usually 6.

-  ``DALI_BUILD_FLAVOR`` - Allow to specify custom name suffix (i.e. 'nightly') for nvidia-dali whl package

.. note::

   NVTX profiling is enabled by default with the supported CUDA versions. To disable it,
   configure CMake with ``-DBUILD_NVTX=OFF`` or run ``BUILD_NVTX=OFF ./build.sh`` from ``docker``.

Following CMake parameters could be helpful in setting the right paths:

* FFMPEG_ROOT_DIR - path to installed FFmpeg
* libjpeg-turbo options can be obtained from `**libjpeg CMake docs page** <https://cmake.org/cmake/help/v3.11/module/FindJPEG.html>`_
* protobuf options can be obtained from `**protobuf CMake docs page** <https://cmake.org/cmake/help/v3.11/module/FindProtobuf.html>`_

.. _jetson build:

Cross-compiling for aarch64 Jetson Linux (Docker)
-------------------------------------------------

.. note::

  Support for aarch64 Jetson Linux platform is experimental. Some of the features are available only for
  x86-64 target and they are turned off in this build.

Build the aarch64 Jetson Linux Build Container
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

    docker build -t nvidia/dali:builder_aarch64-linux -f docker/Dockerfile.build.aarch64-linux .

Compile
^^^^^^^
From the root of the DALI source tree

.. code-block:: bash

    docker run -v $(pwd):/dali nvidia/dali:builder_aarch64-linux

The relevant python wheel will be in ``dali_root_dir/wheelhouse``
