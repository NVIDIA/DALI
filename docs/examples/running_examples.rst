..
   Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.

.. _running_examples:

Running the Examples
====================

All tutorials in this section are generated from Jupyter notebooks stored in the
:fileref:`docs/examples` directory of the DALI repository. Every tutorial page starts with a note
linking to its source notebook at the revision matching this version of the documentation, so you
can download it, modify it and run it yourself.

Running Locally
---------------

1. :doc:`Install DALI <../installation>`.
2. Clone the DALI repository (or download the notebook you are interested in from the link at the
   top of the tutorial) and install Jupyter::

      git clone https://github.com/NVIDIA/DALI.git
      pip install jupyter

3. The Pipeline Mode and Dynamic Mode tutorials use images bundled in the DALI checkout.
   For notebooks that use external data, install and initialize
   `Git LFS <https://git-lfs.com/>`__ before cloning the
   `DALI_extra <https://github.com/NVIDIA/DALI_extra>`_ repository (``git-lfs`` is required to
   clone it). Check out the revision listed in :fileref:`DALI_EXTRA_VERSION` and point the
   ``DALI_EXTRA_PATH`` environment variable at it::

      git clone https://github.com/NVIDIA/DALI_extra.git
      git -C DALI_extra checkout --detach "$(cat DALI/DALI_EXTRA_VERSION)"
      git -C DALI_extra lfs pull
      export DALI_EXTRA_PATH="$(cd DALI_extra && pwd)"

4. Start Jupyter in ``DALI/docs/examples`` and open the notebook. The kernel inherits
   ``DALI_EXTRA_PATH`` from the shell that starts Jupyter. For the two Getting Started
   tutorials, keep their notebooks in ``getting_started`` so ``../data/images`` resolves
   to the bundled images.::

      cd DALI/docs/examples
      jupyter notebook

Running in Google Colab
-----------------------

Every tutorial page has an *Open in Colab* link that opens the notebook straight from GitHub in
`Google Colab <https://colab.research.google.com>`_. Make sure that a GPU runtime is selected
(*Runtime -> Change runtime type -> Hardware accelerator: GPU*) and, before running the tutorial,
execute the following cell to install DALI, fetch the test data and export ``DALI_EXTRA_PATH``::

   !curl -sSL https://raw.githubusercontent.com/NVIDIA/DALI/main/docs/examples/colab_setup.py -o colab_setup.py
   %run colab_setup.py --ref main

The :fileref:`docs/examples/colab_setup.py` script installs the DALI wheel and checks out matching
DALI_extra data. It pins release revisions to the version in their ``VERSION`` file and the
corresponding DALI_extra tag. For development revisions, it uses the latest nightly wheel and the
``DALI_EXTRA_VERSION`` recorded at ``--ref``. Every tutorial page shows a setup cell containing
its exact documentation revision.

For Pipeline Mode and Dynamic Mode, the setup cell passes ``--sample-images --skip-dali-extra``.
It fetches the dog and kitten JPEGs at the notebook revision, preserves their class directories,
and sets ``DALI_SAMPLE_IMAGES_PATH`` in the kernel. The first Pipeline Mode batch contains eight
images and eight labels. The first Dynamic Mode cell prints ``Batch of 8 images`` and
``First image shape: (427, 640, 3)``.

You can also select a release explicitly (for example
``%run colab_setup.py --ref v2.3.0``), override the inferred wheel with ``--dali-version`` or
``--nightly``, override the data with ``--dali-extra-version``, or run
``%run colab_setup.py --help`` to list all options.

.. note::

   Some tutorials (for example the custom operator ones) depend on additional files stored next
   to the notebook. When running them in Colab, download those files from the
   :fileref:`docs/examples` directory into the Colab working directory first.
