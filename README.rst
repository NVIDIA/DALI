|License|  |Documentation|  |Format|

NVIDIA DALI
===========
.. overview-begin-marker-do-not-remove

The NVIDIA Data Loading Library (DALI) is a GPU-accelerated library for data loading
and pre-processing to accelerate deep learning applications. It provides a
collection of highly optimized building blocks for loading and processing
image, video and audio data. It can be used as a portable drop-in replacement
for built in data loaders and data iterators in popular deep learning frameworks.

Deep learning applications require complex, multi-stage data processing pipelines
that include loading, decoding, cropping, resizing, and many other augmentations.
These data processing pipelines, which are currently executed on the CPU, have become a
bottleneck, limiting the performance and scalability of training and inference.

DALI addresses the problem of the CPU bottleneck by offloading data preprocessing to the
GPU. Additionally, DALI relies on its own execution engine, built to maximize the throughput
of the input pipeline. Features such as prefetching, parallel execution, and batch processing
are handled transparently for the user.

In addition, the deep learning frameworks have multiple data pre-processing implementations,
resulting in challenges such as portability of training and inference workflows, and code
maintainability. Data processing pipelines implemented using DALI are portable because they
can easily be retargeted to TensorFlow, PyTorch, and PaddlePaddle.

.. image:: /dali.png
    :width: 800
    :align: center
    :alt: DALI Diagram

.. github display off

.. GitHub discards custom styles when rendering Markdown. We can use it to our advantage to hide the GitHub-style
   admonition in the sphinx-rendered documentation

.. only:: html

    .. raw:: html

        <style>
        .github-only {
            display: none !important;
        }
        </style>

.. rst-class:: github-only
.. pull-quote::

    [!TIP]

    The `dali-dynamic-mode <https://github.com/NVIDIA/skills/blob/main/skills/dali-dynamic-mode/SKILL.md>`_ skill
    provides AI agents with guidance on the Dynamic Mode API and best practices. It can be installed as follows:

    .. code-block:: sh

        npx skills add nvidia/skills --skill dali-dynamic-mode

    For more information, see the `NVIDIA/skills <https://github.com/NVIDIA/skills>`_ GitHub repository.

.. _readme-pytorch-example:

DALI in action
--------------

Follow the `DALI installation guide <https://docs.nvidia.com/deeplearning/dali/user-guide/docs/installation.html>`__,
then install PyTorch in the same virtual environment. For GPU execution, use the
`PyTorch installation selector <https://pytorch.org/get-started/locally/>`__ to choose a CUDA build.

.. container:: dali-tabs

   **Pipeline mode:**

   Run this example from the root of a DALI checkout. It runs on CPU using the bundled dog
   and kitten images. With CUDA-enabled PyTorch and a supported NVIDIA GPU, set
   ``use_gpu = True`` to run the image preprocessing on the GPU.

   For CPU execution, install ``torch`` from the public PyTorch CPU wheel index in the
   virtual environment where you installed DALI.

   .. code-block:: bash

      python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

   .. code-block:: python

      from nvidia.dali.pipeline import pipeline_def
      import nvidia.dali.types as types
      import nvidia.dali.fn as fn
      from nvidia.dali.plugin.pytorch import DALIGenericIterator

      images_dir = "docs/examples/data/images"
      use_gpu = False


      @pipeline_def(num_threads=4, device_id=0 if use_gpu else None)
      def get_dali_pipeline():
          images, labels = fn.readers.file(
              file_root=images_dir, random_shuffle=True, name="Reader")
          images = fn.decoders.image_random_crop(
              images, device="mixed" if use_gpu else "cpu", output_type=types.RGB)
          images = fn.resize(images, resize_x=256, resize_y=256)
          images = fn.crop_mirror_normalize(
              images,
              crop_h=224,
              crop_w=224,
              mean=[0.485 * 255, 0.456 * 255, 0.406 * 255],
              std=[0.229 * 255, 0.224 * 255, 0.225 * 255],
              mirror=fn.random.coin_flip())
          return images, labels


      train_data = DALIGenericIterator(
          [get_dali_pipeline(batch_size=16)],
          ['data', 'label'],
          reader_name='Reader'
      )


      batch = next(iter(train_data))[0]
      print(batch['data'].shape, batch['label'].shape)
      print("Class IDs in this batch:", batch['label'].unique().tolist())

   The first batch prints ``torch.Size([16, 3, 224, 224]) torch.Size([16, 1])``. The image
   tensor contains 16 RGB images in channel-first layout. The label tensor contains one
   class label per image. The second line prints ``Class IDs in this batch: [0, 1]``.
   For these folders, ``0`` means dog and ``1`` means kitten.

   **Dynamic mode:**

   The `Dynamic Mode tutorial <https://docs.nvidia.com/deeplearning/dali/user-guide/docs/examples/getting_started/dynamic_mode.html>`__
   starts with a CPU decoding example using the bundled dog and kitten images.

   This example uses a GPU and JPEGs from `DALI_extra <https://github.com/NVIDIA/DALI_extra>`__.
   Install `Git LFS <https://git-lfs.com/>`__ first, then run these commands from the root of
   your DALI checkout to fetch the JPEGs at the matching revision.

   .. code-block:: bash

      git lfs install
      git clone --no-checkout https://github.com/NVIDIA/DALI_extra.git ../DALI_extra
      GIT_LFS_SKIP_SMUDGE=1 git -C ../DALI_extra checkout --detach "$(cat DALI_EXTRA_VERSION)"
      git -C ../DALI_extra lfs pull --include='db/single/jpeg/**'
      export DALI_EXTRA_PATH="$(cd ../DALI_extra && pwd)"

   .. code-block:: python

      import os
      import nvidia.dali.types as types
      import nvidia.dali.experimental.dynamic as ndd
      import torch

      # To run with different data, see documentation of ndd.readers.File
      # points to https://github.com/NVIDIA/DALI_extra
      data_root_dir = os.environ['DALI_EXTRA_PATH']
      images_dir = os.path.join(data_root_dir, 'db', 'single', 'jpeg')


      def loss_func(pred, y):
          pass


      def model(x):
          pass


      def backward(loss, model):
          pass


      reader = ndd.readers.File(file_root=images_dir, random_shuffle=True)

      for images, labels in reader.next_epoch(batch_size=16):
          images = ndd.decoders.image_random_crop(images, device="gpu", output_type=types.RGB)
          # the rest of processing happens on the GPU as well
          images = ndd.resize(images, resize_x=256, resize_y=256)
          images = ndd.crop_mirror_normalize(
              images,
              crop_h=224,
              crop_w=224,
              mean=[0.485 * 255, 0.456 * 255, 0.406 * 255],
              std=[0.229 * 255, 0.224 * 255, 0.225 * 255],
              mirror=ndd.random.coin_flip(),
          )

          x = torch.as_tensor(images)
          y = torch.as_tensor(labels.gpu())

          pred = model(x)
          loss = loss_func(pred, y)
          backward(loss, model)


Highlights
----------
- Easy-to-use functional style Python API.
- Multiple data formats support - LMDB, RecordIO, TFRecord, COCO, JPEG, JPEG 2000, WAV, FLAC, OGG, H.264, VP9 and HEVC.
- Portable across popular deep learning frameworks: TensorFlow, PyTorch, PaddlePaddle, JAX.
- Supports CPU and GPU execution.
- Scalable across multiple GPUs.
- Flexible graphs let developers create custom pipelines.
- Extensible for user-specific needs with custom operators.
- Accelerates image classification (ResNet-50), object detection (SSD) workloads as well as ASR models (Jasper, RNN-T).
- Allows direct data path between storage and GPU memory with `GPUDirect Storage <https://developer.nvidia.com/gpudirect-storage>`__.
- Easy integration with `NVIDIA Triton Inference Server <https://developer.nvidia.com/nvidia-triton-inference-server>`__
  with `DALI TRITON Backend <https://github.com/triton-inference-server/dali_backend>`__.
- Open source.

.. overview-end-marker-do-not-remove

----

DALI success stories:
---------------------

- `During Kaggle computer vision competitions <https://www.kaggle.com/code/theoviel/rsna-breast-baseline-faster-inference-with-dali>`__:
  `"DALI is one of the best things I have learned in this competition" <https://www.kaggle.com/competitions/rsna-breast-cancer-detection/discussion/391059>`__
- `Lightning Pose - state of the art pose estimation research model <https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10168383/>`__
- `To improve the resource utilization in Advanced Computing Infrastructure <https://arcwiki.rs.gsu.edu/en/dali/using_nvidia_dali_loader>`__
- `MLPerf - the industry standard for benchmarking compute and deep learning hardware and software <https://developer.nvidia.com/blog/mlperf-hpc-v1-0-deep-dive-into-optimizations-leading-to-record-setting-nvidia-performance/>`__
- `"we optimized major models inside eBay with the DALI framework" <https://www.nvidia.com/en-us/on-demand/session/gtc24-s62578/>`__

----

DALI Roadmap
------------

`The following issue represents <https://github.com/NVIDIA/DALI/issues/5320>`__ a high-level overview of our 2024 plan. You should be aware that this
roadmap may change at any time and the order of its items does not reflect any type of priority.

We strongly encourage you to comment on our roadmap and provide us feedback on the mentioned
GitHub issue.

----

Installing DALI
---------------

Before installing a DALI wheel, run ``uname -sm`` on your target machine to check the
architecture and ``cat /etc/os-release`` to check the Linux distribution and release.
Use a supported Linux host with ``x86_64`` or ``aarch64`` (Arm server with Server Base System
Architecture). Check your distribution and, for GPU execution, your GPU against the
`platform support matrix <https://docs.nvidia.com/deeplearning/dali/user-guide/docs/support_matrix.html>`__.
If your machine does not match, use a supported Linux workstation or VM. For a hosted GPU
environment, see the Google Colab setup linked from the tutorials.

For GPU execution, run ``nvidia-smi`` to check your driver. Use a CUDA 13 wheel with the CUDA
13 toolkit and driver 580 or later, or a CUDA 12 wheel with the CUDA 12 toolkit and driver
525.60 or later. CPU-only pipelines can run without a GPU or a working NVIDIA driver.

Run ``python3 --version``. Check **Requires: Python** for your selected release of
`nvidia-dali-cuda130 <https://pypi.org/project/nvidia-dali-cuda130/>`__ or
`nvidia-dali-cuda120 <https://pypi.org/project/nvidia-dali-cuda120/>`__. If your default
interpreter is unsupported, use an installed compatible interpreter, for example
``python3.12 -m venv .venv``. Creating a virtual environment avoids pip's
``externally-managed-environment`` error on distributions that manage system Python.

.. code-block:: bash

   python3 -m venv .venv
   source .venv/bin/activate

If ``venv`` is missing on Debian or Ubuntu, install your Python version's ``venv`` package
(for the system Python, ``sudo apt install python3-venv``), then retry.

With access to PyPI, install one of the following published DALI wheels. Use the
`Compilation Guide <https://docs.nvidia.com/deeplearning/dali/user-guide/docs/compilation.html>`__
to build and test changes in your local checkout.

.. code-block:: bash

   python -m pip install nvidia-dali-cuda130  # CUDA 13 or the CPU tutorial
   # For CUDA 12, use this command instead:
   # python -m pip install nvidia-dali-cuda120

Verify the installation with ``python -c 'import nvidia.dali; print(nvidia.dali.__version__)'``.
It should print the installed DALI version. Then run the
`Pipeline Mode tutorial <https://docs.nvidia.com/deeplearning/dali/user-guide/docs/examples/getting_started/pipeline_mode.html>`__
to decode your first batch of images.

For other installation paths (TensorFlow plugin, older CUDA version, nightly and weekly builds, etc),
and specific requirements please refer to the `Installation Guide <https://docs.nvidia.com/deeplearning/dali/user-guide/docs/installation.html>`__.
See its `Docker section <https://docs.nvidia.com/deeplearning/dali/user-guide/docs/installation.html#docker>`__
for containers that ship with DALI and the final TensorFlow and PaddlePaddle image versions.

----

Examples and Tutorials
----------------------

Start with the `Getting Started <https://docs.nvidia.com/deeplearning/dali/user-guide/docs/examples/getting_started/index.html>`__ page.

More advanced examples can be found in the `Examples and Tutorials <https://docs.nvidia.com/deeplearning/dali/user-guide/docs/examples/index.html>`__ page.

For an interactive version (Jupyter notebook) of the examples, go to the `docs/examples <https://github.com/NVIDIA/DALI/blob/main/docs/examples>`__
directory.

**Note:** Select the `Latest Release Documentation <https://docs.nvidia.com/deeplearning/dali/user-guide/docs/index.html>`__
or the `Nightly Release Documentation <https://docs.nvidia.com/deeplearning/dali/main-user-guide/docs/index.html>`__, which stays in sync with the main branch,
depending on your version.

----

Additional Resources
--------------------

- GPU Technology Conference 2024; **Optimizing Inference Model Serving for Highest Performance at eBay**; Yiheng Wang:
  `event <https://www.nvidia.com/en-us/on-demand/session/gtc24-s62578/>`__
- GPU Technology Conference 2023; **Developer Breakout: Accelerating Enterprise Workflows With Triton Server and DALI**; Brandon Tuttle:
  `event <https://www.nvidia.com/en-us/on-demand/session/gtcspring23-se52140/>`__.
- GPU Technology Conference 2023; **GPU-Accelerating End-to-End Geospatial Workflows**; Kevin Green:
  `event <https://www.nvidia.com/en-us/on-demand/session/gtcspring23-s51796/>`__.
- GPU Technology Conference 2022; **Effective NVIDIA DALI: Accelerating Real-life Deep-learning Applications**; Rafał Banaś:
  `event <https://www.nvidia.com/en-us/on-demand/session/gtcspring22-s41442/>`__.
- GPU Technology Conference 2022; **Introduction to NVIDIA DALI: GPU-accelerated Data Preprocessing**; Joaquin Anton Guirao:
  `event <https://www.nvidia.com/en-us/on-demand/session/gtcspring22-s41443/>`__.
- GPU Technology Conference 2021; **NVIDIA DALI: GPU-Powered Data Preprocessing** by Krzysztof Łęcki and Michał Szołucha:
  `event <https://www.nvidia.com/en-us/on-demand/session/gtcspring21-s31298/>`__.
- GPU Technology Conference 2020; **Fast Data Pre-Processing with NVIDIA Data Loading Library (DALI)**; Albert Wolant, Joaquin Anton Guirao:
  `recording <https://developer.nvidia.com/gtc/2020/video/s21139>`__.
- GPU Technology Conference 2019; **Fast AI data pre-preprocessing with DALI**; Janusz Lisiecki, Michał Zientkiewicz:
  `slides <https://developer.download.nvidia.com/video/gputechconf/gtc/2019/presentation/s9925-fast-ai-data-pre-processing-with-nvidia-dali.pdf>`__,
  `recording <https://developer.nvidia.com/gtc/2019/video/S9925/video>`__.
- GPU Technology Conference 2019; **Integration of DALI with TensorRT on Xavier**; Josh Park and Anurag Dixit:
  `slides <https://developer.download.nvidia.com/video/gputechconf/gtc/2019/presentation/s9818-integration-of-tensorrt-with-dali-on-xavier.pdf>`__,
  `recording <https://developer.nvidia.com/gtc/2019/video/S9818/video>`__.
- GPU Technology Conference 2018; **Fast data pipeline for deep learning training**, T. Gale, S. Layton and P. Trędak:
  `slides <http://on-demand.gputechconf.com/gtc/2018/presentation/s8906-fast-data-pipelines-for-deep-learning-training.pdf>`__,
  `recording <https://www.nvidia.com/en-us/on-demand/session/gtcsiliconvalley2018-s8906/>`__.
- `Developer Page <https://developer.nvidia.com/DALI>`__.
- `Blog Posts <https://developer.nvidia.com/blog/tag/dali/>`__.


----

Contributing to DALI
--------------------

We welcome contributions to DALI. To contribute to DALI and make pull requests,
follow the guidelines outlined in the `Contributing <https://github.com/NVIDIA/DALI/blob/main/CONTRIBUTING.md>`__
document.

If you are looking for a task good for the start please check one from
`external contribution welcome label <https://github.com/NVIDIA/DALI/labels/external%20contribution%20welcome>`__.

Reporting Problems, Asking Questions
------------------------------------

We appreciate feedback, questions or bug reports. When you need help
with the code, follow the process outlined in the `Stack Overflow
<https://stackoverflow.com/help/mcve>`__ document. Ensure that the
posted examples are:

- **minimal**: Use as little code as possible that still produces the same problem.
- **complete**: Provide all parts needed to reproduce the problem.
  Check if you can strip external dependency and still show the problem.
  The less time we spend on reproducing the problems, the more time we
  can dedicate to the fixes.
- **verifiable**: Test the code you are about to provide, to make sure
  that it reproduces the problem. Remove all other problems that are not
  related to your request.

Acknowledgements
----------------

DALI was originally built with major contributions from Trevor Gale, Przemek Tredak,
Simon Layton, Andrei Ivanov and Serge Panev.

.. |License| image:: https://img.shields.io/badge/License-Apache%202.0-blue.svg
   :target: https://opensource.org/licenses/Apache-2.0

.. |Documentation| image:: https://img.shields.io/badge/NVIDIA%20DALI-documentation-brightgreen.svg?longCache=true
   :target: https://docs.nvidia.com/deeplearning/dali/user-guide/docs/index.html

.. |Format| image:: https://img.shields.io/badge/code%20style-black-000000.svg
    :target: https://github.com/psf/black
