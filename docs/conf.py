# -*- coding: utf-8 -*-
# Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Configuration file for the Sphinx documentation builder.
#
# This file does only contain a selection of the most common options. For a
# full list see the documentation:
# http://www.sphinx-doc.org/en/master/config

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
# sys.path.insert(0, os.path.abspath('..'))
import inspect
import json
import os
import re
import subprocess
import sys
import warnings
from builtins import str
from datetime import date
from enum import Enum
from pathlib import Path

import httplib2
from packaging.version import Version
from sphinx.ext.autodoc import AttributeDocumenter, ClassDocumenter, between
from sphinx.ext.autodoc.mock import mock

# -- Project information -----------------------------------------------------

# remove sphinx footer
html_show_sphinx = False
project = "NVIDIA DALI"
copyright = "2018-{}, NVIDIA Corporation".format(date.today().year)
author = "NVIDIA Corporation"

version_long = "0.0.0"
with open("../VERSION") as f:
    version_long = f.readline()
    version_long = version_long.strip()

version_short = re.match(r"^[\d]+\.[\d]+", version_long).group(0)

git_sha = os.getenv("GIT_SHA")

if not git_sha:
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        git_sha = "0000000"

# git ref used for links to the sources of the documented revision
github_ref = git_sha if git_sha != "0000000" else "main"
git_sha = git_sha[:7]
github_url = "https://github.com/NVIDIA/DALI"

version = str(version_long + "-" + git_sha)
# The full version, including alpha/beta/rc tags
release = str(version_long)

# Used by the :manpage: role
manpages_url = "https://linux.die.net/man/{section}/{page}"

# Use a predefined path as a place for all the automatically generated docs pages
generated_path = Path("./operations")
generated_path.mkdir(exist_ok=True)

generated_dynamic_path = Path("./dali_dynamic/operations")
relative_generated_dynamic_path = Path("./operations")
generated_dynamic_path.mkdir(exist_ok=True)

# Add custom extensions directory to path
sys.path.insert(0, os.path.abspath("./_extensions"))

# generate table of supported operators and their devices
# mock torch required by supported_op_devices
with mock(["torch", "numba"]):
    sys.path.insert(0, os.path.abspath("./"))
    import operations_table

    operations_table.operations_table(generated_path / "fn_table")
    operations_table.fn_to_op_table(generated_path / "fn_to_op_table")
    operations_table.operations_table(
        generated_dynamic_path / "dynamic_table",
        module_name="nvidia.dali.experimental.dynamic",
    )
    operations_table.dynamic_readers_table(
        generated_dynamic_path / "dynamic_readers_table"
    )

    import doc_index

    references = doc_index.document_examples("examples/index.py")

    import autodoc_submodules

    autodoc_submodules.op_autodoc(generated_path / "op_autodoc")
    autodoc_submodules.fn_autodoc(
        generated_path / "fn_autodoc",
        generated_path,
        references,
    )
    autodoc_submodules.dynamic_autodoc(
        generated_dynamic_path / "dynamic_autodoc",
        generated_dynamic_path,
        relative_generated_dynamic_path,
        references,
    )
    autodoc_submodules.dynamic_readers_autodoc(
        generated_dynamic_path / "dynamic_readers_autodoc",
        generated_dynamic_path,
        relative_generated_dynamic_path,
        references,
    )

# generate table of dynamic mode types
sys.path.insert(0, os.path.abspath("./"))
import types_table  # noqa: E402

types_table.ndd_types_table(generated_dynamic_path / "types_table")

# Uncomment to keep warnings in the output. Useful for verbose build and output debugging.
# keep_warnings = True

# hack: version is used for html creation, so put the version picker
# link here as well:
option_on = " selected"
option_off = ""
if "dev" in version_long:
    release_opt = option_off
    main_opt = option_on
    option_nr = 1
    html_baseurl = (
        "https://docs.nvidia.com/deeplearning/dali/main-user-guide/docs/"
    )
else:
    release_opt = option_on
    main_opt = option_off
    option_nr = 0
    html_baseurl = "https://docs.nvidia.com/deeplearning/dali/user-guide/docs/"

# -- General configuration ---------------------------------------------------

# If your documentation needs a minimal Sphinx version, state it here.
#
# needs_sphinx = '1.0'

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.ifconfig",
    "sphinx.ext.extlinks",
    "sphinx.ext.graphviz",
    "IPython.sphinxext.ipython_console_highlighting",
    "nbsphinx",
    "sphinx.ext.intersphinx",
    "sphinx.ext.autosectionlabel",
    "sphinx_paramlinks",
    "sphinx_design",
    "dali_tabs",
]

# Prolog prepended to every notebook. Renders the mode badges and a note linking to the
# notebook source on GitHub and to Google Colab, see docs/examples/running_examples.rst.
nbsphinx_prolog = f"""
{{% set notebook = "docs/" ~ env.docname ~ ".ipynb" %}}
{{% set sample_images = env.docname in (
    'examples/getting_started/pipeline_mode',
    'examples/getting_started/dynamic_mode',
) %}}
{{% if 'dynamic_mode' in env.docname %}}
:bdg-primary:`Dynamic Mode`
{{% endif %}}
{{% if 'pipeline_mode' in env.docname %}}
:bdg-primary:`Pipeline Mode`
{{% endif %}}

.. note::

   This page was generated from the :fileref:`{{{{ notebook }}}}` Jupyter notebook.
   You can run it locally or `open it in Google Colab
   <https://colab.research.google.com/github/NVIDIA/DALI/blob/{github_ref}/{{{{ notebook }}}}>`__,
   see :ref:`running_examples` for more information. To prepare Colab for this exact
   documentation revision, run this cell before the tutorial:

   .. code-block:: ipython3

      setup_url = (
          "https://raw.githubusercontent.com/NVIDIA/DALI/"
          "{github_ref}/docs/examples/colab_setup.py"
      )
      !curl -sSL $setup_url -o colab_setup.py
{{% if sample_images %}}
      %run colab_setup.py --ref {github_ref} --sample-images --skip-dali-extra
{{% else %}}
      %run colab_setup.py --ref {github_ref}
{{% endif %}}
"""

# https://stackoverflow.com/questions/67473396/shorten-display-format-of-python-type-annotations-in-sphinx
autodoc_typehints_format = "short"
python_use_unqualified_type_names = True
autodoc_typehints = "none"

# The suffix(es) of source filenames.
# You can specify multiple suffix as a list of string:
#
# source_suffix = ['.rst', '.md']
source_suffix = ".rst"

# The main toctree document.
main_doc = "index"

# The language for content autogenerated by Sphinx. Refer to documentation
# for a list of supported languages.
#
# This is also used if you do content translation via gettext catalogs.
# Usually you set "language" from the command line for these cases.
language = None

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path .
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints"]

# The name of the Pygments (syntax highlighting) style to use.
pygments_style = "sphinx"

# Mock some of the dependencies for building docs. tf-plugin doc check tf version before loading,
# so we do not mock tensorflow so we do not need to extend the logic there.
autodoc_mock_imports = ["paddle", "torch", "torchvision"]


# -- Options for MathJax -----------------------------------------------------

# Configure the MathJax to use SVG rendering as a default instead of the CHTML one.
# Apparently, this is how MathJax is supposed to be configured based on their converter
# https://mathjax.github.io/MathJax-demos-web/convert-configuration/convert-configuration.html
# The import is crucial, in version two it was apparently enough to set
# `jax: ["input/TeX", "output/SVG"]` in the config.
# We need it, because the newer version of MatJax tries to render some vertical and horizontal lines
# with less than 1 pixel, which doesn't show in Firefox in some cases:
# * https://github.com/mathjax/MathJax/issues/2795
# * https://bugzilla.mozilla.org/show_bug.cgi?id=1741887
# The bug happens only with the CHTML renderer.
mathjax_path = "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"
mathjax_config = {
    "loader": {"load": ["output/svg"]},
    "ignoreHtmlClass": "tex2jax_ignore",
    "processHtmlClass": "tex2jax_process",
}


# -- Options for Napoleon ----------------------------------------------------

napoleon_custom_sections = ["Supported backends"]


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
try:
    import nvidia_sphinx_theme  # noqa: F401

    html_theme = "nvidia_sphinx_theme"
except ImportError:
    import sphinx_rtd_theme

    html_theme = "sphinx_rtd_theme"
    html_theme_path = [sphinx_rtd_theme.get_html_theme_path()]

templates_path = ["_templates"]

html_theme_options = {
    "switcher": {
        # use for local testing
        # "json_url": "http://localhost:8888/_static/switcher.json",
        "json_url": "https://docs.nvidia.com/deeplearning/dali/user-guide/"
        "docs/_static/switcher.json",
        "version_match": "main" if "dev" in version_long else version_short,
    },
    "navbar_start": ["navbar-logo", "sha_version"],
    "primary_sidebar_end": [],
}

count_unique_visitor_script = os.getenv("ADD_NVIDIA_VISITS_COUNTING_SCRIPT")
if html_theme == "nvidia_sphinx_theme" and count_unique_visitor_script:
    html_theme_options["public_docs_features"] = True


# Theme options are theme-specific and customize the look and feel of a theme
# further.  For a list of options available for each theme, see the
# documentation.
#
html_theme_options.update(
    {
        "collapse_navigation": False,
    }
)

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]

switcher_path = os.path.join(html_static_path[0], "switcher.json")
versions = []
# the latest is in the archive
correction = -1 if "dev" in version_long else 0

# releases for current major version
v_major = int(version_short.split(".")[0])
v_minor = int(version_short.split(".")[1])
for i in range(0, v_minor + correction):
    versions.append((f"{v_major}.{i}", f"dali_{v_major}_{i}_0", "short_user"))

# add extra patch version/s
versions.append(("2.1.1", "dali_2_1_1", "short_user"))

# ToDo add logic to handle other major releases after 1 and before the current

# releases pre 2.0
for i in range(10, 54):
    if i >= 34:
        versions.append((f"1.{i}", f"dali_1_{i}_0", "short_user"))
    else:
        versions.append((f"1.{i}", f"dali_1_{i}_0"))
# add extra patch version/s
versions.append(("1.37.1", "dali_1_37_1", "short_user"))
versions.append(("1.11.1", "dali_1_11_1"))
# paths are different for 1.0-1.10
for i in range(0, 10):
    versions.append((f"1.{i}", f"dali_1{i}0"))
# again different convention between 0.10 and 0.31
for i in range(10, 30):
    if i < 24:
        if i <= 21:
            versions.append((f"0.{i}", f"dali_0{i}0_beta", "devel"))
        else:
            versions.append((f"0.{i}", f"dali_0{i}0_beta"))
    else:
        versions.append((f"0.{i}", f"dali_0{i}0"))
# add extra path version
versions.append(("0.25.1", "dali_0251"))
versions.append(("0.30", "dali_030"))
versions.append(("0.31", "dali_031"))
# and again different convention between 0.1 and 0.9
versions.append(("0.9.1", "dali_091_beta", "devel"))
versions.append(("0.8.1", "dali_081_beta", "devel"))
versions.append(("0.8", "dali_08_beta", "devel"))
versions.append(("0.7", "dali_07_beta", "devel"))
versions.append(("0.6.1", "dali_061_beta", "devel"))
versions.append(("0.6", "dali_06_beta", "devel"))
versions.append(("0.5", "dali_05_beta", "devel"))
versions.append(("0.4.1", "dali_041_beta", "devel"))
versions.append(("0.4", "dali_04_beta", "devel"))
versions.append(("0.3", "dali_03_beta", "devel"))
versions.append(("0.2", "dali_02_beta", "devel"))
versions.append(("0.1.2", "dali_012_beta", "short_devel"))
versions.append(("0.1.1", "dali_011_beta", "short_devel"))
versions.append(("0.1", "dali_01_beta", "devel"))

versions = sorted(versions, key=lambda v: Version(v[0]), reverse=True)

json_data = []
for v in versions:
    if len(v) > 2 and v[2] == "devel":
        json_data.append(
            {
                "name": v[0],
                "version": v[0],
                "url": f"https://docs.nvidia.com/deeplearning/dali/archives/{v[1]}"
                "/dali-developer-guide/docs/",
            }
        )
    elif len(v) > 2 and v[2] == "short_devel":
        json_data.append(
            {
                "name": v[0],
                "version": v[0],
                "url": f"https://docs.nvidia.com/deeplearning/dali/archives/{v[1]}"
                "/dali-developer-guide/",
            }
        )
    elif len(v) > 2 and v[2] == "short_user":
        json_data.append(
            {
                "name": v[0],
                "version": v[0],
                "url": f"https://docs.nvidia.com/deeplearning/dali/archives/{v[1]}/user-guide/",
            }
        )
    else:
        json_data.append(
            {
                "name": v[0],
                "version": v[0],
                "url": f"https://docs.nvidia.com/deeplearning/dali/archives/{v[1]}"
                "/user-guide/docs/",
            }
        )

if "dev" in version_long:
    version_short_split = version_short.split(".")
    one_before = f"{version_short_split[0]}.{int(version_short_split[1]) - 1}"
    json_data.insert(
        0,
        {
            "name": f"{one_before} (current release)",
            "version": f"{one_before} (current release)",
            "url": "https://docs.nvidia.com/deeplearning/dali/user-guide/docs/",
        },
    )
else:
    json_data.insert(
        0,
        {
            "name": f"{version_short} (current release)",
            "version": version_short,
            "url": "https://docs.nvidia.com/deeplearning/dali/user-guide/docs/",
        },
    )

json_data.insert(
    1,
    {
        "name": "main (unstable)",
        "version": "main",
        "url": "https://docs.nvidia.com/deeplearning/dali/main-user-guide/docs/",
    },
)

# trim to N last releases and add the archive
json_data = json_data[0:10]

json_data.append(
    {
        "name": "older releases",
        "version": "archives",
        "url": "https://docs.nvidia.com/deeplearning/dali/archives/",
    }
)

# validate links

for i, d in enumerate(json_data):
    if i == 2:
        # as we just generate the switcher.json for the next release the one before is
        # not in the archive yet skip checking it
        print(
            f"skip checking not archived release location for the switcher: {d['url']}"
        )
        continue
    h = httplib2.Http()
    resp = h.request(d["url"] + "index.html", "HEAD")
    if int(resp[0]["status"]) >= 400:
        print(d["url"], "NOK", resp[0]["status"])
        exit(1)

with open(switcher_path, "w") as f:
    json.dump(json_data, f, ensure_ascii=False, indent=4)

# Download favicon and set it (the variable `html_favicon`) for this project.
# It must be relative path.
favicon_rel_path = "nvidia.ico"
subprocess.call(
    [
        "wget",
        "-O",
        favicon_rel_path,
        "https://docs.nvidia.com/images/nvidia.ico",
    ]
)
html_favicon = favicon_rel_path

subprocess.call(
    [
        "wget",
        "-O",
        "dali.png",
        "https://raw.githubusercontent.com/NVIDIA/DALI/main/dali.png",
    ]
)

# Custom sidebar templates, must be a dictionary that maps document names
# to template names.
#
# The default sidebars (for documents that don't match any pattern) are
# defined by theme itself.  Builtin themes are using these templates by
# default: ``['localtoc.html', 'relations.html', 'sourcelink.html',
# 'searchbox.html']``.
#
# html_sidebars = {}


# -- Options for HTMLHelp output ---------------------------------------------

# Output file base name for HTML help builder.
htmlhelp_basename = "NVIDIADALIdoc"


# -- Options for LaTeX output ------------------------------------------------

latex_elements = {
    # The paper size ('letterpaper' or 'a4paper').
    #
    # 'papersize': 'letterpaper',
    # The font size ('10pt', '11pt' or '12pt').
    #
    # 'pointsize': '10pt',
    # Additional stuff for the LaTeX preamble.
    #
    # 'preamble': '',
    # Latex figure (float) alignment
    #
    # 'figure_align': 'htbp',
}

# Grouping the document tree into LaTeX files. List of tuples
# (source start file, target name, title,
#  author, documentclass [howto, manual, or own class]).
latex_documents = [
    (
        main_doc,
        "NVIDIADALI.tex",
        "NVIDIA DALI Documentation",
        "NVIDIA Corporation",
        "manual",
    ),
]


# -- Options for manual page output ------------------------------------------

# One entry per manual page. List of tuples
# (source start file, name, description, authors, manual section).
man_pages = [(main_doc, "nvidiadali", "NVIDIA DALI Documentation", [author], 1)]


# -- Options for Texinfo output ----------------------------------------------

# Grouping the document tree into Texinfo files. List of tuples
# (source start file, target name, title, author,
#  dir menu entry, description, category)
texinfo_documents = [
    (
        main_doc,
        "NVIDIADALI",
        "NVIDIA DALI Documentation",
        author,
        "NVIDIADALI",
        "One line description of project.",
        "Miscellaneous",
    ),
]


# -- Extension configuration -------------------------------------------------
extlinks = {
    "issue": ("https://github.com/NVIDIA/DALI/issues/%s", "issue %s"),
    "fileref": (f"{github_url}/tree/{github_ref}/%s", "%s"),
}

intersphinx_mapping = {
    "torch": ("https://docs.pytorch.org/docs/stable/", None),
    "torchdata": ("https://meta-pytorch.org/data/main/", None),
    "torchvision": ("https://pytorch.org/vision/stable/", None),
}

_dali_enums = [
    "DALIDataType",
    "DALIIterpType",
    "DALIImageType",
    "PipelineAPIType",
]

html_context = {
    "git_sha": git_sha,
}


class EnumDocumenter(ClassDocumenter):
    # Register as .. autoenum::
    objtype = "enum"
    # Produce .. py:class:: fields in the RST doc
    directivetype = "class"

    def __init__(self, *args):
        super().__init__(*args)

    @classmethod
    def can_document_member(cls, member, membername, isattr, parent):
        """Verify that we handle only the registered DALI enums. Pybind doesn't subclass Enum class,
        so we need an explicit list.
        """
        return membername in _dali_enums and isinstance(parent, ClassDocumenter)

    def filter_members(self, members, want_all):
        """After self.get_object_members() obtained all members, this function filters only
        the ones we're interested in.
        We can do the sorting here based on the values, and pass through in self.sort_members()
        """

        # Since pybind11 https://github.com/pybind/pybind11/pull/2739 there is an extra `value`
        # member returned by get_object_members().
        # Here we are filtering the list, to keep only enum members
        def get_member_name(member):
            # Sphinx 8.x: ObjectMember with __name__ attribute
            # Older Sphinx: tuple (name, value, docstring)
            if hasattr(member, "__name__"):
                return member.__name__
            else:
                return member[0]

        filtered = [
            member
            for member in members
            if get_member_name(member) in self.object.__members__.keys()
        ]

        filtered = super().filter_members(filtered, want_all)

        # sort by the actual value of enum - this is a tuple of (name, value, boolean)
        # In Sphinx 8.x, it's an ObjectMember with .object attribute
        def get_member_value(member_desc):
            if hasattr(member_desc, "object"):
                # Sphinx 8.x: ObjectMember
                member_value = member_desc.object
            else:
                # Older Sphinx: tuple unpacking
                _, member_value, _ = member_desc
            if isinstance(member_value, Enum):
                return member_value.value
            else:
                return int(member_value)

        filtered.sort(key=get_member_value)

        return filtered

    def sort_members(self, documenters, order):
        """Ignore the order. Here we have access only to documenters that carry the name
        and not the object. We need to sort based on the enum values and we do it in
        self.filter_members()
        """
        return documenters


class EnumAttributeDocumenter(AttributeDocumenter):
    # Give us higher priority over Sphinx native AttributeDocumenter which is 10, or 11 in case
    # of more specialized attributes.
    priority = 12

    @classmethod
    def can_document_member(cls, member, membername, isattr, parent):
        """Run only for the Enums supported by DALI"""
        return isinstance(parent, EnumDocumenter)

    def add_directive_header(self, sig):
        """Greatly simplified AttributeDocumenter.add_directive_header()
        as we know we're dealing with only specific enums here, we can append a line of doc
        with just their value.
        """
        super(AttributeDocumenter, self).add_directive_header(sig)


def get_absolute_param_ref(what, name, param):
    # DALI ops special case:
    if name.startswith("nvidia.dali.ops"):
        if name.endswith((".__init__", ".__call__")):
            name = name[: -len(".__init__")]
        # TODO(klecki): we may want to check within the signature at some point,
        # but for now we know inputs are __positional_only, and kwargs are the rest.
        # Inputs are documented within the __call__, and the rest within the class body.
        if param.startswith("__"):
            return f"{name}.__call__.{param}"
        return f"{name}.{param}"
    # Everything else we just link directly
    return f"{name}.{param}"


def replace_params_with_paramrefs(app, what, name, obj, options, lines):

    def map_line(line, params):
        result = ""
        while line:

            # Search for untagged identifier in single backticks
            # [^\d\W]\w* - regex for mostly valid identifiers
            m = re.search(r"`[^\d\W]\w*`", line)
            if m is None:
                result += line
                break

            # Skip any already valid reference of different kind, for example :func:`foo`
            match_ref = re.search(r"(:\w+:)(`[^\d\W]\w*`)", line)
            if (
                match_ref
                and m.start() == match_ref.start(2)
                and m.end() == match_ref.end(2)
            ):
                result += line[: m.end()]
                line = line[m.end() :]
                continue

            start = m.start()
            end = m.end()
            candidate = line[start + 1 : end - 1]
            # Check if we may be in double backticks and report warning, skip
            match_double = re.search(r"`(`[^\d\W]\w*`)`", line)
            if (
                match_double
                and start == match_double.start(1)
                and end == match_double.end(1)
            ):
                if candidate in params:
                    warnings.warn(
                        f"Found param candidate `{candidate}`"
                        f" surrounded by double backtick in the docstring for {name} in {line=}."
                    )
                result += line[: match_double.end()]
                line = line[match_double.end() :]
                continue

            # If we are indeed a parameter, add the :paramref: that sphinx_paramlinks will handle
            # Use absolute addressing so resolving the name is easier.
            if candidate in params:
                paramref = get_absolute_param_ref(
                    what, name, line[start + 1 : end - 1]
                )
                result += f"{line[:start]}:paramref:`~{paramref}`"
            else:
                result += line[:end]
            line = line[end:]
        return result

    if what not in {"class", "function", "method"}:
        return
    try:
        s = None
        # Special case for DALI ops API - get the `__call__` as the signature there contains
        # all the arguments.
        if name.startswith("nvidia.dali.ops"):
            import nvidia.dali.ops as ops
            from nvidia.dali.ops import _signatures

            # Extract the name of the operator skipping the `nvidia.dali.ops` module
            op_name = name.split(".")[3:]
            if what == "method" and name.endswith(("__call__", "__init__")):
                op_name = op_name[:-1]
            op = _signatures._get_op(ops, op_name)
            if op:
                s = inspect.signature(op.__call__)

        else:
            s = inspect.signature(obj)
    except Exception as e:
        warnings.warn(f"Couldn't obtain object's {name} signature: {e}")
        return
    if s is None:
        return
    lines[:] = [map_line(line, s.parameters) for line in lines]


def _override_breadcrumb_title(app, pagename, templatename, context, doctree):
    if "dynamic_mode" in pagename:
        context["title"] = "Dynamic Mode"
    elif "pipeline_mode" in pagename:
        context["title"] = "Pipeline Mode"


def setup(app):
    if count_unique_visitor_script:
        app.add_js_file(count_unique_visitor_script)
    app.add_js_file("redirect.js")
    # Register a sphinx.ext.autodoc.between listener to ignore everything
    # between lines that contain the word <SPHINX_IGNORE>
    app.connect(
        "autodoc-process-docstring",
        between("^.*<SPHINX_IGNORE>.*$", exclude=True),
    )
    app.connect(
        "autodoc-process-docstring", replace_params_with_paramrefs, priority=450
    )
    app.connect("html-page-context", _override_breadcrumb_title)
    app.add_autodocumenter(EnumDocumenter)
    app.add_autodocumenter(EnumAttributeDocumenter)
    return app
