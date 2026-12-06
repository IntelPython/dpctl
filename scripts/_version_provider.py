#                      Data Parallel Control (dpctl)
#
# Copyright 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""scikit-build-core version provider for ``TAG[+DISTANCE.gHASH[.dirty]]``"""


def _version_scheme(version):
    return version.format_with("{tag}")


def _local_scheme(version):
    if version.exact:
        return ""
    return version.format_choice(
        "+{distance}.{node}", "+{distance}.{node}.dirty"
    )


def dynamic_metadata(settings, project):
    from setuptools_scm import get_version

    return {
        "version": get_version(
            version_scheme=_version_scheme,
            local_scheme=_local_scheme,
            dist_name=project["name"],
        )
    }


def get_requires_for_dynamic_metadata(settings):
    return ["setuptools-scm>=8"]
