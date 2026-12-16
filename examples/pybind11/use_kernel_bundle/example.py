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

# coding: utf-8

import numpy as np
import use_kernel_bundle as ukb

import dpctl
import dpctl.compiler as dpc
import dpctl.memory as dpm

q = dpctl.SyclQueue()
kid = ukb.scale_kernel_id()

kb = dpc.get_kernel_bundle(q, kernel_ids=[kid], state="input")
kb = ukb.set_scale_factor(kb, 3)
exe = dpc.build(kb)

x = np.arange(10, dtype="i4")
mem = dpm.MemoryUSMDevice(x.nbytes, queue=q)
mem.copy_from_host(x.view("u1"))
ukb.scale(q, exe, mem).wait()
mem.copy_to_host(x.view("u1"))
print(x)
