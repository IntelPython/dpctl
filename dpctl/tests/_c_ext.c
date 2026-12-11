//==- py_sycl-ls.c - Example of C extension working with                -===//
//  DPCTLSyclInterface C-interface library.
//
//                      Data Parallel Control (dpctl)
//
// Copyright 2023 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements C Python extension using DPCTLSyclInterface library.
///
//===----------------------------------------------------------------------===//

// clang-format off
#include "Python.h"
#include "dpctl_capi.h"
#include <stdint.h>
// clang-format on

PyObject *py_is_sycl_queue(PyObject *self_unused, PyObject *args)
{
    PyObject *arg = NULL;
    int status = -1;
    int check = -1;

    (void)(self_unused); // avoid unused arguments warning
    status = PyArg_ParseTuple(args, "O", &arg);
    if (!status) {
        PyErr_SetString(PyExc_TypeError, "Expecting single argument");
        return NULL;
    }

    check = PyObject_TypeCheck(arg, &PySyclQueueType);
    if (check == -1) {
        PyErr_SetString(PyExc_RuntimeError, "Type check failed");
        return NULL;
    }

    return Py_NewRef(check ? Py_True : Py_False);
}

PyObject *py_check_queue_ref(PyObject *self_unused, PyObject *args)
{
    PyObject *arg = NULL;
    int status = -1;
    struct PySyclQueueObject *q_obj = NULL;
    DPCTLSyclQueueRef qref = NULL;

    (void)(self_unused); // avoid unused arguments warning
    status = PyArg_ParseTuple(args, "O!", &PySyclQueueType, &arg);
    if (!status) {
        PyErr_SetString(PyExc_TypeError,
                        "Expecting single argument of type dpctl.SyclQueue");
        return NULL;
    }

    q_obj = (struct PySyclQueueObject *)arg;
    qref = SyclQueue_GetQueueRef(q_obj);

    return Py_NewRef((qref != NULL) ? Py_True : Py_False);
}

PyObject *py_pool_roundtrip(PyObject *self_unused, PyObject *args)
{
    PyObject *arg = NULL;
    Py_ssize_t nbytes = 0;
    int status = -1;
    DPCTLSyclQueueRef qref = NULL;
    void *first = NULL;
    void *second = NULL;
    size_t first_ptr = 0;
    size_t second_ptr = 0;

    (void)(self_unused); // avoid unused arguments warning
    status = PyArg_ParseTuple(args, "O!n", &PySyclQueueType, &arg, &nbytes);
    if (!status) {
        return NULL;
    }
    qref = SyclQueue_GetQueueRef((struct PySyclQueueObject *)arg);

    if (Memory_PoolAllocate(0, DPCTL_USM_DEVICE, qref) != NULL) {
        PyErr_SetString(PyExc_RuntimeError, "Allocated zero bytes");
        return NULL;
    }
    // the size overflows when rounded up to whole allocations
    if (Memory_PoolAllocate(SIZE_MAX - 511, DPCTL_USM_DEVICE, qref) != NULL) {
        PyErr_SetString(PyExc_RuntimeError, "Allocated an overflowing size");
        return NULL;
    }

    first = Memory_PoolAllocate((size_t)nbytes, DPCTL_USM_DEVICE, qref);
    if (first == NULL) {
        PyErr_SetString(PyExc_MemoryError, "Pool allocation failed");
        return NULL;
    }
    first_ptr = (size_t)Memory_PoolGetPointer(first);
    Memory_PoolRelease(first);

    second = Memory_PoolAllocate((size_t)nbytes, DPCTL_USM_DEVICE, qref);
    if (second == NULL) {
        PyErr_SetString(PyExc_MemoryError, "Pool allocation failed");
        return NULL;
    }
    second_ptr = (size_t)Memory_PoolGetPointer(second);
    Memory_PoolRelease(second);
    Memory_PoolEmptyCache();

    return Py_BuildValue("(nn)", (Py_ssize_t)first_ptr, (Py_ssize_t)second_ptr);
}

static PyObject *py_pool_record_use(PyObject *self_unused, PyObject *args)
{
    PyObject *q_arg = NULL;
    PyObject *ev_arg = NULL;
    Py_ssize_t nbytes = 0;
    int status = -1;
    DPCTLSyclQueueRef qref = NULL;
    DPCTLSyclEventRef eref = NULL;
    void *opaque = NULL;
    int owns = 0;
    int submitted = 0;
    int recorded = 0;

    (void)(self_unused); // avoid unused arguments warning
    status = PyArg_ParseTuple(args, "O!O!n", &PySyclQueueType, &q_arg,
                              &PySyclEventType, &ev_arg, &nbytes);
    if (!status) {
        return NULL;
    }
    qref = SyclQueue_GetQueueRef((struct PySyclQueueObject *)q_arg);
    eref = SyclEvent_GetEventRef((struct PySyclEventObject *)ev_arg);

    opaque = Memory_PoolAllocate((size_t)nbytes, DPCTL_USM_DEVICE, qref);
    if (opaque == NULL) {
        PyErr_SetString(PyExc_MemoryError, "Pool allocation failed");
        return NULL;
    }
    owns = Memory_PoolOwns(opaque);
    submitted = (SyclQueue_SubmitKeepAliveMarker(qref, NULL, 0, eref) == 0);
    recorded = Memory_PoolRecordUse(opaque, eref);
    Memory_PoolRelease(opaque);

    return Py_BuildValue("(iii)", owns, submitted, recorded);
}

static PyObject *py_pool_is_owned_by(PyObject *self_unused, PyObject *args)
{
    PyObject *alloc_q_arg = NULL;
    PyObject *q_arg = NULL;
    Py_ssize_t nbytes = 0;
    int status = -1;
    void *opaque = NULL;
    int owned = 0;
    int recorded = 0;

    (void)(self_unused); // avoid unused arguments warning
    status = PyArg_ParseTuple(args, "O!O!n", &PySyclQueueType, &alloc_q_arg,
                              &PySyclQueueType, &q_arg, &nbytes);
    if (!status) {
        return NULL;
    }

    opaque = Memory_PoolAllocate(
        (size_t)nbytes, DPCTL_USM_DEVICE,
        SyclQueue_GetQueueRef((struct PySyclQueueObject *)alloc_q_arg));
    if (opaque == NULL) {
        PyErr_SetString(PyExc_MemoryError, "Pool allocation failed");
        return NULL;
    }
    owned = Memory_PoolIsOwnedBy(
        opaque, SyclQueue_GetQueueRef((struct PySyclQueueObject *)q_arg));
    recorded = Memory_PoolRecordQueue(
        opaque, SyclQueue_GetQueueRef((struct PySyclQueueObject *)q_arg));
    Memory_PoolRelease(opaque);

    return Py_BuildValue("(ii)", owned, recorded);
}

static PyMethodDef CExtMethods[] = {
    {"is_sycl_queue", py_is_sycl_queue, METH_VARARGS,
     "Checks if input object is a dpctl.SyclQueue instance"},
    {"check_queue_ref", py_check_queue_ref, METH_VARARGS,
     "Checks that queue ref obtained via C-API is not NULL"},
    {"pool_roundtrip", py_pool_roundtrip, METH_VARARGS,
     "Allocates from the memory pool twice, releasing in between, and "
     "returns both pointers"},
    {"pool_record_use", py_pool_record_use, METH_VARARGS,
     "Allocates from the memory pool, records a use of it by an empty kernel "
     "whose event is assigned to the given event, and releases it"},
    {"pool_is_owned_by", py_pool_is_owned_by, METH_VARARGS,
     "Allocates device memory from the memory pool for the first queue, and "
     "returns whether the second queue owns it and whether recording a use "
     "by the second queue succeeded"},
    {NULL, NULL, 0, NULL} /* Sentinel */
};

static int c_ext_module_exec(PyObject *m)
{
    (void)(m); // avoid unused arguments warning
    return import_dpctl();
}

static PyModuleDef_Slot c_ext_module_slots[] = {
    {Py_mod_exec, c_ext_module_exec},
#if PY_VERSION_HEX >= 0x030D0000
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL}};

static struct PyModuleDef c_ext_module = {
    PyModuleDef_HEAD_INIT,
    "_c_ext", /* name of module */
    "",       /* module documentation, may be NULL */
    0,        /* size of per-interpreter state of the module */
    CExtMethods,
    c_ext_module_slots,
    NULL,
    NULL,
    NULL};

PyMODINIT_FUNC PyInit__c_ext(void) { return PyModuleDef_Init(&c_ext_module); }
