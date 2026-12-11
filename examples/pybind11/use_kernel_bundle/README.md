# Usage of dpctl Kernel Bundles in Pybind11

## Description

This extension demonstrates how a Pybind11 extension can work with
``dpctl.compiler.SyclInputKernelBundle``,
``dpctl.compiler.SyclObjectKernelBundle`` and
``dpctl.compiler.SyclKernelBundle`` objects, and with
``dpctl.compiler.SyclKernelId`` objects, to
set a SYCL specialization constant defined in C++ on a kernel bundle that is
obtained and built in Python.


## Building

To build the extension, run:
```
source /opt/intel/oneapi/compiler/latest/env/vars.sh
CXX=icpx python -m pip install --no-build-isolation -e .
python -m pytest tests
python example.py
```

Intel DPC++ is required, as AdaptiveCpp has no kernel bundles.

# Sample output

```
$ python example.py
[ 0  3  6  9 12 15 18 21 24 27]
```
