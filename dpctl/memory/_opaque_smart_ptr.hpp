//===--- _opaque_smart_ptr.hpp                                     --------===//
//
//                      Data Parallel Control (dpctl)
//
// Copyright 2024 Intel Corporation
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
//===---------------------------------------------------------------------===//
///
/// \file
/// This file implements working with shared_ptr<void> with USM deleted
/// disguided as an opaque pointer.
///
//===----------------------------------------------------------------------===//

#pragma once

#ifndef __cplusplus
#error "C++ is required to compile this file"
#endif

#include "memory_pool.hpp"
#include "memory_pool_registry.hpp"
#include "syclinterface/dpctl_sycl_enum_types.h"
#include "syclinterface/dpctl_sycl_type_casters.hpp"
#include "syclinterface/dpctl_sycl_types.h"
#include <cstddef>
#include <memory>
#include <sycl/sycl.hpp>
#include <utility>

#include <exception>
#include <iostream>

namespace detail
{

class USMDeleter
{
public:
    USMDeleter() = delete;
    USMDeleter(const USMDeleter &) = default;
    USMDeleter(USMDeleter &&) = default;
    USMDeleter(const ::sycl::queue &queue) : _context(queue.get_context()) {}
    USMDeleter(const ::sycl::context &context) : _context(context) {}
    template <typename T> void operator()(T *ptr) const
    {
        try {
            ::sycl::free(ptr, _context);
        } catch (const std::exception &e) {
            std::cout << "Call to sycl::free caught an exception: " << e.what()
                      << std::endl;
            // std::terminate();
        }
    }

private:
    ::sycl::context _context;
};

bool to_usm_alloc(DPCTLSyclUSMType kind, sycl::usm::alloc &usm_kind) noexcept
{
    switch (kind) {
    case DPCTL_USM_DEVICE:
        usm_kind = sycl::usm::alloc::device;
        return true;
    case DPCTL_USM_SHARED:
        usm_kind = sycl::usm::alloc::shared;
        return true;
    case DPCTL_USM_HOST:
        usm_kind = sycl::usm::alloc::host;
        return true;
    default:
        return false;
    }
}

/*! @brief Allocates `nbytes` from the pool for the queue's context and
 * device and `kind`, returning the opaque pointer owning the block, or
 * nullptr.
 */
void *allocate_from_pool(std::size_t nbytes,
                         sycl::usm::alloc kind,
                         const sycl::queue &q,
                         bool after_released,
                         bool may_wait) noexcept
{
    std::shared_ptr<dpctl::memory::MemoryPool> pool;
    try {
        pool = dpctl::memory::MemoryPoolRegistry::get_pool(
            q.get_context(), q.get_device(), kind);
    } catch (...) {
        return nullptr;
    }

    dpctl::memory::MemoryPool::Block *block =
        after_released ? pool->allocate_after_released(nbytes, &q)
                       : pool->allocate(nbytes, &q, may_wait);
    if (!block) {
        return nullptr;
    }
    try {
        dpctl::memory::MemoryPool *pool_ptr = pool.get();
        // the block is released if either of these throws
        std::shared_ptr<void> owner(
            block->ptr, dpctl::memory::USMPoolDeleter(std::move(pool), block));
        pool_ptr->set_self(block, owner);
        return reinterpret_cast<void *>(
            new std::shared_ptr<void>(std::move(owner)));
    } catch (...) {
        return nullptr;
    }
}

} // namespace detail

void *OpaqueSmartPtr_Make(void *usm_ptr, const sycl::queue &q)
{
    detail::USMDeleter _deleter(q);
    auto sptr = new std::shared_ptr<void>(usm_ptr, std::move(_deleter));

    return reinterpret_cast<void *>(sptr);
}

void *OpaqueSmartPtr_Make(void *usm_ptr, DPCTLSyclQueueRef QRef)
{
    sycl::queue *q_ptr = dpctl::syclinterface::unwrap<sycl::queue>(QRef);

    // make a copy of queue
    sycl::queue q{*q_ptr};

    void *res = OpaqueSmartPtr_Make(usm_ptr, q);

    return res;
}

/*! @brief Allocates `nbytes` of USM of `kind` through the pool for the
 * queue's context and device. Returns the opaque pointer, or nullptr if the
 * memory could not be allocated. With `may_wait`, which expects the caller
 * not to hold the GIL, an allocation that misses the cache waits for
 * released blocks while too many are pending.
 */
void *OpaqueSmartPtr_Allocate(std::size_t nbytes,
                              DPCTLSyclUSMType kind,
                              DPCTLSyclQueueRef QRef,
                              bool may_wait) noexcept
{
    if (nbytes == 0) {
        return nullptr;
    }

    sycl::usm::alloc usm_kind;
    if (!detail::to_usm_alloc(kind, usm_kind)) {
        return nullptr;
    }

    const sycl::queue *q = dpctl::syclinterface::unwrap<sycl::queue>(QRef);
    if (!q) {
        return nullptr;
    }

    if (dpctl::memory::MemoryPoolRegistry::get_cache_limit() == 0) {
        // not caching, so allocated outside the pool
        void *ptr = nullptr;
        try {
            ptr = sycl::malloc(nbytes, *q, usm_kind);
        } catch (...) {
            return nullptr;
        }
        if (!ptr) {
            return nullptr;
        }
        try {
            // the allocation is freed if either of these throws
            std::shared_ptr<void> owner(ptr, detail::USMDeleter(*q));
            return reinterpret_cast<void *>(
                new std::shared_ptr<void>(std::move(owner)));
        } catch (...) {
            return nullptr;
        }
    }

    return detail::allocate_from_pool(nbytes, usm_kind, *q, false, may_wait);
}

/*! @brief Allocates as `OpaqueSmartPtr_Allocate` does, after waiting for the
 * blocks released to the pool while in use, as
 * `MemoryPool::allocate_after_released` does. Returns nullptr if not caching.
 * Expects the caller not to hold the GIL.
 */
void *OpaqueSmartPtr_AllocateAfterReleased(std::size_t nbytes,
                                           DPCTLSyclUSMType kind,
                                           DPCTLSyclQueueRef QRef) noexcept
{
    const sycl::queue *q = dpctl::syclinterface::unwrap<sycl::queue>(QRef);
    sycl::usm::alloc usm_kind;
    if (nbytes == 0 || !q || !detail::to_usm_alloc(kind, usm_kind) ||
        dpctl::memory::MemoryPoolRegistry::get_cache_limit() == 0)
    {
        return nullptr;
    }
    return detail::allocate_from_pool(nbytes, usm_kind, *q, true, false);
}

/*! @brief Whether allocating `nbytes` of `kind` for the queue fails without
 * waiting for queued work: device USM larger than the global memory of the
 * device, which cannot succeed, see `MemoryPoolRegistry::get_fail_fast`
 */
bool OpaqueSmartPtr_FailsFast(std::size_t nbytes,
                              DPCTLSyclUSMType kind,
                              DPCTLSyclQueueRef QRef) noexcept
{
    const sycl::queue *q = dpctl::syclinterface::unwrap<sycl::queue>(QRef);
    if (kind != DPCTL_USM_DEVICE || !q ||
        !dpctl::memory::MemoryPoolRegistry::get_fail_fast())
    {
        return false;
    }
    try {
        const std::size_t global_mem =
            q->get_device().get_info<sycl::info::device::global_mem_size>();
        return global_mem > 0 && nbytes > global_mem;
    } catch (...) {
        return false;
    }
}

/*! @brief Whether the allocation owned by `opaque_ptr` comes from a pool */
bool OpaqueSmartPtr_IsPooled(void *opaque_ptr) noexcept
{
    auto sptr = reinterpret_cast<std::shared_ptr<void> *>(opaque_ptr);
    return std::get_deleter<dpctl::memory::USMPoolDeleter>(*sptr) != nullptr;
}

/*! @brief Records that the work behind `ERef` may use the pooled allocation
 * owned by `opaque_ptr`, which is then not reused before it completes.
 * Returns false if the allocation is not pooled or the use could not be
 * recorded.
 */
bool OpaqueSmartPtr_RecordUse(void *opaque_ptr, DPCTLSyclEventRef ERef) noexcept
{
    auto sptr = reinterpret_cast<std::shared_ptr<void> *>(opaque_ptr);
    const sycl::event *e = dpctl::syclinterface::unwrap<sycl::event>(ERef);
    auto deleter = std::get_deleter<dpctl::memory::USMPoolDeleter>(*sptr);
    if (!deleter || !e) {
        return false;
    }
    return deleter->record_use(*e);
}

/*! @brief Frees the USM allocations cached by the memory pools. With `wait`,
 * waits for the work on in-order queues that may still use cached blocks.
 */
/*! @brief Whether the pooled allocation owned by `opaque_ptr` is owned by
 * the in-order queue behind `QRef`, whose order then covers the work on it.
 */
bool OpaqueSmartPtr_IsOwnedBy(void *opaque_ptr, DPCTLSyclQueueRef QRef) noexcept
{
    auto sptr = reinterpret_cast<std::shared_ptr<void> *>(opaque_ptr);
    const sycl::queue *q = dpctl::syclinterface::unwrap<sycl::queue>(QRef);
    auto deleter = std::get_deleter<dpctl::memory::USMPoolDeleter>(*sptr);
    return deleter && q && deleter->owned_by(*q);
}

/*! @brief Records that work submitted to the queue behind `QRef` may use the
 * pooled allocation owned by `opaque_ptr`, which is then not reused before
 * the work submitted there until it is released has completed. Returns false
 * if the allocation is not pooled or it could not be recorded.
 */
bool OpaqueSmartPtr_RecordQueue(void *opaque_ptr,
                                DPCTLSyclQueueRef QRef) noexcept
{
    auto sptr = reinterpret_cast<std::shared_ptr<void> *>(opaque_ptr);
    const sycl::queue *q = dpctl::syclinterface::unwrap<sycl::queue>(QRef);
    auto deleter = std::get_deleter<dpctl::memory::USMPoolDeleter>(*sptr);
    return deleter && q && deleter->record_queue(*q);
}

/*! @brief A new opaque pointer sharing ownership of the pooled block in use
 * that contains `ptr`, among the pools of the context of the queue behind
 * `QRef`, or nullptr if there is none.
 */
void *OpaqueSmartPtr_OwnerAt(const void *ptr, DPCTLSyclQueueRef QRef) noexcept
{
    const sycl::queue *q = dpctl::syclinterface::unwrap<sycl::queue>(QRef);
    if (!q || !ptr) {
        return nullptr;
    }
    try {
        std::shared_ptr<void> owner =
            dpctl::memory::MemoryPoolRegistry::owner_at(q->get_context(), ptr);
        if (!owner) {
            return nullptr;
        }
        return reinterpret_cast<void *>(
            new std::shared_ptr<void>(std::move(owner)));
    } catch (...) {
        return nullptr;
    }
}

void MemoryPool_EmptyCache(bool wait) noexcept
{
    dpctl::memory::MemoryPoolRegistry::empty_cache(wait);
}

void MemoryPool_GetStats(dpctl::memory::MemoryPoolStats *stats) noexcept
{
    *stats = dpctl::memory::MemoryPoolRegistry::total_stats();
}

/*! @brief Sets `*stats` to the stats of the pool for the queue's context and
 * device and `kind`, or to zeros if there is no such pool.
 */
void MemoryPool_GetPoolStats(DPCTLSyclQueueRef QRef,
                             DPCTLSyclUSMType kind,
                             dpctl::memory::MemoryPoolStats *stats) noexcept
{
    *stats = dpctl::memory::MemoryPoolStats{};
    const sycl::queue *q = dpctl::syclinterface::unwrap<sycl::queue>(QRef);
    sycl::usm::alloc usm_kind;
    if (!q || !detail::to_usm_alloc(kind, usm_kind)) {
        return;
    }
    try {
        dpctl::memory::MemoryPoolRegistry::pool_stats(
            q->get_context(), q->get_device(), usm_kind, *stats);
    } catch (...) {
    }
}

void MemoryPool_ResetPeakStats() noexcept
{
    dpctl::memory::MemoryPoolRegistry::reset_peak_stats();
}

void MemoryPool_Shutdown() noexcept
{
    dpctl::memory::MemoryPoolRegistry::shutdown();
}

std::size_t MemoryPool_GetCacheLimit() noexcept
{
    return dpctl::memory::MemoryPoolRegistry::get_cache_limit();
}

void MemoryPool_SetCacheLimit(std::size_t nbytes) noexcept
{
    dpctl::memory::MemoryPoolRegistry::set_cache_limit(nbytes);
}

std::size_t MemoryPool_GetMaxSplitSize() noexcept
{
    return dpctl::memory::MemoryPoolRegistry::get_max_split_size();
}

void MemoryPool_SetMaxSplitSize(std::size_t nbytes) noexcept
{
    dpctl::memory::MemoryPoolRegistry::set_max_split_size(nbytes);
}

double MemoryPool_GetPendingRatio() noexcept
{
    return dpctl::memory::MemoryPoolRegistry::get_pending_ratio();
}

void MemoryPool_SetPendingRatio(double ratio) noexcept
{
    dpctl::memory::MemoryPoolRegistry::set_pending_ratio(ratio);
}

std::size_t MemoryPool_GetPendingFloor() noexcept
{
    return dpctl::memory::MemoryPoolRegistry::get_pending_floor();
}

void MemoryPool_SetPendingFloor(std::size_t nbytes) noexcept
{
    dpctl::memory::MemoryPoolRegistry::set_pending_floor(nbytes);
}

double MemoryPool_GetPendingHeadroom() noexcept
{
    return dpctl::memory::MemoryPoolRegistry::get_pending_headroom();
}

void MemoryPool_SetPendingHeadroom(double fraction) noexcept
{
    dpctl::memory::MemoryPoolRegistry::set_pending_headroom(fraction);
}

double MemoryPool_GetGcThreshold() noexcept
{
    return dpctl::memory::MemoryPoolRegistry::get_gc_threshold();
}

void MemoryPool_SetGcThreshold(double fraction) noexcept
{
    dpctl::memory::MemoryPoolRegistry::set_gc_threshold(fraction);
}

bool MemoryPool_GetFailFast() noexcept
{
    return dpctl::memory::MemoryPoolRegistry::get_fail_fast();
}

void MemoryPool_SetFailFast(bool fail_fast) noexcept
{
    dpctl::memory::MemoryPoolRegistry::set_fail_fast(fail_fast);
}

std::size_t MemoryPool_Count() noexcept
{
    return dpctl::memory::MemoryPoolRegistry::pool_count();
}

void OpaqueSmartPtr_Delete(void *opaque_ptr)
{
    auto sptr = reinterpret_cast<std::shared_ptr<void> *>(opaque_ptr);

    delete sptr;
}

void *OpaqueSmartPtr_Copy(void *opaque_ptr)
{
    auto sptr = reinterpret_cast<std::shared_ptr<void> *>(opaque_ptr);
    auto copied_sptr = new std::shared_ptr<void>(*sptr);

    return reinterpret_cast<void *>(copied_sptr);
}

long OpaqueSmartPtr_UseCount(void *opaque_ptr)
{
    auto sptr = reinterpret_cast<std::shared_ptr<void> *>(opaque_ptr);
    return sptr->use_count();
}

void *OpaqueSmartPtr_Get(void *opaque_ptr)
{
    auto sptr = reinterpret_cast<std::shared_ptr<void> *>(opaque_ptr);

    return sptr->get();
}
