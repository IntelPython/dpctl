//===--- memory_pool_registry.cpp                                 --------===//
//
//                      Data Parallel Control (dpctl)
//
// Copyright 2026 Intel Corporation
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
/// This file implements the registry of memory pools, one per SYCL context,
/// device and USM kind, and the accounting shared by all of them.
///
//===----------------------------------------------------------------------===//

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <sycl/sycl.hpp>
#include <unordered_map>
#include <utility>
#include <vector>

#include "memory_pool.hpp"
#include "memory_pool_registry.hpp"

namespace dpctl
{
namespace memory
{

namespace
{

struct PoolKey
{
    sycl::context ctx;
    sycl::device dev;
    sycl::usm::alloc kind;

    bool operator==(const PoolKey &other) const
    {
        return kind == other.kind && ctx == other.ctx &&
               (kind == sycl::usm::alloc::host || dev == other.dev);
    }
};

struct PoolKeyHash
{
    std::size_t operator()(const PoolKey &key) const
    {
        std::size_t h = std::hash<sycl::context>()(key.ctx);
        h = h * 31 + static_cast<std::size_t>(key.kind);
        if (key.kind != sycl::usm::alloc::host) {
            h = h * 31 + std::hash<sycl::device>()(key.dev);
        }
        return h;
    }
};

struct RegistryState
{
    std::mutex mutex;
    std::unordered_map<PoolKey, std::shared_ptr<MemoryPool>, PoolKeyHash> pools;

    std::atomic<std::size_t> cache_limit{
        std::numeric_limits<std::size_t>::max()};
    std::atomic<std::size_t> max_split_size{
        std::numeric_limits<std::size_t>::max()};
    std::atomic<double> pending_ratio{2.0};
    // unset: the floor depends on the device, see MemoryPool
    std::atomic<std::size_t> pending_floor{
        std::numeric_limits<std::size_t>::max()};
    std::atomic<double> pending_headroom{0.5};
    std::atomic<double> gc_threshold{0.9};
    std::atomic<bool> fail_fast{true};
    std::atomic<std::size_t> cached{0};
    std::atomic<std::size_t> used{0};
    std::atomic<std::size_t> pending{0};
    std::atomic<std::size_t> reserved{0};
    std::atomic<std::size_t> peak_used{0};
    std::atomic<std::size_t> peak_reserved{0};
    std::atomic<std::size_t> allocations{0};
    std::atomic<std::size_t> frees{0};
    std::atomic<std::size_t> failed_allocations{0};
    std::atomic<std::uint64_t> free_age{0};
    std::atomic<bool> shut_down{false};
};

// leaked, so that nothing frees USM or destroys SYCL objects during static
// destruction
RegistryState &get_state()
{
    static RegistryState *state = new RegistryState;
    return *state;
}

void raise_peak(std::atomic<std::size_t> &peak, std::size_t value) noexcept
{
    std::size_t current = peak.load();
    while (current < value && !peak.compare_exchange_weak(current, value)) {
    }
}

std::vector<std::shared_ptr<MemoryPool>> all_pools()
{
    auto &state = get_state();
    std::vector<std::shared_ptr<MemoryPool>> pools;
    std::lock_guard<std::mutex> lock(state.mutex);
    pools.reserve(state.pools.size());
    for (auto &entry : state.pools) {
        pools.push_back(entry.second);
    }
    return pools;
}

// drops the pools that hold no USM allocation and that no block or caller
// still refers to, which get_pool cannot hand out again under the lock
void drop_unused_pools() noexcept
{
    auto &state = get_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    for (auto it = state.pools.begin(); it != state.pools.end();) {
        if (it->second.use_count() == 1 && it->second->unused()) {
            it = state.pools.erase(it);
        }
        else {
            ++it;
        }
    }
}

} // namespace

std::shared_ptr<MemoryPool>
MemoryPoolRegistry::get_pool(const sycl::context &ctx,
                             const sycl::device &dev,
                             sycl::usm::alloc kind)
{
    auto &state = get_state();
    PoolKey key{ctx, dev, kind};

    std::lock_guard<std::mutex> lock(state.mutex);
    auto it = state.pools.find(key);
    if (it != state.pools.end()) {
        return it->second;
    }
    auto pool = std::make_shared<MemoryPool>(ctx, dev, kind);
    state.pools.emplace(std::move(key), pool);
    return pool;
}

void MemoryPoolRegistry::empty_cache(bool wait) noexcept
{
    {
        std::vector<std::shared_ptr<MemoryPool>> pools;
        try {
            pools = all_pools();
        } catch (...) {
            return;
        }
        for (const auto &pool : pools) {
            pool->empty_cache(wait);
        }
    }
    drop_unused_pools();
}

std::shared_ptr<void> MemoryPoolRegistry::owner_at(const sycl::context &ctx,
                                                   const void *ptr) noexcept
{
    auto &state = get_state();
    std::vector<std::shared_ptr<MemoryPool>> pools;
    try {
        std::lock_guard<std::mutex> lock(state.mutex);
        for (auto &entry : state.pools) {
            if (entry.first.ctx == ctx) {
                pools.push_back(entry.second);
            }
        }
    } catch (...) {
        return nullptr;
    }
    for (const auto &pool : pools) {
        if (std::shared_ptr<void> owner = pool->owner_at(ptr)) {
            return owner;
        }
    }
    return nullptr;
}

double MemoryPoolRegistry::get_gc_threshold() noexcept
{
    return get_state().gc_threshold.load();
}

void MemoryPoolRegistry::set_gc_threshold(double fraction) noexcept
{
    get_state().gc_threshold.store(fraction);
}

bool MemoryPoolRegistry::get_fail_fast() noexcept
{
    return get_state().fail_fast.load();
}

void MemoryPoolRegistry::set_fail_fast(bool fail_fast) noexcept
{
    get_state().fail_fast.store(fail_fast);
}

void MemoryPoolRegistry::collect_garbage(MemoryPool &pool,
                                         std::size_t nbytes) noexcept
{
    const double threshold = get_state().gc_threshold.load();
    if (!(threshold > 0 && threshold < 1) || pool.device_memory() == 0 ||
        pool.kind() == sycl::usm::alloc::host)
    {
        return;
    }
    auto &state = get_state();
    // the device and shared pools of the device, in any context
    std::vector<std::shared_ptr<MemoryPool>> pools;
    try {
        std::lock_guard<std::mutex> lock(state.mutex);
        for (auto &entry : state.pools) {
            if (entry.first.kind != sycl::usm::alloc::host &&
                entry.first.dev == pool.device())
            {
                pools.push_back(entry.second);
            }
        }
    } catch (...) {
        return;
    }
    std::size_t held = nbytes;
    for (const auto &p : pools) {
        p->reuse_completed();
        held += p->reserved_bytes();
    }
    const double limit = threshold * static_cast<double>(pool.device_memory());
    if (static_cast<double>(held) <= limit) {
        return;
    }
    const std::size_t excess = held - static_cast<std::size_t>(limit);
    // the newest free age to free, so that the pools free oldest first
    // across them
    std::uint64_t max_age = 0;
    try {
        std::vector<std::pair<std::uint64_t, std::size_t>> ages;
        for (const auto &p : pools) {
            p->cached_ages(ages);
        }
        std::sort(ages.begin(), ages.end());
        std::size_t covered = 0;
        for (const auto &[age, size] : ages) {
            if (covered >= excess) {
                break;
            }
            max_age = age;
            covered += size;
        }
    } catch (...) {
        return;
    }
    if (max_age == 0) {
        return;
    }
    for (const auto &p : pools) {
        p->release_cached(max_age);
    }
}

std::uint64_t MemoryPoolRegistry::next_free_age() noexcept
{
    return get_state().free_age.fetch_add(1) + 1;
}

std::size_t MemoryPoolRegistry::pool_count() noexcept
{
    auto &state = get_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.pools.size();
}

void MemoryPoolRegistry::shutdown() noexcept
{
    auto &state = get_state();
    state.shut_down.store(true);
    state.cache_limit.store(0);
    // never waits for device work at exit
    empty_cache(false);
}

std::size_t MemoryPoolRegistry::get_cache_limit() noexcept
{
    return get_state().cache_limit.load();
}

void MemoryPoolRegistry::set_cache_limit(std::size_t nbytes) noexcept
{
    auto &state = get_state();
    if (state.shut_down.load()) {
        return;
    }
    state.cache_limit.store(nbytes);
    if (state.cached.load() > nbytes) {
        empty_cache(true);
    }
}

std::size_t MemoryPoolRegistry::get_max_split_size() noexcept
{
    return get_state().max_split_size.load();
}

void MemoryPoolRegistry::set_max_split_size(std::size_t nbytes) noexcept
{
    get_state().max_split_size.store(nbytes);
}

double MemoryPoolRegistry::get_pending_ratio() noexcept
{
    return get_state().pending_ratio.load();
}

void MemoryPoolRegistry::set_pending_ratio(double ratio) noexcept
{
    get_state().pending_ratio.store(ratio);
}

std::size_t MemoryPoolRegistry::get_pending_floor() noexcept
{
    return get_state().pending_floor.load();
}

void MemoryPoolRegistry::set_pending_floor(std::size_t nbytes) noexcept
{
    get_state().pending_floor.store(nbytes);
}

double MemoryPoolRegistry::get_pending_headroom() noexcept
{
    return get_state().pending_headroom.load();
}

void MemoryPoolRegistry::set_pending_headroom(double fraction) noexcept
{
    get_state().pending_headroom.store(fraction);
}

MemoryPoolStats MemoryPoolRegistry::total_stats() noexcept
{
    auto &state = get_state();
    MemoryPoolStats stats;
    stats.used_bytes = state.used.load();
    stats.pending_bytes = state.pending.load();
    stats.cached_bytes = state.cached.load();
    stats.reserved_bytes = state.reserved.load();
    stats.peak_used_bytes = state.peak_used.load();
    stats.peak_reserved_bytes = state.peak_reserved.load();
    stats.allocations = state.allocations.load();
    stats.frees = state.frees.load();
    stats.failed_allocations = state.failed_allocations.load();
    try {
        for (const auto &pool : all_pools()) {
            stats.free_blocks += pool->stats().free_blocks;
        }
    } catch (...) {
    }
    return stats;
}

bool MemoryPoolRegistry::pool_stats(const sycl::context &ctx,
                                    const sycl::device &dev,
                                    sycl::usm::alloc kind,
                                    MemoryPoolStats &stats) noexcept
{
    auto &state = get_state();
    std::shared_ptr<MemoryPool> pool;
    try {
        PoolKey key{ctx, dev, kind};
        std::lock_guard<std::mutex> lock(state.mutex);
        auto it = state.pools.find(key);
        if (it == state.pools.end()) {
            return false;
        }
        pool = it->second;
    } catch (...) {
        return false;
    }
    stats = pool->stats();
    return true;
}

void MemoryPoolRegistry::reset_peak_stats() noexcept
{
    auto &state = get_state();
    // raised again, as an allocation between the load and the store may have
    // raised the peak only for the store to lower it
    state.peak_used.store(state.used.load());
    raise_peak(state.peak_used, state.used.load());
    state.peak_reserved.store(state.reserved.load());
    raise_peak(state.peak_reserved, state.reserved.load());
    try {
        for (const auto &pool : all_pools()) {
            pool->reset_peak_stats();
        }
    } catch (...) {
    }
}

bool MemoryPoolRegistry::cache_exceeded() noexcept
{
    auto &state = get_state();
    return state.cached.load() > state.cache_limit.load();
}

void MemoryPoolRegistry::add_cached(std::size_t nbytes) noexcept
{
    get_state().cached.fetch_add(nbytes);
}

void MemoryPoolRegistry::remove_cached(std::size_t nbytes) noexcept
{
    get_state().cached.fetch_sub(nbytes);
}

void MemoryPoolRegistry::add_used(std::size_t nbytes) noexcept
{
    auto &state = get_state();
    raise_peak(state.peak_used, state.used.fetch_add(nbytes) + nbytes);
}

void MemoryPoolRegistry::remove_used(std::size_t nbytes) noexcept
{
    get_state().used.fetch_sub(nbytes);
}

void MemoryPoolRegistry::add_pending(std::size_t nbytes) noexcept
{
    get_state().pending.fetch_add(nbytes);
}

void MemoryPoolRegistry::remove_pending(std::size_t nbytes) noexcept
{
    get_state().pending.fetch_sub(nbytes);
}

void MemoryPoolRegistry::add_reserved(std::size_t nbytes) noexcept
{
    auto &state = get_state();
    raise_peak(state.peak_reserved, state.reserved.fetch_add(nbytes) + nbytes);
    state.allocations.fetch_add(1);
}

void MemoryPoolRegistry::remove_reserved(std::size_t nbytes) noexcept
{
    auto &state = get_state();
    state.reserved.fetch_sub(nbytes);
    state.frees.fetch_add(1);
}

void MemoryPoolRegistry::count_failed_allocation() noexcept
{
    get_state().failed_allocations.fetch_add(1);
}

} // namespace memory
} // namespace dpctl
