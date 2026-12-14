#ifndef BOUNDED_QUEUE_HPP
#define BOUNDED_QUEUE_HPP

#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>

// Mutex + deque queue with an explicit capacity.
//
// Replaces moodycamel::ConcurrentQueue::try_enqueue, which never allocates and
// therefore holds only (blocks x block size) items per *producer thread*: on
// aarch64 (no thread_local support in that library) every thread that ever
// enqueued pins a block for good, so after ~32 distinct threads the queue
// rejects everything forever (AIMP-1584). Here the capacity is a plain count,
// independent of which thread pushes.
//
// Blocking calls wait in short slices and re-check a caller-supplied
// predicate, so "stop" / "cleanup" flags need no extra synchronisation.
template <class T>
class BoundedQueue {
public:
    explicit BoundedQueue(size_t capacity) : capacity_(capacity) {}

    // False when full.
    bool try_push(T v) {
        {
            std::lock_guard<std::mutex> l(m_);
            if (q_.size() >= capacity_) return false;
            q_.push_back(std::move(v));
        }
        not_empty_.notify_one();
        return true;
    }

    // Wait for room. False if `abort()` became true first (v is left untouched).
    template <class Abort>
    bool push_wait(T &v, Abort abort) {
        std::unique_lock<std::mutex> l(m_);
        while (q_.size() >= capacity_) {
            if (abort()) return false;
            not_full_.wait_for(l, kSlice);
        }
        q_.push_back(std::move(v));
        l.unlock();
        not_empty_.notify_one();
        return true;
    }

    bool try_pop(T &v) {
        {
            std::lock_guard<std::mutex> l(m_);
            if (q_.empty()) return false;
            v = std::move(q_.front());
            q_.pop_front();
        }
        not_full_.notify_one();
        return true;
    }

    // Wait up to timeout_ms (<0: until an item or abort()) for an item.
    template <class Abort>
    bool pop_wait(T &v, int timeout_ms, Abort abort) {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        std::unique_lock<std::mutex> l(m_);
        while (q_.empty()) {
            if (abort()) return false;
            if (timeout_ms >= 0) {
                auto now = std::chrono::steady_clock::now();
                if (now >= deadline) return false;
                not_empty_.wait_for(l, std::min<std::chrono::steady_clock::duration>(kSlice, deadline - now));
            } else {
                not_empty_.wait_for(l, kSlice);
            }
        }
        v = std::move(q_.front());
        q_.pop_front();
        l.unlock();
        not_full_.notify_one();
        return true;
    }

    // Pop everything, calling f on each item.
    template <class F>
    void drain(F f) {
        T v;
        while (try_pop(v)) f(v);
    }

    size_t size() {
        std::lock_guard<std::mutex> l(m_);
        return q_.size();
    }

private:
    static constexpr std::chrono::milliseconds kSlice{20};
    std::mutex m_;
    std::condition_variable not_empty_, not_full_;
    std::deque<T> q_;
    size_t capacity_;
};

#endif // BOUNDED_QUEUE_HPP
