// Regression test for common/shared_queue.hpp, used the way the runtimes use it. No GPU needed.
//
// The queues must not depend on which or how many threads use them: with a plain lock-free
// moodycamel::ConcurrentQueue every producer thread holds part of a fixed pool, so more than 32
// threads exhaust it, and on aarch64, where that part is never recycled, so do successive reloads.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "shared_queue.hpp"

#define CHECK(cond, ...)               \
    do {                               \
        if (!(cond)) {                 \
            std::printf("FAIL: ");     \
            std::printf(__VA_ARGS__);  \
            std::printf("\n");         \
            std::fflush(stdout);       \
            std::_Exit(1);             \
        }                              \
    } while (0)

static void wait_for(const std::atomic<bool> &flag) {
    while (!flag) std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

// One output queue for the life of the process, a new inference thread per model load,
// while unrelated host threads come and go (so that thread ids are not simply reused).
static void test_reload() {
    static SharedQueue<int> outputs;
    for (int load = 1; load <= 200; ++load) {
        std::atomic<bool> release{false};
        std::vector<std::thread> others;
        for (int i = 0; i < (load * 29) % 47; ++i) others.emplace_back([&] { wait_for(release); });
        std::thread([&] {
            for (int i = 0; i < 4; ++i) CHECK(outputs.try_enqueue(i), "reload: output dropped at load %d", load);
        }).join();
        int item;
        for (int i = 0; i < 4; ++i) CHECK(outputs.try_dequeue(item) && item == i, "reload: output lost at load %d", load);
        release = true;
        for (auto &t : others) t.join();
    }
}

// Many threads alive at once, one item each.
static void test_live_producers() {
    constexpr int THREADS = 100;
    SharedQueue<int> queue;
    std::atomic<int> refused{0}, done{0};
    std::atomic<bool> release{false};
    std::vector<std::thread> producers;
    for (int i = 0; i < THREADS; ++i)
        producers.emplace_back([&] {
            if (!queue.try_enqueue(1)) ++refused;
            ++done;
            wait_for(release);
        });
    while (done < THREADS) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    release = true;
    for (auto &t : producers) t.join();
    CHECK(refused == 0, "live producers: %d of %d threads refused", refused.load(), THREADS);
}

// The queue is still bounded, and a full queue recovers once it is read.
static void test_full() {
    SharedQueue<int> queue;
    for (int round = 0; round < 5; ++round) {
        int accepted = 0, item;
        while (accepted < 100000 && queue.try_enqueue(accepted)) ++accepted;
        CHECK(accepted == static_cast<int>(SharedQueue<int>::CAPACITY), "full: %d items accepted in round %d", accepted, round);
        for (int i = 0; i < accepted; ++i) CHECK(queue.try_dequeue(item) && item == i, "full: item %d lost", i);
        CHECK(!queue.try_dequeue(item), "full: queue not empty");
    }
}

int main() {
    test_reload();
    test_live_producers();
    test_full();
    std::printf("All tests passed\n");
}
