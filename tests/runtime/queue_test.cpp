/**
 * Queue / validation regression test for the NVIDIA ONNX Runtime OAAX runtime
 * (starvation, bad requests, slow consumers, stuck requests).
 *
 * Usage: ./queue_test data/relu_1x4.onnx [data/loop_x.onnx]
 *   relu_1x4.onnx: float input "x" [1,4] -> "y".
 *   loop_x.onnx (optional): same signature, but a request with x[0]=1e18 runs
 *   practically forever; used to check that a stuck request cannot wedge the runtime.
 *
 * Covers: more than 32 producer threads (live and short-lived), rejection of
 * malformed requests at enqueue, backpressure instead of silent loss, a blocked
 * retrieve waking on cleanup, enqueue racing a model reload, and cleanup/reload
 * returning while one request never finishes.
 */
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>
#include <string>
#include <thread>
#include <vector>
#include "interface.h"

using namespace std;
using ms = chrono::milliseconds;

#define PASS(msg) cout << "  PASS: " << (msg) << endl
#define FAIL(msg) do { cerr << "  FAIL: " << (msg) << endl; runtime_cleanup(); return 1; } while (0)
#define ASSERT(cond, msg) do { if (!(cond)) FAIL(msg); } while (0)

static const char *g_model;
static const char *g_loop_model;   // optional: x[1,4] -> y, runs int(max(x)) loop iterations

// A request for the relu model. Owned by the caller until accepted.
static Tensors *make_input(int id, TensorElementType type = DATA_TYPE_FLOAT, int rank = 2,
                           int d0 = 1, int d1 = 4, const char *name = "x")
{
    auto *t = (Tensors *)calloc(1, sizeof(Tensors));
    t->id = id;
    t->num_tensors = 1;
    t->tensors = (TensorDescriptor *)calloc(1, sizeof(TensorDescriptor));
    TensorDescriptor &td = t->tensors[0];
    td.name = strdup(name);
    td.data_type = type;
    td.rank = rank;
    td.shape = (int *)malloc(sizeof(int) * 2);
    td.shape[0] = d0;
    td.shape[1] = d1;
    td.data_size = 4 * sizeof(float);
    td.data = calloc(4, sizeof(float));
    return t;
}

static void free_tensors(Tensors *t)
{
    for (int i = 0; i < t->num_tensors && t->tensors; ++i) {
        free(t->tensors[i].name);
        free(t->tensors[i].shape);
        free(t->tensors[i].data);
    }
    free(t->tensors);
    free(t);
}

static bool start()
{
    const char *keys[] = {"log_level"};
    const char *values[] = {"4"};
    Config cfg{1, keys, values};
    if (runtime_init(cfg) != RUNTIME_STATUS_SUCCESS) return false;
    ModelConfig mc{};
    mc.file_path = g_model;
    return runtime_load_models(1, &mc) == RUNTIME_STATUS_SUCCESS;
}

// Retrieve until `timeout_ms` passes without an output; record and free ids.
static int drain(multiset<int> *ids, int timeout_ms)
{
    int n = 0, model = -1;
    Tensors *out = nullptr;
    while (runtime_retrieve_output(&model, &out, timeout_ms) == RUNTIME_STATUS_SUCCESS) {
        if (ids) ids->insert(out->id);
        free_tensors(out);
        ++n;
    }
    return n;
}

// `producers` threads (live or one per frame) send `frames` each; a consumer drains.
static void run_producers(int producers, int frames, bool short_lived, int *accepted, int *received,
                         bool *each_answered_once)
{
    atomic<int> ok{0};
    atomic<bool> done{false};
    multiset<int> ids;
    thread consumer([&] {
        while (!done) drain(&ids, 20);
        drain(&ids, 300);
    });
    atomic<int> next_id{0};
    auto send = [&](int id) {
        Tensors *t = make_input(id);
        if (runtime_enqueue_input(0, t) == RUNTIME_STATUS_SUCCESS) ok++;
        else free_tensors(t);
    };
    if (short_lived) {
        // A common host pattern: one new thread per frame, plus long-lived threads
        // that keep taking the freed stacks so thread ids are not reused.
        atomic<bool> stop{false};
        vector<thread> squatters;
        for (int i = 0; i < producers * frames; ++i) {
            thread([&, id = next_id++] { send(id); }).join();
            if (i < 64) squatters.emplace_back([&] { while (!stop) this_thread::sleep_for(ms(5)); });
        }
        stop = true;
        for (auto &t : squatters) t.join();
    } else {
        vector<thread> th;
        for (int p = 0; p < producers; ++p)
            th.emplace_back([&] {
                for (int f = 0; f < frames; ++f) { send(next_id++); this_thread::sleep_for(ms(2)); }
            });
        for (auto &t : th) t.join();
    }
    done = true;
    consumer.join();
    *accepted = ok;
    *received = (int)ids.size();
    *each_answered_once = set<int>(ids.begin(), ids.end()).size() == ids.size();
}

int main(int argc, char **argv)
{
    ASSERT(argc > 1, "usage: queue_test <relu_1x4.onnx>");
    g_model = argv[1];
    g_loop_model = argc > 2 ? argv[2] : nullptr;
    cout << "=== NVIDIA OAAX v2 Runtime Queue Test ===" << endl;
    ASSERT(start(), "init + load_models failed");
    {   // Warm-up: on a GPU the first Run (CUDA/cuDNN init, algorithm search) takes seconds,
        // during which 64 producers legitimately fill the 1024-slot input queue.
        Tensors *warm = make_input(-1);
        ASSERT(runtime_enqueue_input(0, warm) == RUNTIME_STATUS_SUCCESS, "warm-up enqueue failed");
        ASSERT(drain(nullptr, 60000) == 1, "warm-up request was not answered");
    }

    cout << "\n[1] 64 live producer threads: every request accepted and answered once" << endl;
    {
        int ok, got; bool once;
        run_producers(64, 20, false, &ok, &got, &once);
        ASSERT(ok == 64 * 20, "enqueue rejected requests with only 64 producers (queue starvation)");
        ASSERT(got == ok && once, "accepted requests were not each answered exactly once");
        PASS("1280 requests, 64 producers");
    }

    cout << "\n[2] one short-lived thread per frame, other threads churning (short-lived threads)" << endl;
    {
        int ok, got; bool once;
        run_producers(1, 600, true, &ok, &got, &once);
        ASSERT(ok == 600, "enqueue rejected requests from short-lived threads (queue starvation)");
        ASSERT(got == ok && once, "accepted requests were not each answered exactly once");
        PASS("600 requests from 600 distinct threads");
    }

    cout << "\n[3] malformed requests are rejected at enqueue and stay the caller's" << endl;
    {
        struct Case { const char *what; RuntimeStatus want; Tensors *t; };
        Tensors *null_shape = make_input(1); free(null_shape->tensors[0].shape); null_shape->tensors[0].shape = nullptr;
        Tensors *null_data = make_input(1); free(null_data->tensors[0].data); null_data->tensors[0].data = nullptr;
        Tensors *null_name = make_input(1); free(null_name->tensors[0].name); null_name->tensors[0].name = nullptr;
        Tensors *null_list = make_input(1); free_tensors(make_input(1));
        free(null_list->tensors[0].name); free(null_list->tensors[0].shape); free(null_list->tensors[0].data);
        free(null_list->tensors); null_list->tensors = nullptr;
        Tensors *neg_rank = make_input(1, DATA_TYPE_FLOAT, -1);
        Tensors *short_buf = make_input(1); short_buf->tensors[0].data_size = 4;
        Tensors *none = make_input(1); none->num_tensors = 0;
        Case cases[] = {
            {"wrong dtype", RUNTIME_STATUS_TENSOR_TYPE_MISMATCH, make_input(1, DATA_TYPE_INT32)},
            {"wrong rank", RUNTIME_STATUS_TENSOR_SHAPE_MISMATCH, make_input(1, DATA_TYPE_FLOAT, 1)},
            {"wrong shape", RUNTIME_STATUS_TENSOR_SHAPE_MISMATCH, make_input(1, DATA_TYPE_FLOAT, 2, 1, 5)},
            {"negative dim", RUNTIME_STATUS_TENSOR_SHAPE_MISMATCH, make_input(1, DATA_TYPE_FLOAT, 2, 1, -4)},
            {"unknown input name", RUNTIME_STATUS_INVALID_TENSOR, make_input(1, DATA_TYPE_FLOAT, 2, 1, 4, "nope")},
            {"no tensors", RUNTIME_STATUS_INVALID_TENSOR, none},
            {"null name", RUNTIME_STATUS_INVALID_TENSOR, null_name},
            {"null tensor list", RUNTIME_STATUS_INVALID_TENSOR, null_list},
            {"null shape", RUNTIME_STATUS_TENSOR_SHAPE_MISMATCH, null_shape},
            {"null data", RUNTIME_STATUS_INVALID_TENSOR, null_data},
            {"data buffer too small", RUNTIME_STATUS_INVALID_TENSOR, short_buf},
            {"negative rank", RUNTIME_STATUS_TENSOR_SHAPE_MISMATCH, neg_rank},
        };
        for (auto &c : cases) {
            RuntimeStatus rc = runtime_enqueue_input(0, c.t);
            cout << "  " << c.what << " -> status " << rc << endl;
            ASSERT(rc == c.want, c.what);
            c.t->num_tensors = 1;   // "no tensors" case: let free_tensors release the buffers
            free_tensors(c.t);
        }
        ASSERT(drain(nullptr, 200) == 0, "a rejected request produced an output");
        const char *info = runtime_get_info();
        ASSERT(info && strstr(info, "\"requests_in_flight\":0"), "rejected requests are counted as in flight");
        PASS("12 malformed shapes rejected, no crash, nothing in flight");
    }

    cout << "\n[4] a host that does not retrieve loses old results but the runtime never blocks" << endl;
    {
        int ok = 0, rejected = 0;
        for (int i = 0; i < 3000; ++i) {
            Tensors *t = make_input(i);
            if (runtime_enqueue_input(0, t) == RUNTIME_STATUS_SUCCESS) ++ok;
            else { ++rejected; free_tensors(t); }
            if (i % 200 == 199) this_thread::sleep_for(ms(50));
        }
        this_thread::sleep_for(ms(500));
        const char *info = runtime_get_info();
        cout << "  accepted " << ok << ", rejected " << rejected << ", info " << (info ? info : "null") << endl;
        ASSERT(ok > 1024, "the flood did not exceed the output queue capacity");
        multiset<int> ids;
        int got = drain(&ids, 500);
        cout << "  retrieved " << got << " of " << ok << " accepted (the rest dropped, oldest first)" << endl;
        ASSERT(got > 0 && got <= 1024, "retrievable results should be the newest <= 1024");
        ASSERT(set<int>(ids.begin(), ids.end()).size() == ids.size(), "a request was answered twice");
        info = runtime_get_info();
        ASSERT(info && strstr(info, "\"requests_in_flight\":0"), "requests_in_flight is not 0 when idle");
        // The flood must not have wedged anything: a new request is answered.
        Tensors *t = make_input(99999);
        ASSERT(runtime_enqueue_input(0, t) == RUNTIME_STATUS_SUCCESS, "enqueue refused after the flood was drained");
        multiset<int> after;
        ASSERT(drain(&after, 1000) == 1 && after.count(99999) == 1, "a request after the flood was not answered");
        PASS("old results dropped, nothing double-answered, runtime still serving, in flight back to 0");
    }

    cout << "\n[5] a blocked retrieve_output(-1) wakes when cleanup runs" << endl;
    {
        atomic<bool> returned{false};
        thread waiter([&] { int m; Tensors *o; runtime_retrieve_output(&m, &o, -1); returned = true; });
        this_thread::sleep_for(ms(300));
        runtime_cleanup();
        for (int i = 0; i < 50 && !returned; ++i) this_thread::sleep_for(ms(100));
        ASSERT(returned, "retrieve_output(-1) stayed blocked after cleanup");
        waiter.join();
        PASS("woke within 5 s");
    }

    cout << "\n[6] enqueue racing runtime_load_models must not crash" << endl;
    {
        ASSERT(start(), "init after cleanup failed");
        atomic<bool> stop{false};
        thread producer([&] {
            while (!stop) {
                Tensors *t = make_input(0);
                if (runtime_enqueue_input(0, t) != RUNTIME_STATUS_SUCCESS) free_tensors(t);
                drain(nullptr, 0);
            }
        });
        ModelConfig mc{};
        mc.file_path = g_model;
        for (int i = 0; i < 20; ++i) runtime_load_models(1, &mc);
        stop = true;
        producer.join();
        PASS("20 reloads under load");
    }

    if (g_loop_model) {
        cout << "\n[7] one request that never finishes must not wedge cleanup / reload" << endl;
        runtime_cleanup();
        ModelConfig mcs[2] = {};
        mcs[0].file_path = g_loop_model;
        mcs[1].file_path = g_model;
        const char *keys[] = {"log_level"}, *values[] = {"4"};
        Config cfg{1, keys, values};
        ASSERT(runtime_init(cfg) == RUNTIME_STATUS_SUCCESS, "init failed");
        ASSERT(runtime_load_models(2, mcs) == RUNTIME_STATUS_SUCCESS, "load of the 2 models failed");
        Tensors *poison = make_input(1);
        ((float *)poison->tensors[0].data)[0] = 1e18f;
        ASSERT(runtime_enqueue_input(0, poison) == RUNTIME_STATUS_SUCCESS, "poison request refused");
        this_thread::sleep_for(ms(300));
        // The other model keeps answering while model 0 is stuck.
        Tensors *good = make_input(2);
        ASSERT(runtime_enqueue_input(1, good) == RUNTIME_STATUS_SUCCESS, "healthy model refused a request");
        multiset<int> ids;
        ASSERT(drain(&ids, 1000) == 1, "healthy model did not answer while another model is stuck");
        // Reload must return in bounded time, and the runtime must serve afterwards.
        auto t0 = chrono::steady_clock::now();
        ModelConfig only_relu{};
        only_relu.file_path = g_model;
        ASSERT(runtime_load_models(1, &only_relu) == RUNTIME_STATUS_SUCCESS, "reload failed");
        auto took = chrono::duration_cast<chrono::seconds>(chrono::steady_clock::now() - t0).count();
        cout << "  reload with a stuck request took " << took << " s" << endl;
        ASSERT(took < 15, "reload blocked on the stuck request");
        Tensors *after = make_input(3);
        ASSERT(runtime_enqueue_input(0, after) == RUNTIME_STATUS_SUCCESS, "enqueue refused after reload");
        multiset<int> ids2;
        ASSERT(drain(&ids2, 1000) == 1, "no answer after reload");
        t0 = chrono::steady_clock::now();
        ASSERT(runtime_cleanup() == RUNTIME_STATUS_SUCCESS, "cleanup failed");
        ASSERT(chrono::steady_clock::now() - t0 < chrono::seconds(15), "cleanup blocked");
        PASS("healthy model served, reload and cleanup returned");
    }

    runtime_cleanup();
    cout << "\nAll queue tests passed." << endl;
    return 0;
}
