/**
 * Request handling test for the NVIDIA ONNX Runtime OAAX runtime.
 *
 * Usage: ./request_test data/relu_1x4.onnx   (float input "x" [1,4] -> "y")
 *
 * Covers: rejection of requests that do not match the model, requests_in_flight,
 * a blocked retrieve_output(-1) waking on cleanup, and enqueue_input racing
 * runtime_load_models. Queue capacity and thread counts: see tests/queue/.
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

static bool in_flight(int n)
{
    const char *info = runtime_get_info();
    return info && strstr(info, ("\"requests_in_flight\":" + to_string(n) + "}").c_str());
}

int main(int argc, char **argv)
{
    ASSERT(argc > 1, "usage: request_test <relu_1x4.onnx>");
    g_model = argv[1];
    cout << "=== NVIDIA OAAX v2 Runtime Request Test ===" << endl;
    ASSERT(start(), "init + load_models failed");

    cout << "\n[1] requests that do not match the model are rejected and stay the caller's" << endl;
    {
        struct Case { const char *what; RuntimeStatus want; Tensors *t; };
        Tensors *null_shape = make_input(1); free(null_shape->tensors[0].shape); null_shape->tensors[0].shape = nullptr;
        Tensors *null_data = make_input(1); free(null_data->tensors[0].data); null_data->tensors[0].data = nullptr;
        Tensors *null_name = make_input(1); free(null_name->tensors[0].name); null_name->tensors[0].name = nullptr;
        Tensors *null_list = make_input(1);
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
            ASSERT(runtime_get_error(), "no error message for a rejected request");
            c.t->num_tensors = 1;   // "no tensors" case: let free_tensors release the buffers
            free_tensors(c.t);
        }
        ASSERT(drain(nullptr, 500) == 0, "a rejected request produced an output");
        ASSERT(in_flight(0), "rejected requests are counted as in flight");
        PASS("12 rejected, no crash, nothing in flight");
    }

    cout << "\n[2] requests_in_flight counts accepted and not yet retrieved requests" << endl;
    {
        for (int i = 0; i < 3; ++i)
            ASSERT(runtime_enqueue_input(0, make_input(i)) == RUNTIME_STATUS_SUCCESS, "enqueue failed");
        this_thread::sleep_for(ms(2000));   // answered by now, still not retrieved
        ASSERT(in_flight(3), "expected 3 requests in flight");
        ASSERT(drain(nullptr, 1000) == 3, "expected 3 outputs");
        ASSERT(in_flight(0), "expected nothing in flight");
        PASS("3, then 0");
    }

    cout << "\n[3] a blocked retrieve_output(-1) wakes when cleanup runs" << endl;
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

    cout << "\n[4] enqueue_input from 4 threads racing 20 reloads" << endl;
    {
        ASSERT(start(), "init after cleanup failed");
        atomic<bool> stop{false};
        vector<thread> producers;
        for (int p = 0; p < 4; ++p)
            producers.emplace_back([&] {
                while (!stop) {
                    Tensors *t = make_input(0);
                    if (runtime_enqueue_input(0, t) != RUNTIME_STATUS_SUCCESS) {
                        free_tensors(t);
                        runtime_get_error();
                    }
                    drain(nullptr, 0);
                }
            });
        ModelConfig mc{};
        mc.file_path = g_model;
        bool loaded = true;
        for (int i = 0; i < 20 && loaded; ++i) loaded = runtime_load_models(1, &mc) == RUNTIME_STATUS_SUCCESS;
        stop = true;
        for (auto &t : producers) t.join();
        ASSERT(loaded, "a reload failed under load");
        drain(nullptr, 500);
        ASSERT(in_flight(0), "requests_in_flight drifted across reloads");
        PASS("20 reloads, count back to 0");
    }

    runtime_cleanup();
    cout << "\nAll request tests passed." << endl;
    return 0;
}
