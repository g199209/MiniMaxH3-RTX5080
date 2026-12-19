#include <cmath>
#include <cudnn_frontend.h>
#include <map>
#include <stdexcept>
namespace fe = cudnn_frontend;
namespace {
void check(fe::error_t r) {
    if (!r.is_good())
        throw std::runtime_error("SDPA: " + r.get_message());
}
struct Plan {
    fe::graph::Graph g;
    std::shared_ptr<fe::graph::Tensor_attributes> q, k, v, y;
    void *scratch{};
    Plan(cudnnHandle_t handle, int batch, int n, int h, int kv, int d, bool causal) {
        g.set_io_data_type(fe::DataType_t::BFLOAT16)
            .set_intermediate_data_type(fe::DataType_t::FLOAT)
            .set_compute_data_type(fe::DataType_t::FLOAT);
        auto attr = [&](int heads) {
            return fe::graph::Tensor_attributes()
                .set_dim({batch, heads, n, d})
                .set_stride({n * heads * d, d, heads * d, 1});
        };
        q = g.tensor(attr(h));
        k = g.tensor(attr(kv));
        v = g.tensor(attr(kv));
        auto opt = fe::graph::SDPA_attributes().set_attn_scale(1.f / std::sqrt(float(d)));
        if (causal)
            opt.set_causal_mask(true);
        y = g.sdpa(q, k, v, opt)[0];
        y->set_output(true).set_dim({batch, h, n, d}).set_stride({n * h * d, d, h * d, 1});
        check(g.build(handle, {fe::HeurMode_t::A}));
        int64_t bytes = 0;
        check(g.get_workspace_size(bytes));
        if (bytes && cudaMalloc(&scratch, bytes) != cudaSuccess)
            throw std::runtime_error("SDPA workspace");
    }
    ~Plan() { cudaFree(scratch); }
};

using P = std::shared_ptr<fe::graph::Tensor_attributes>;
struct Plan8 {
    fe::graph::Graph g;
    P q, k, v, y, one, ds, sc, mx, my;
    void *scratch = nullptr;
    float *values = nullptr;
    Plan8(cudnnHandle_t handle, int n) {
        using T = fe::DataType_t;
        g.set_io_data_type(T::FP8_E4M3).set_intermediate_data_type(T::FLOAT).set_compute_data_type(T::FLOAT);
        auto a = fe::graph::Tensor_attributes().set_dim({1, 56, n, 128}).set_stride({n * 7168, 128, 7168, 1});
        q = g.tensor(a);
        k = g.tensor(a);
        v = g.tensor(a);
        auto f = fe::graph::Tensor_attributes()
                     .set_dim({1, 1, 1, 1})
                     .set_stride({1, 1, 1, 1})
                     .set_data_type(T::FLOAT);
        one = g.tensor(f);
        ds = g.tensor(f);
        sc = g.tensor(f);
        auto opt =
            fe::graph::SDPA_fp8_attributes().set_generate_stats(false).set_attn_scale(1 / std::sqrt(128.f));
        auto out = g.sdpa_fp8(q, k, v, one, one, one, ds, sc, one, opt);
        y = out[0];
        mx = out[2];
        my = out[3];
        y->set_output(true).set_dim({1, 56, n, 128}).set_stride({n * 7168, 128, 7168, 1});
        for (auto t : {mx, my})
            t->set_output(true).set_dim({1, 1, 1, 1}).set_stride({1, 1, 1, 1}).set_data_type(T::FLOAT);
        check(g.build(handle, {fe::HeurMode_t::A}));
        int64_t size = 0;
        check(g.get_workspace_size(size));
        if (cudaMalloc(&scratch, size + 256) != cudaSuccess)
            throw std::runtime_error("FP8 SDPA workspace");
        values = (float *)scratch;
        float c[] = {1, 1.f / 448, 448};
        if (cudaMemcpy(values, c, sizeof(c), cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("FP8 SDPA scales");
    }
    ~Plan8() { cudaFree(scratch); }
};

struct Engine {
    std::map<int, Plan8> fp8;
    cudnnHandle_t handle;
    std::map<std::array<int, 6>, Plan> plans;
    Engine() {
        if (cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS)
            throw std::runtime_error("cudnnCreate");
    }
    ~Engine() {
        plans.clear();
        fp8.clear();
        cudnnDestroy(handle);
    }
};
} // namespace
void attn8(void *q, void *k, void *v, void *y, int n) {
    static Engine engine;
    auto &p = engine.fp8.try_emplace(n, engine.handle, n).first->second;
    auto s = p.values;
    std::unordered_map<P, void *> pack = {{p.q, q},      {p.k, k},      {p.v, v},      {p.y, y},     {p.one, s},
                                          {p.ds, s + 1}, {p.sc, s + 2}, {p.mx, s + 3}, {p.my, s + 4}};
    check(p.g.execute(engine.handle, pack, s + 64));
}
void attention(void *q, void *k, void *v, void *out, int batch, int n, int h, int kv, int d, bool causal) {
    static Engine engine;
    auto &p = engine.plans.try_emplace({batch, n, h, kv, d, causal}, engine.handle, batch, n, h, kv, d, causal)
                  .first->second;
    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void *> data = {
        {p.q, q}, {p.k, k}, {p.v, v}, {p.y, out}};
    check(p.g.execute(engine.handle, data, p.scratch));
}
