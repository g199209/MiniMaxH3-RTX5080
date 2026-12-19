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
struct Engine {
    cudnnHandle_t handle;
    std::map<std::array<int, 6>, Plan> plans;
    Engine() {
        if (cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS)
            throw std::runtime_error("cudnnCreate");
    }
    ~Engine() {
        plans.clear();
        cudnnDestroy(handle);
    }
};
} // namespace
void attention(void *q, void *k, void *v, void *out, int batch, int n, int h, int kv, int d, bool causal) {
    static Engine engine;
    auto &p = engine.plans.try_emplace({batch, n, h, kv, d, causal}, engine.handle, batch, n, h, kv, d, causal)
                  .first->second;
    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void *> data = {
        {p.q, q}, {p.k, k}, {p.v, v}, {p.y, out}};
    check(p.g.execute(engine.handle, data, p.scratch));
}
