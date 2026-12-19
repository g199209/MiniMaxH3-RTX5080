#include "h3.hpp"
int main() {
    Options o;
    require(getenv("H3_MODELS") != nullptr, "set H3_MODELS for the encoder test");
    o.models = getenv("H3_MODELS");
    o.prompt = "A red fox in snow, soft sunlight and a green pine tree.";
    Timer t;
    auto p = tokenize(o, {});
    for (int i : p.ids)
        std::cerr << i << " ";
    std::cerr << "\n";
    require(p.ids == vector<int>{32, 2518, 38835, 304, 11794, 11, 8413, 39020, 323, 264, 6176, 33597, 4916, 13},
            "token ids");
    t.log("tokenize");
    auto x = encode_text(o, p, {});
    t.log("encoder");
    double sq = 0;
    for (auto a : x)
        sq += float(a) * float(a);
    std::cerr << "rms=" << sqrt(sq / x.size()) << "\n";
    require(sqrt(sq / x.size()) > 50 && sqrt(sq / x.size()) < 65, "Qwen activation range");
    require(sq > 0 && std::isfinite(sq), "bad output");
}
