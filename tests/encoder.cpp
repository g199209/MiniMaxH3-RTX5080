#include "h3.hpp"
int main() {
    Options o;
    o.models = getenv("H3_MODELS");
    o.prompt = "A red fox in snow, soft sunlight and a green pine tree.";
    Timer t;
    auto p = tokenize(o, {});
    for (int i : p.ids)
        std::cerr << i << " ";
    std::cerr << "\n";
    t.log("tokenize");
    auto x = encode_text(o, p, {});
    t.log("encoder");
    double sq = 0;
    for (auto a : x)
        sq += float(a) * float(a);
    std::cerr << "rms=" << sqrt(sq / x.size()) << "\n";
    require(sq > 0 && std::isfinite(sq), "bad output");
}
