#include "h3.hpp"
#include <fstream>
#include <nlohmann/json.hpp>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unordered_map>
namespace {
struct BPE {
    std::array<string, 256> bytes;
    std::unordered_map<string, int> vocab;
    std::unordered_map<string, int> ranks;
    explicit BPE(const fs::path &dir) {
        int next = 256;
        for (int i = 0; i < 256; i++) {
            int v = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174 ? i : next++;
            icu::UnicodeString(v).toUTF8String(bytes[i]);
        }
        std::ifstream input(dir / "vocab.json");
        auto json = nlohmann::json::parse(input);
        for (auto &[k, v] : json.items())
            vocab.emplace(k, v.get<int>());
        std::ifstream merges(dir / "merges.txt");
        require(bool(merges), "missing merges.txt");
        string a, b, line;
        int rank = 0;
        while (std::getline(merges, line)) {
            if (line.starts_with("#version:"))
                continue;
            std::istringstream s(line);
            if (s >> a >> b)
                ranks.emplace(a + " " + b, rank++);
        }
    }
    void encode(const string &text, vector<int> &ids) {
        UErrorCode status = U_ZERO_ERROR;
        icu::UnicodeString input;
        icu::Normalizer2::getNFCInstance(status)->normalize(icu::UnicodeString::fromUTF8(text), input, status);
        icu::UnicodeString pattern = icu::UnicodeString::fromUTF8(
            R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)");
        icu::RegexMatcher re(pattern, input, 0, status);
        while (re.find(status)) {
            string piece;
            re.group(status).toUTF8String(piece);
            vector<string> parts;
            for (unsigned char c : piece)
                parts.push_back(bytes[c]);
            while (parts.size() > 1) {
                int best = INT_MAX;
                size_t at = 0;
                for (size_t i = 1; i < parts.size(); i++) {
                    auto j = ranks.find(parts[i - 1] + " " + parts[i]);
                    if (j != ranks.end() && j->second < best) {
                        best = j->second;
                        at = i;
                    }
                }
                if (!at)
                    break;
                parts[at - 1] += parts[at];
                parts.erase(parts.begin() + at);
            }
            for (auto &p : parts)
                ids.push_back(vocab.at(p));
        }
        require(U_SUCCESS(status), "invalid prompt");
    }
};
} // namespace
Prompt tokenize(const Options &o, const vector<Image> &images) {
    BPE bpe(o.models / "assets/qwen2-tokenizer");
    Prompt p;
    float cursor = 0;
    auto text = [&](string s) {
        bpe.encode(s, p.ids);
        while (p.pos.size() < p.ids.size()) {
            p.tags.push_back(1);
            p.pos.push_back({cursor, cursor, cursor});
            cursor++;
        }
    };
    for (auto &i : images) {
        text("Picture " + to_string(p.starts.size() + 1) + ": ");
        p.ids.push_back(151652);
        p.tags.push_back(0);
        p.pos.push_back({cursor, cursor, cursor});
        cursor++;
        p.starts.push_back(p.ids.size());
        for (int y = 0; y < i.h / 32; y++)
            for (int x = 0; x < i.w / 32; x++) {
                p.ids.push_back(0);
                p.tags.push_back(0);
                p.pos.push_back({cursor, cursor + y, cursor + x});
            }
        cursor += std::max(i.w, i.h) / 32;
        p.ids.push_back(151653);
        p.tags.push_back(0);
        p.pos.push_back({cursor, cursor, cursor});
        cursor++;
    }
    text(o.prompt);
    require(!p.ids.empty() && p.ids.size() <= 16384, "prompt and reference length must be 1..16384 tokens");
    return p;
}
