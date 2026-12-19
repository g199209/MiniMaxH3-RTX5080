#pragma once
#include "h3.hpp"
#include <future>

// WSL can block in fadvise. Keep a bounded window of requests in
// flight while the uploader stages earlier layers.
class Prefetch {
    const File &file;
    const string prefix;
    const int layers;
    std::array<std::future<void>, 2> jobs;
    void issue(int i) {
        auto &job = jobs[i % jobs.size()];
        if (job.valid())
            job.get();
        if (i < layers)
            job =
                std::async(std::launch::async, [&f = file, key = prefix + to_string(i) + "."] { f.warm(key); });
    }

  public:
    Prefetch(const File &f, string p, int n) : file(f), prefix(std::move(p)), layers(n) {
        for (unsigned i = 0; i < jobs.size(); ++i)
            issue(i);
    }
    void advance(int current) { issue(current + jobs.size()); }
};
