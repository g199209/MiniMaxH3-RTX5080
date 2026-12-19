#pragma once
// MiniMax H3 24-channel latent statistics, channel order before patchification.
constexpr float meanZ[] = {0.85809034f, -0.96065915f, 1.066164f,  -0.509033f,  -0.272758f, -1.36754f,
                           -0.255325f,  -0.269076f,   -0.537684f, -0.0464097f, 0.665737f,  0.196901f,
                           -0.546061f,  -0.403534f,   -0.23683f,  0.259285f,   -0.301339f, 0.211342f,
                           -1.120685f,  0.358193f,    -0.042251f, 0.260483f,   0.228641f,  0.705603f};
constexpr float stdZ[] = {1.222377f, 1.276726f, 1.683177f, 1.754946f, 1.563622f, 2.194144f,
                          0.965314f, 1.056989f, 0.841949f, 0.772995f, 1.895594f, 0.946842f,
                          0.799681f, 0.449889f, 0.719740f, 0.693629f, 2.961095f, 2.769420f,
                          3.049618f, 2.108805f, 3.276226f, 3.162736f, 2.281681f, 2.612784f};
constexpr float meanRGB[] = {.485f, .456f, .406f}, stdRGB[] = {.229f, .224f, .225f};
inline int patchIndex(int y, int x, int c, int w) {
    return ((y / 2) * (w / 2) + x / 2) * 96 + c * 4 + (y % 2) * 2 + x % 2;
}
struct Tile {
    int x, y;
};
inline vector<Tile> tiles(int w, int h) {
    vector<Tile> v;
    for (int y = 0;; y += 12) {
        for (int x = 0;; x += 12) {
            v.push_back({std::min(w - 16, x), std::min(h - 16, y)});
            if (x + 16 >= w)
                break;
        }
        if (y + 16 >= h)
            break;
    }
    return v;
}
