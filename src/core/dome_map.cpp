#include "core/dome_map.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>

namespace ucr {
namespace {

// The cells of a w x h grid along a generalised Hilbert curve (Cerveny's gilbert2d): each step
// moves to a neighbouring cell, for any w and h.
void Gilbert(int x, int y, int ax, int ay, int bx, int by, std::vector<uint32_t>* order, int gridWidth)
{
    const auto sgn = [](int v) { return (v > 0) - (v < 0); };
    const auto half = [](int v) { return v >= 0 ? v / 2 : -((-v + 1) / 2); };  // floor(v / 2)
    const int w = std::abs(ax + ay), h = std::abs(bx + by);
    const int dax = sgn(ax), day = sgn(ay), dbx = sgn(bx), dby = sgn(by);
    if (h == 1)
    {
        for (int i = 0; i < w; ++i, x += dax, y += day)
            order->push_back(uint32_t(y * gridWidth + x));
        return;
    }
    if (w == 1)
    {
        for (int i = 0; i < h; ++i, x += dbx, y += dby)
            order->push_back(uint32_t(y * gridWidth + x));
        return;
    }
    int ax2 = half(ax), ay2 = half(ay), bx2 = half(bx), by2 = half(by);
    const int w2 = std::abs(ax2 + ay2), h2 = std::abs(bx2 + by2);
    if (2 * w > 3 * h)
    {
        if ((w2 % 2) != 0 && w > 2)
        {
            ax2 += dax;
            ay2 += day;
        }
        Gilbert(x, y, ax2, ay2, bx, by, order, gridWidth);
        Gilbert(x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by, order, gridWidth);
        return;
    }
    if ((h2 % 2) != 0 && h > 2)
    {
        bx2 += dbx;
        by2 += dby;
    }
    Gilbert(x, y, bx2, by2, ax2, ay2, order, gridWidth);
    Gilbert(x + bx2, y + by2, ax, ay, bx - bx2, by - by2, order, gridWidth);
    Gilbert(x + (ax - dax) + (bx2 - dbx), y + (ay - day) + (by2 - dby), -bx2, -by2, -(ax - ax2), -(ay - ay2),
            order, gridWidth);
}

std::vector<uint32_t> HilbertOrder(int w, int h)
{
    std::vector<uint32_t> order;
    order.reserve(size_t(w) * h);
    if (w >= h)
        Gilbert(0, 0, w, 0, 0, h, &order, w);
    else
        Gilbert(0, 0, 0, h, w, 0, &order, w);
    return order;
}

size_t wholeGroups(size_t floats) { return (floats + 3) / 4 * 4; }

}  // namespace

DomeMap buildDomeMap(const std::vector<double>& weight, int width, int height)
{
    DomeMap map;
    double total = 0.0;
    for (double v : weight)
        total += v;
    if (!(total > 0.0))
        return map;
    map.width = uint32_t(width);
    map.height = uint32_t(height);
    const size_t count = weight.size();
    map.parts = 1u;
    while (size_t(map.parts) * 2u <= count)
        map.parts *= 2u;

    const size_t records = wholeGroups(count), starts = records + 4 * count;
    map.data.resize(wholeGroups(starts + map.parts + 1));
    for (size_t i = 0; i < count; ++i)
        map.data[i] = float(weight[i] / total);
    const std::vector<uint32_t> order = HilbertOrder(width, height);
    double running = 0.0;
    float from = 0.0f;
    for (size_t i = 0; i < count; ++i)
    {
        running += weight[order[i]];
        const float to = i + 1 < count ? float(running / total) : 1.0f;
        float* record = map.data.data() + records + 4 * i;
        record[0] = from;
        record[1] = to;
        record[2] = float(order[i]);
        record[3] = map.data[order[i]];
        from = to;
    }
    size_t step = 0;
    for (uint32_t k = 0; k <= map.parts; ++k)
    {
        const float u = float(k) / float(map.parts);
        while (step + 1 < count && map.data[records + 4 * step + 1] <= u)
            ++step;
        map.data[starts + k] = float(step);
    }
    return map;
}

}  // namespace ucr
