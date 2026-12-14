// Opaque, two-sided camera-space triangle rasterizer for mask contour fitting.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {
constexpr double near_m = 0.001;
struct Vertex { double x, y, z; };
struct Pixel { double x, y, iz; };

// Clip the polygon in 3-D before perspective division. A shaft may pass through
// the camera plane while its distal portion is still well inside the image.
int clip_near(const Vertex *v, Vertex *out) {
    int n = 0;
    Vertex a = v[2];
    for (int i = 0; i < 3; ++i) {
        const Vertex b = v[i];
        if ((a.z >= near_m) != (b.z >= near_m)) {
            const double t = (near_m - a.z) / (b.z - a.z);
            out[n++] = {a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), near_m};
        }
        if (b.z >= near_m) out[n++] = b;
        a = b;
    }
    return n;
}

void draw(Pixel a, Pixel b, Pixel c, uint8_t region, int h, int w,
          float *depth, uint8_t *regions) {
    // Integer coordinates are pixel centers. Keep a tiny tolerance for shared
    // edges lying on a grid line after floating-point projection.
    constexpr double eps = 1e-9;
    const double xmin = std::max(0.0, std::min({a.x, b.x, c.x}) - eps);
    const double xmax = std::min(w - 1.0, std::max({a.x, b.x, c.x}) + eps);
    const double ymin = std::max(0.0, std::min({a.y, b.y, c.y}) - eps);
    const double ymax = std::min(h - 1.0, std::max({a.y, b.y, c.y}) + eps);
    if (xmin > xmax || ymin > ymax) return;
    const int x0 = int(std::ceil(xmin)), x1 = int(xmax);
    const int y0 = int(std::ceil(ymin)), y1 = int(ymax);
    if (x0 > x1 || y0 > y1) return;

    const double bx = b.x - a.x, by = b.y - a.y;
    const double cx = c.x - a.x, cy = c.y - a.y;
    const double det = bx * cy - by * cx;
    if (!std::isfinite(det) || std::abs(det) < 1e-14) return;
    const double du = cy / det, dv = -by / det;
    for (int y = y0; y <= y1; ++y) {
        const std::size_t row = std::size_t(y) * w;
        double u = ((x0 - a.x) * cy - (y - a.y) * cx) / det;
        double v = ((y - a.y) * bx - (x0 - a.x) * by) / det;
        for (int x = x0; x <= x1; ++x, u += du, v += dv) {
            const double s = 1.0 - u - v;
            if (s < -eps || u < -eps || v < -eps) continue;
            // Reciprocal depth is affine in screen coordinates.
            const float z = float(1.0 / (s * a.iz + u * b.iz + v * c.iz));
            if (z > 0 && z < depth[row + x]) {
                depth[row + x] = z;
                regions[row + x] = region;
            }
        }
    }
}
}  // namespace

extern "C" void rasterize(const double *vertices, const int32_t *faces,
                          const uint8_t *labels, const double *k,
                          int count, int h, int w, float *depth, uint8_t *regions) {
    for (int i = 0; i < count; ++i, faces += 3) {
        Vertex triangle[3], polygon[4];
        for (int j = 0; j < 3; ++j) {
            const double *p = vertices + std::size_t(faces[j]) * 3;
            triangle[j] = {p[0], p[1], p[2]};
        }
        const int n = clip_near(triangle, polygon);
        if (n < 3) continue;
        Pixel pixels[4];
        for (int j = 0; j < n; ++j) {
            const Vertex p = polygon[j];
            pixels[j] = {(k[0] * p.x + k[1] * p.y) / p.z + k[2],
                         (k[3] * p.x + k[4] * p.y) / p.z + k[5], 1.0 / p.z};
        }
        for (int j = 2; j < n; ++j)
            draw(pixels[0], pixels[j - 1], pixels[j], labels[i], h, w, depth, regions);
    }
}
