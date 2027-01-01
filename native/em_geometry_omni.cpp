// Fast C++ 2D Amanatides & Woo DDA kernel matching models/em_features.py::trace_rays_dda_grid 1:1.
// Zero external dependencies; compiles cleanly with:
//   g++ -O3 -shared -fPIC native/em_geometry_omni.cpp -o native/libem_geometry_omni.so
// Portable across x86_64 workstations and Jetson Xavier NX (aarch64).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

extern "C" {

void trace_rays_dda_batch_c(
    int32_t N,
    int32_t G,
    double extent_m,
    const double* p0_xy,       // [N, 2]
    const double* p1_xy,       // [N, 2]
    const uint8_t* occ_grid,   // [G, G] row-major [ix * G + iy]
    const uint8_t* unk_grid,   // [G, G]
    const float* clear_grid,   // [G, G]
    float* out_dist,           // [N]
    float* out_n_wall,         // [N]
    float* out_l_occ,          // [N]
    float* out_l_unk,          // [N]
    float* out_unk_frac,       // [N]
    float* out_first_hit_frac, // [N]
    float* out_last_exit_frac, // [N]
    float* out_mean_clear,     // [N]
    float* out_min_clear,      // [N]
    uint8_t* out_has_hit       // [N]
) {
    const double res = extent_m / static_cast<double>(G);
    const double inv_res = 1.0 / res;
    const double eps = 1e-4;
    const double hi_lim = extent_m - eps;
    const double inf = std::numeric_limits<double>::infinity();
    const int32_t max_lim = 2 * G + 2;

    for (int32_t i = 0; i < N; ++i) {
        double x0 = std::min(std::max(p0_xy[2 * i], eps), hi_lim);
        double y0 = std::min(std::max(p0_xy[2 * i + 1], eps), hi_lim);
        double x1 = std::min(std::max(p1_xy[2 * i], eps), hi_lim);
        double y1 = std::min(std::max(p1_xy[2 * i + 1], eps), hi_lim);

        double dx = x1 - x0;
        double dy = y1 - y0;
        double dist = std::hypot(dx, dy);

        int32_t ix = std::min(std::max(static_cast<int32_t>(std::floor(x0 * inv_res)), 0), G - 1);
        int32_t iy = std::min(std::max(static_cast<int32_t>(std::floor(y0 * inv_res)), 0), G - 1);
        int32_t tx = std::min(std::max(static_cast<int32_t>(std::floor(x1 * inv_res)), 0), G - 1);
        int32_t ty = std::min(std::max(static_cast<int32_t>(std::floor(y1 * inv_res)), 0), G - 1);

        int32_t step_x = (dx >= 0.0) ? 1 : -1;
        int32_t step_y = (dy >= 0.0) ? 1 : -1;

        double next_bx = (dx >= 0.0) ? (ix + 1) * res : ix * res;
        double next_by = (dy >= 0.0) ? (iy + 1) * res : iy * res;

        double abs_dx = std::abs(dx);
        double abs_dy = std::abs(dy);
        double t_max_x = (abs_dx > 1e-12) ? (next_bx - x0) / dx : inf;
        double t_max_y = (abs_dy > 1e-12) ? (next_by - y0) / dy : inf;
        double t_delta_x = (abs_dx > 1e-12) ? res / abs_dx : inf;
        double t_delta_y = (abs_dy > 1e-12) ? res / abs_dy : inf;

        double l_occ = 0.0;
        double l_unk = 0.0;
        int32_t n_wall = 0;
        double first_hit_t = 1.0;
        double last_exit_t = 0.0;
        double clr_sum = 0.0;
        double clr_min = 1.0;
        bool prev_occ = false;
        bool has_hit = false;

        double t_cur = 0.0;
        if (dist > 1e-6) {
            int32_t max_steps = std::min(std::abs(tx - ix) + std::abs(ty - iy) + 2, max_lim);
            for (int32_t s = 0; s < max_steps; ++s) {
                double t_next = std::min(std::min(t_max_x, t_max_y), 1.0);
                double dt_seg = std::max(0.0, t_next - t_cur);
                double seg_len = dt_seg * dist;

                int32_t cell = ix * G + iy;
                bool c_occ = occ_grid[cell] != 0;
                bool c_unk = unk_grid[cell] != 0;
                double c_clr = static_cast<double>(clear_grid[cell]);

                bool interior = (t_next > 0.03) && (t_cur < 0.97);
                bool c_occ_int = c_occ && interior;

                if (c_occ) l_occ += seg_len;
                if (c_unk) l_unk += seg_len;
                if (c_occ_int && !prev_occ) {
                    n_wall += 1;
                }
                if (c_occ_int && !has_hit) {
                    first_hit_t = t_cur;
                    has_hit = true;
                }
                if (c_occ_int) {
                    last_exit_t = t_next;
                }
                prev_occ = c_occ_int;

                clr_sum += dt_seg * c_clr;
                if (dt_seg > 1e-6 && c_clr < clr_min) {
                    clr_min = c_clr;
                }

                if (t_next >= 1.0 - 1e-12 || (ix == tx && iy == ty)) {
                    break;
                }
                if (t_max_x <= t_max_y) {
                    ix = std::min(std::max(ix + step_x, 0), G - 1);
                    t_max_x += t_delta_x;
                } else {
                    iy = std::min(std::max(iy + step_y, 0), G - 1);
                    t_max_y += t_delta_y;
                }
                t_cur = t_next;
            }
        }

        double safe_dist = std::max(dist, 1e-6);
        out_dist[i] = static_cast<float>(dist);
        out_n_wall[i] = static_cast<float>(n_wall);
        out_l_occ[i] = static_cast<float>(l_occ);
        out_l_unk[i] = static_cast<float>(l_unk);
        out_unk_frac[i] = static_cast<float>(std::min(std::max(l_unk / safe_dist, 0.0), 1.0));
        out_first_hit_frac[i] = static_cast<float>(first_hit_t);
        out_last_exit_frac[i] = static_cast<float>(last_exit_t);
        out_mean_clear[i] = static_cast<float>(std::min(std::max(clr_sum, 0.0), 1.0));
        out_min_clear[i] = static_cast<float>(std::min(std::max(clr_min, 0.0), 1.0));
        out_has_hit[i] = has_hit ? 1 : 0;
    }
}

int32_t astar_grid_c(
    int32_t nx,
    int32_t ny,
    const uint8_t* blocked,     // [nx, ny] row-major
    const float* clearance,     // [nx, ny] row-major (meters)
    int32_t sx,
    int32_t sy,
    int32_t gx,
    int32_t gy,
    int32_t max_out,
    int32_t* out_ix,            // [max_out]
    int32_t* out_iy             // [max_out]
) {
    const int32_t total = nx * ny;
    const int32_t s_id = sx * ny + sy;
    const int32_t g_id = gx * ny + gy;
    if (s_id == g_id) {
        if (max_out >= 1) {
            out_ix[0] = sx;
            out_iy[0] = sy;
            return 1;
        }
        return 0;
    }

    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> g_score(total, inf);
    std::vector<int32_t> came_from(total, -1);
    std::vector<uint8_t> closed(total, 0);

    using PQItem = std::pair<float, int32_t>;
    std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;

    g_score[s_id] = 0.0f;
    pq.push({std::hypot(static_cast<float>(gx - sx), static_cast<float>(gy - sy)), s_id});

    static const int32_t dx_arr[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    static const int32_t dy_arr[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    static const float step_arr[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.41421356f, 1.41421356f, 1.41421356f, 1.41421356f};

    bool found = false;
    while (!pq.empty()) {
        int32_t cur = pq.top().second;
        pq.pop();
        if (closed[cur]) continue;
        closed[cur] = 1;
        if (cur == g_id) {
            found = true;
            break;
        }
        int32_t cx = cur / ny;
        int32_t cy = cur % ny;
        float gc = g_score[cur];

        for (int k = 0; k < 8; ++k) {
            int32_t nxi = cx + dx_arr[k];
            int32_t nyi = cy + dy_arr[k];
            if (nxi < 0 || nxi >= nx || nyi < 0 || nyi >= ny) continue;
            int32_t nxt = nxi * ny + nyi;
            if (blocked[nxt] || closed[nxt]) continue;
            float cl = clearance[nxt];
            float wall_pen = (cl < 0.70f) ? (0.70f - cl) * 2.5f : 0.0f;
            float ng = gc + step_arr[k] + wall_pen;
            if (ng < g_score[nxt]) {
                g_score[nxt] = ng;
                came_from[nxt] = cur;
                float h = std::hypot(static_cast<float>(gx - nxi), static_cast<float>(gy - nyi));
                pq.push({ng + h, nxt});
            }
        }
    }

    if (!found) return 0;

    std::vector<int32_t> rev;
    rev.reserve(256);
    int32_t cur = g_id;
    while (cur >= 0) {
        rev.push_back(cur);
        if (cur == s_id) break;
        cur = came_from[cur];
    }
    int32_t n_pts = static_cast<int32_t>(rev.size());
    if (n_pts > max_out) n_pts = max_out;
    for (int32_t i = 0; i < n_pts; ++i) {
        int32_t nid = rev[rev.size() - 1 - i];
        out_ix[i] = nid / ny;
        out_iy[i] = nid % ny;
    }
    return n_pts;
}

}  // extern "C"
