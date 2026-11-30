// compositor_geometry.hpp place() for each line of stdin
//   "width height crop_x crop_y crop_w crop_h box_x box_y box_w box_h fit align_x align_y"
// printed as "crop_x crop_y crop_w crop_h dst_x dst_y dst_w dst_h", or "none". Pins the Python
// mirror an inline scene is placed with (pyplumber/mixer/scene_refs.py place, run by
// tests/mixer/test_scene_refs.py).
#include "mixer/primitives/compositor_geometry.hpp"
#include <iostream>

int main() {
    int w, h, ax, ay, fit;
    avp::mixer::Rect crop, box;
    while (std::cin >> w >> h >> crop.x >> crop.y >> crop.w >> crop.h >> box.x >> box.y >> box.w >> box.h >> fit >> ax >> ay) {
        const auto p = avp::mixer::place(w, h, crop, box, fit != 0, ax, ay);
        if (!p) {
            std::cout << "none\n";
            continue;
        }
        const auto &s = p->source, &d = p->destination;
        std::cout << s.x << ' ' << s.y << ' ' << s.w << ' ' << s.h << ' ' << d.x << ' ' << d.y << ' ' << d.w << ' ' << d.h << '\n';
    }
    return 0;
}
