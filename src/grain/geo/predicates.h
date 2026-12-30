#pragma once

#include "grain/geo/project.h"

namespace grain::geo {

int orientation(const Point2& a, const Point2& b, const Point2& c);
int in_circle(const Point2& a, const Point2& b, const Point2& c, const Point2& d);

}
