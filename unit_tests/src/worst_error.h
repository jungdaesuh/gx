#pragma once
// Reduction of the worst error of the unit tests' oracles (review round 4, C3): worst = max(worst, err), except that
// a NaN err wins and is kept, so a NaN anywhere fails the test's EXPECT_LT bound. std::fmax drops a NaN, and
// !(err <= worst) loses it to the next finite err. CPU test: test_worst_error.cpp.
#include <cmath>

inline void keep_worst(double& worst, const double err) { if (std::isnan(err) || err > worst) worst = err; }
