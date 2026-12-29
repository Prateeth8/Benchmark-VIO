/**
* This file is part of the Kosha additions to R-VIO (see kosha/README.md).
*
* R-VIO is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* The core of R-VIO (propagation, update, state management) does not need
* ROS. With RVIO_WITH_ROS defined the original ROS interfaces are compiled;
* without it the logging macros below stand in for the ROS ones, so that the
* same sources build on a machine without ROS.
*/

#ifndef RVIO_ROS_COMPAT_H
#define RVIO_ROS_COMPAT_H

#ifdef RVIO_WITH_ROS

#include <ros/ros.h>

#else

#include <cstdio>

#define ROS_DEBUG(...) do {} while (0)
#define ROS_INFO(...) do {} while (0)
#define ROS_ERROR(...) do { std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)

#endif

#endif
