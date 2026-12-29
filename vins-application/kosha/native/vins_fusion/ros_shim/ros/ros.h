// Stand-in for <ros/ros.h>, for building the VINS-Fusion estimator without
// ROS: logging macros, assertions and ros::Time. Nothing else of ROS is used
// by the files that kosha_vins_fusion compiles.
#pragma once

#include "ros/assert.h"
#include "ros/console.h"
#include "ros/time.h"
