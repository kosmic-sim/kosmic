# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Kosmic Collaboration
# Author: Amir H. Ebrahimnejad (MSc. SBU)
cmake_minimum_required(VERSION 3.22)
project(Kosmic VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(KOSMIC_SHARED_LIB "Enable shared libraries." ON)
option(KOSMIC_TESTS "Enable running the tests after compilation." ON)

# main source code directory
add_subdirectory(src)

# Compiling and running tests.
if(KOSMIC_TESTS)
  add_subdirectory(tests)
endif()
