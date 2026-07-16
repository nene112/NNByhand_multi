cmake_minimum_required(VERSION 3.10)

project(NNByhand
        VERSION 0.1.0
        LANGUAGES CXX
        DESCRIPTION "Handwritten neural-network playground")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(NNByhand main.cpp)
add_executable(SaveLoadTest test_save_load.cpp)
add_executable(VerifyMultiIO verify_multiio.cpp)
