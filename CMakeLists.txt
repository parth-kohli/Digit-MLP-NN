cmake_minimum_required(VERSION 3.30)
project(NN)

set(CMAKE_CXX_STANDARD 20)

add_executable(NN main.cpp
        Matrix.cpp
        Matrix.h
        Dense.cpp
        Dense.h
        MLP.cpp
        MLP.h
        mnist_loader.cpp
        mnist_loader.h
)
