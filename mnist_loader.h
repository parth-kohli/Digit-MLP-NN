//
// Created by parth on 28/11/2025.
//

#ifndef MNIST_LOADER_H
#define MNIST_LOADER_H
#include <string>

#include "Matrix.h"

Matrix load_mnist_images(const std::string &path);
std::vector<int> load_mnist_labels(const std::string &path) ;




#endif //MNIST_LOADER_H
