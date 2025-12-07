//
// Created by parth on 28/11/2025.
//

#include "mnist_loader.h"

#include <fstream>

#include "Matrix.h"

int read_int_be(std::ifstream &f) {
    unsigned char bytes[4];
    f.read((char*)bytes, 4);

    return (bytes[0] << 24) |
           (bytes[1] << 16) |
           (bytes[2] <<  8) |
           (bytes[3]);
}
Matrix load_mnist_images(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("Cannot open file: " + path);
    int magic = read_int_be(f);
    if (magic != 2051)
        throw std::runtime_error("Invalid MNIST image file!");

    int num_images = read_int_be(f);
    int rows = read_int_be(f);
    int cols = read_int_be(f);
    Matrix images(num_images, rows * cols);

    for (int i = 0; i < num_images; i++) {
        for (int j = 0; j < rows * cols; j++) {
            unsigned char pixel;
            f.read((char*)&pixel, 1);
            images(i, j) = pixel / 255.0;
        }
    }
    return images;
}
std::vector<int> load_mnist_labels(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("Cannot open file: " + path);

    int magic = read_int_be(f);
    if (magic != 2049)
        throw std::runtime_error("Invalid MNIST label file!");

    int num_labels = read_int_be(f);

    std::vector<int> labels(num_labels);
    for (int i = 0; i < num_labels; i++) {
        unsigned char label;
        f.read((char*)&label, 1);
        labels[i] = (int)label;
    }
    return labels;
}