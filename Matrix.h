//
// Created by parth on 28/11/2025.
//

#ifndef MATRIX_H
#define MATRIX_H
#include <vector>


struct Matrix {
    int rows;
    int cols;
    std::pmr::vector<double> data;
    Matrix(): rows(0), cols(0){}
    Matrix(int r, int c, double value  = 0.0) : rows(r), cols(c), data(r*c,value){}
    inline double& operator()(int r, int c) {
        return data[r*cols+c];
    }
    inline double operator()(int r, int c) const{
        return data[r * cols + c];
    }
};
void print_progress(int current, int total);
Matrix transpose(const Matrix &A);
Matrix matmul(const Matrix&A, const Matrix&B);
Matrix matadd_rowwise(const Matrix &A, const Matrix &B);
Matrix relu(const Matrix&A);
Matrix relu_derivative(const Matrix&A);
Matrix softmax(const Matrix &A);
double cross_entropy_loss(const Matrix &prob, const Matrix &labels_onehot );
#endif //MATRIX_H
