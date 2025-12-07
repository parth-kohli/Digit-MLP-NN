//
// Created by parth on 28/11/2025.
//

#ifndef MLP_H
#define MLP_H
#include "Dense.h"


struct MLP {
    Dense d1;
    Dense d2;
    Dense d3;
    Dense d4;
    MLP(int input_dim = 784, int h1 = 256, int h2 = 128, int h3 = 64, int out_dim = 10): d1(input_dim, h1), d2(h1, h2), d3 (h2, h3), d4(h3, out_dim){}
    Matrix forward(const Matrix&X) {
        Matrix z1 = d1.forward(X);
        Matrix a1 = relu(z1);
        Matrix z2 = d2.forward(a1);
        Matrix a2 = relu(z2);
        Matrix z3 = d3.forward(a2);
        Matrix a3 = relu(z3);
        Matrix z4 = d4.forward(a3);
        return softmax(z4);
    }
    void backward(const Matrix& probs, const Matrix &labels_onehot) {
        int N = probs.rows;
        Matrix dZ4(probs.rows, probs.cols);
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < probs.cols; j++) {
                dZ4(i, j)= probs(i,j)-labels_onehot(i,j);
            }
        }
        Matrix dA3 = d4.backward(dZ4);
        Matrix rel3 = relu_derivative(d3.last_linear);
        for (int i = 0; i< dA3.data.size(); i++) {
            dA3.data[i]*=rel3.data[i];
        }
        Matrix dA2 = d3.backward(dA3);
        Matrix rel2 = relu_derivative(d2.last_linear);
        for (int i = 0; i< dA2.data.size(); i++) {
            dA2.data[i]*=rel2.data[i];
        }
        Matrix dA1 = d2.backward(dA2);
        Matrix rel1 = relu_derivative(d1.last_linear);
        for (int i = 0; i< dA1.data.size(); i++) {
            dA1.data[i]*=rel1.data[i];
        }
        d1.backward(dA1);
    }
    void sgd_step(double lr) {
        d1.sgd_step(lr);
        d2.sgd_step(lr);
        d3.sgd_step(lr);
        d4.sgd_step(lr);
    }
};
double train_epoch(MLP &model, const Matrix& X, const std::vector<int> &Y, int batch_size, double lr);
double accuracy(MLP &model, const Matrix& X, const std::vector<int> &labels);
#endif //MLP_H
