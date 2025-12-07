//
// Created by parth on 28/11/2025.
//

#include "MLP.h"

#include <algorithm>

double accuracy(MLP &model, const Matrix& X, const std::vector<int> &labels) {
    Matrix probs = model.forward(X);
    int correct= 0;
    for (int i = 0; i<probs.rows; i++) {
        int pred = 0;
        double best = probs(i,0);
        for (int j = 1; j < probs.cols; j++) {
            if (probs(i,j) > best) {
                best = probs(i,j);
                pred = j;
            }
        }
        if (pred == labels[i]) correct++;
    }
    return (double)correct/probs.rows;
}
double train_epoch(MLP &model, const Matrix& X, const std::vector<int> &Y, int batch_size, double lr) {
    int N = X.rows;
    int input_dims = X.cols;
    std::vector<int> idx(N);
    std::iota(idx.begin(), idx.end(), 0);
    std::shuffle(idx.begin(), idx.end(), std::mt19937(123));
    int total_batches = (N + batch_size - 1) / batch_size;
    int batch_index = 0;
    double total_loss = 0.0;
    for (int start = 0; start<N; start+=batch_size) {
        int end = std::min(start+batch_size, N);
        int bsize = end - start;
        Matrix Xb(bsize, input_dims);
        std::vector<int> Yb(bsize);
        for (int i = 0; i<bsize; i++) {
            int k = idx[start+i];
            for (int j = 0; j<input_dims;j++) {
                Xb(i,j)= X(k,j);
            }
            Yb[i]=Y[k];
        }
        Matrix onehot(bsize, 10, 0.0);
        for (int i = 0; i < bsize; i++)
            onehot(i, Yb[i]) = 1.0;

        Matrix probs = model.forward(Xb);

        double loss = cross_entropy_loss(probs, onehot);
        total_loss += loss*bsize;
        model.backward(probs, onehot);
        model.sgd_step(lr);
    }

    return total_loss/N;
}