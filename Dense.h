//
// Created by parth on 28/11/2025.
//

#ifndef DENSE_H
#define DENSE_H

#include <iostream>
#include <random>

#include "Matrix.h"
struct Dense {
    int in_dim;
    int out_dim;
    Matrix W;
    Matrix b;
    Matrix dW;
    Matrix db;
    Matrix last_input;
    Matrix last_linear;
    Dense(int in_d, int out_d)
    : in_dim(in_d),
      out_dim(out_d),
      W(in_d, out_d),
      b(1, out_d){
        std::mt19937 rng(123);
        // In Dense.h constructor
        // Standard Deviation = sqrt(2.0 / input_dimension)
        std::normal_distribution<double> dist(0.0, std::sqrt(2.0 / in_d));
        for (double &w: W.data) w = dist(rng);
    }
    Matrix forward(const Matrix&A) {
        last_input = A;
        Matrix Z = matmul(A,W);
        Z = matadd_rowwise(Z,b);
        last_linear  =Z;
        return Z;
    }
    Matrix backward(const Matrix &dZ) {

        int N = dZ.rows;
        Matrix Xt = transpose(last_input);
        dW= matmul(Xt,dZ);
        for (double &v: dW.data) v/=(double)N;
        db = Matrix(1,out_dim,0.0);
        for (int i = 0; i < out_dim; i++) {
            double sum = 0.0;
            for (int j = 0; j <N; j++) {
                sum+=dZ(j , i );
            }
            db(0,i)=sum/N;
        }
        Matrix Wt = transpose(W);
        Matrix dX = matmul(dZ, Wt);
        return dX;
    }
    void sgd_step(double lr) {
        for (int i = 0; i< W.data.size(); i++) {
            W.data[i]-=lr*dW.data[i];
        }
        for (int j = 0; j< b.data.size(); j++) {
            b.data[j]-=lr*db.data[j];
        }
    }
};




#endif //DENSE_H
