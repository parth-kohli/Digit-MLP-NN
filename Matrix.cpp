//
// Created by parth on 28/11/2025.
//

#include "Matrix.h"

#include <iostream>
#include <valarray>
#include <stdexcept>
using namespace std;
Matrix transpose(const Matrix &A) {
    Matrix B(A.cols, A.rows);
    for (int i = 0; i < A.rows; i++) {
        for (int j = 0; j < A.cols; j++) {

            B(j,i)= A(i,j);
        }
    }
    return B;
}
Matrix matmul(const Matrix&A, const Matrix&B){
    if (A.cols != B.rows) throw std::runtime_error("matmul dimension mismatch");
    Matrix C(A.rows, B.cols);
    for (int i = 0; i < A.rows; i++) {
        for (int k = 0; k < A.cols; k++) {
            for (int j = 0; j<B.cols; j++) {
                C(i,j)+= A(i,k)*B(k,j);
            }
        }
    }
    return C;
}
Matrix matadd_rowwise(const Matrix &A, const Matrix &B) {
    if (A.cols != B.cols || B.rows!=1) {
        std::cerr << "A = (" << A.rows << ", " << A.cols << ")\n";
        std::cerr << "row = (" << B.rows << ", " << B.cols << ")\n";
        throw std::runtime_error("matadd_rowwise dimension mismatch");
    }
    Matrix C(A.rows, A.cols);
    for (int i = 0; i < A.rows; i++) {
        for (int j = 0; j< A.cols;j++) {
            C(i,j)=A(i,j)+B(0,j);
        }
    }
    return C;
}
Matrix relu(const Matrix&A) {
    Matrix Y(A.rows, A.cols);
    for (int i = 0; i < A.rows*A.cols; i++) {
        Y.data[i] = std::max(0.0, A.data[i]);
    }
    return Y;
}
Matrix relu_derivative(const Matrix&A) {
    Matrix Y(A.rows, A.cols);
    for (int i = 0; i < A.rows*A.cols; i++) {
        Y.data[i]= (A.data[i]>0.0)?1.0:0.0;
    }
    return Y;
}
Matrix softmax(const Matrix &A) {
    Matrix Y(A.rows, A.cols);
    for (int i =0; i < A.rows; i++) {
        double maxVal = -1e300;
        for (int j = 0; j < A.cols; j++) {
            if (A(i, j)>maxVal) maxVal=A(i,j);
            double sumExp = 0.0;
            for (int j = 0; j < A.cols; j++) {
                Y(i,j)= std::exp(A(i,j)-maxVal);
                sumExp+=Y(i,j);
            }
            for (int j= 0; j <A.cols; j++) {
                Y(i,j)/=sumExp;
            }
        }
    }
    return Y;
}
double cross_entropy_loss(const Matrix &prob, const Matrix &labels_onehot ) {
    double loss= 0.0;
    int N = prob.rows;
    int C = prob.cols;

    for (int i = 0; i< N; i++) {
        for (int j = 0; j < C; j++) {
            if (labels_onehot(i,j)==1.0) {
                double p = max(1e-15, prob(i,j));
                loss+=-log(p);
            }
        }
    }
    return loss/N;
}
void print_progress(int current, int total) {
    float progress = (float)current / total;
    int barWidth = 40;  // length of the bar

    std::cout << "\r[";
    int pos = barWidth * progress;

    for (int i = 0; i < barWidth; i++) {
        if (i < pos) std::cout << "=";
        else if (i == pos) std::cout << ">";
        else std::cout << " ";
    }

    std::cout << "] " << int(progress * 100.0) << "%";
    std::cout.flush();
}
