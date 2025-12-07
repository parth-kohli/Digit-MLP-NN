#include <fstream>
#include <iostream>
#include <random>
#include <valarray>
#include <vector>

#include "Matrix.h"
#include "MLP.h"
#include "mnist_loader.h"
using namespace std;

void save_model(const MLP &model, const std::string& path) {
    std::ofstream f(path, std::ios::binary);

    auto save_matrix = [&](const Matrix &M) {
        int r = M.rows, c = M.cols;
        f.write((char*)&r, sizeof(int));
        f.write((char*)&c, sizeof(int));
        f.write((char*)M.data.data(), sizeof(double) * r * c);
    };

    save_matrix(model.d1.W);
    save_matrix(model.d1.b);
    save_matrix(model.d2.W);
    save_matrix(model.d2.b);
    save_matrix(model.d3.W);
    save_matrix(model.d3.b);
    save_matrix(model.d4.W);
    save_matrix(model.d4.b);
}


int main() {
    std::string train_img_path = "train-images.idx3-ubyte";
    std::string train_lbl_path = "train-labels.idx1-ubyte";
    std::string test_img_path  = "t10k-images.idx3-ubyte";
    std::string test_lbl_path  = "t10k-labels.idx1-ubyte";
    Matrix trainX = load_mnist_images(train_img_path);
    std::vector<int> trainY = load_mnist_labels(train_lbl_path);
    Matrix testX = load_mnist_images(test_img_path);
    std::vector<int> testY = load_mnist_labels(test_lbl_path);
    std::cout << "Loaded training samples: " << trainX.rows << "\n";
    std::cout << "Loaded test samples: " << testX.rows << "\n";
    int val_size = 5000;
    int train_size = trainX.rows - val_size;
    Matrix valX(val_size, trainX.cols);
    std::vector<int> valY(val_size);
    Matrix realTrainX(train_size, trainX.cols);
    std::vector<int> realTrainY(train_size);
    for (int i =0; i<trainX.rows; i++) {
        if (i<val_size) {
            for (int j =0; j<trainX.cols; j++) {

                valX(i,j)= trainX(i,j);
            }

            valY[i] = trainY[i];


        }
        else {
            int k = i - val_size;
            for (int j = 0; j < trainX.cols; j++)
                realTrainX(k, j) = trainX(i, j);
            realTrainY[k] = trainY[i];
        }
    }
    MLP model(784, 256,128, 64,10);
    int epochs = 10;
    int batch_size = 64;
    double lr=0.01;


    for (int e = 1; e<=epochs; e++) {
        double loss = train_epoch(model, realTrainX, realTrainY, batch_size, lr);

        double val_acc = accuracy(model, valX, valY);
        std::cout << "Epoch " << e
                  << " | loss = " << loss
                  << " | val_acc = " << val_acc << "\n";
    }
    save_model(model, "mlp_model.bin");
    double test_acc = accuracy(model, testX, testY);
    std::cout << "Test Accuracy = " << test_acc << "\n";
    return 0;

}


// TIP See CLion help at <a
// href="https://www.jetbrains.com/help/clion/">jetbrains.com/help/clion/</a>.
//  Also, you can try interactive lessons for CLion by selecting
//  'Help | Learn IDE Features' from the main menu.