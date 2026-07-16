#include "NN_Flexible.hpp"

#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    std::vector<std::vector<double>> data = {
        {0.0, 0.0},
        {0.0, 1.0},
        {1.0, 0.0},
        {1.0, 1.0},
        {0.25, 0.75},
        {0.75, 0.25},
    };

    std::vector<std::vector<double>> labels;
    labels.reserve(data.size());
    for (const auto& xy : data) {
        double x = xy[0];
        double y = xy[1];
        labels.push_back({
            0.20 + 0.35 * x + 0.15 * y,
            0.30 + 0.25 * x * y + 0.20 * x
        });
    }

    FlexibleNN initial({2, 3, 2}, 25, 0.2);
    if (!initial.save_model("verify_multiio_initial.txt")) {
        return 1;
    }

    FlexibleNN nn({2, 3, 2}, 25, 0.2);
    if (!nn.load_model("verify_multiio_initial.txt")) {
        return 1;
    }

    double initial_loss = 0.0;
    for (size_t i = 0; i < data.size(); ++i) {
        initial_loss += nn.getMSEloss(nn.predict(data[i]), labels[i]);
    }
    initial_loss /= data.size();

    nn.train(data, labels, false);

    double final_loss = 0.0;
    for (size_t i = 0; i < data.size(); ++i) {
        final_loss += nn.getMSEloss(nn.predict(data[i]), labels[i]);
    }
    final_loss /= data.size();

    if (!nn.save_model("verify_multiio_cpp_final.txt")) {
        return 1;
    }

    std::cout << std::setprecision(15);
    std::cout << "CXX_INITIAL_LOSS " << initial_loss << "\n";
    std::cout << "CXX_FINAL_LOSS " << final_loss << "\n";

    for (size_t i = 0; i < data.size(); ++i) {
        std::vector<double> pred = nn.predict(data[i]);
        std::cout << "CXX_PRED " << i << " " << pred[0] << " " << pred[1] << "\n";
    }

    return 0;
}
