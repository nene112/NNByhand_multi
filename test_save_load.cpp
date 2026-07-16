#include "NN_Flexible.hpp"
#include <iostream>
#include <vector>

using namespace std;

int main() {
    cout << "=== Testing Model Save & Load Functionality ===" << endl;
    
    // 1. 训练一个简单的XOR模型
    cout << "\n1. Training XOR model..." << endl;
    vector<vector<double>> data = {
        {0, 0}, {0, 1}, {1, 0}, {1, 1}
    };
    vector<double> labels = {0, 1, 1, 0};
    
    FlexibleNN nn1({2, 4, 1}, 3000, 0.5);
    nn1.print_architecture();
    nn1.train(data, labels, false);
    
    cout << "\nOriginal model predictions:" << endl;
    for (size_t i = 0; i < data.size(); ++i) {
        double pred = nn1.predict_single(data[i]);
        cout << "  (" << data[i][0] << ", " << data[i][1] << ") -> " 
             << pred << " (expected: " << labels[i] << ")" << endl;
    }
    
    // 2. 保存模型
    cout << "\n2. Saving model to 'xor_model.txt'..." << endl;
    if (!nn1.save_model("xor_model.txt")) {
        cout << "ERROR: Failed to save model!" << endl;
        return 1;
    }
    
    // 3. 创建新模型并加载
    cout << "\n3. Loading model into new object..." << endl;
    FlexibleNN nn2({2, 2, 1}, 1, 0.1);  // 不同的架构
    if (!nn2.load_model("xor_model.txt")) {
        cout << "ERROR: Failed to load model!" << endl;
        return 1;
    }
    
    // 4. 验证加载的模型
    cout << "\n4. Verifying loaded model predictions:" << endl;
    bool all_match = true;
    double max_diff = 0.0;
    
    for (size_t i = 0; i < data.size(); ++i) {
        double pred1 = nn1.predict_single(data[i]);
        double pred2 = nn2.predict_single(data[i]);
        double diff = abs(pred1 - pred2);
        max_diff = max(max_diff, diff);
        
        cout << "  (" << data[i][0] << ", " << data[i][1] << ")" << endl;
        cout << "    Original: " << pred1 << endl;
        cout << "    Loaded:   " << pred2 << endl;
        cout << "    Diff:     " << diff << endl;
        
        if (diff > 1e-10) {
            all_match = false;
        }
    }
    
    cout << "\n=== Verification Result ===" << endl;
    cout << "Maximum difference: " << max_diff << endl;
    if (max_diff < 1e-10) {
        cout << "? SUCCESS: Models are identical!" << endl;
    } else if (max_diff < 1e-6) {
        cout << "? SUCCESS: Models are effectively identical (small rounding errors)" << endl;
    } else {
        cout << "? WARNING: Significant difference detected!" << endl;
    }
    
    return 0;
}
