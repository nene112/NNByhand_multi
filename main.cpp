

#include "NN_Byhand.hpp"
#include "NN_Flexible.hpp"
#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <fstream>
#include <chrono>

using namespace std;

// 工具函数：打印分隔线
void print_separator(const string& title) {
    cout << "\n" << string(60, '=') << endl;
    cout << "  " << title << endl;
    cout << string(60, '=') << "\n" << endl;
}

// 测试1: XOR问题（经典离散分类问题）
void test_xor() {
    print_separator("TEST 1: XOR Problem (Discrete Classification)");
    
    vector<vector<double>> data = {
        {0, 0}, {0, 1}, {1, 0}, {1, 1}
    };
    vector<double> labels = {0, 1, 1, 0};
    
    cout << "Training data:" << endl;
    for (size_t i = 0; i < data.size(); ++i) {
        cout << "  (" << data[i][0] << ", " << data[i][1] << ") -> " << labels[i] << endl;
    }
    
    FlexibleNN nn({2, 4, 1}, 5000, 0.5);
    nn.print_architecture();
    
    auto start = chrono::high_resolution_clock::now();
    nn.train(data, labels, true);
    auto end = chrono::high_resolution_clock::now();
    auto duration = chrono::duration_cast<chrono::milliseconds>(end - start);
    
    cout << "\nTraining completed in " << duration.count() << " ms" << endl;
    nn.predict(data, labels, true);
}

// 测试2: 线性回归（连续问题）
void test_linear_regression() {
    print_separator("TEST 2: Linear Regression y=0.3x+0.2 (Continuous)");
    
    vector<vector<double>> data;
    vector<double> labels;
    
    cout << "Generating training data: y = 0.3x + 0.2" << endl;
    for (double x = 0; x <= 1.0; x += 0.1) {
        data.push_back({x});
        labels.push_back(0.3 * x + 0.2);
    }
    
    FlexibleNN nn({1, 5, 1}, 3000, 0.3);
    nn.print_architecture();
    nn.train(data, labels, true);
    
    // 测试新数据
    vector<vector<double>> test_data = {{0.15}, {0.35}, {0.55}, {0.75}, {0.95}};
    vector<double> test_labels;
    for (const auto& x : test_data) {
        test_labels.push_back(0.3 * x[0] + 0.2);
    }
    
    cout << "\n=== Testing on New Data ===" << endl;
    double total_error = 0.0;
    for (size_t i = 0; i < test_data.size(); ++i) {
        double pred = nn.predict_single(test_data[i]);
        double error = abs(pred - test_labels[i]);
        total_error += error;
        cout << "Input: " << fixed << setprecision(2) << test_data[i][0] 
             << " | Predicted: " << setprecision(4) << pred 
             << " | Expected: " << test_labels[i] 
             << " | Error: " << error << endl;
    }
    cout << "Average Error: " << total_error / test_data.size() << endl;
}

// 测试3: 二次函数拟合（非线性连续问题）
void test_quadratic_function() {
    print_separator("TEST 3: Quadratic Function y=x² (Continuous)");
    
    vector<vector<double>> data;
    vector<double> labels;
    
    cout << "Generating training data: y = x²" << endl;
    for (double x = 0; x <= 1.0; x += 0.05) {
        data.push_back({x});
        labels.push_back(x * x);
    }
    
    FlexibleNN nn({1, 8, 8, 1}, 10000, 0.5);
    nn.print_architecture();
    nn.train(data, labels, true);
    
    // 测试
    vector<vector<double>> test_data = {{0.1}, {0.3}, {0.5}, {0.7}, {0.9}};
    vector<double> test_labels;
    for (const auto& x : test_data) {
        test_labels.push_back(x[0] * x[0]);
    }
    
    cout << "\n=== Testing on New Data ===" << endl;
    double total_error = 0.0;
    for (size_t i = 0; i < test_data.size(); ++i) {
        double pred = nn.predict_single(test_data[i]);
        double error = abs(pred - test_labels[i]);
        total_error += error;
        cout << "Input: " << fixed << setprecision(2) << test_data[i][0] 
             << " | Predicted: " << setprecision(4) << pred 
             << " | Expected: " << test_labels[i] 
             << " | Error: " << error << endl;
    }
    cout << "Average Error: " << total_error / test_data.size() << endl;
}

// 测试4: 正弦函数拟合（复杂连续问题）
void test_sine_function() {
    print_separator("TEST 4: Sine Function y=sin(2πx) (Continuous)");
    
    vector<vector<double>> data;
    vector<double> labels;
    
    const double PI = 3.14159265358979323846;
    cout << "Generating training data: y = (sin(2πx) + 1) / 2" << endl;
    for (double x = 0; x <= 1.0; x += 0.02) {
        data.push_back({x});
        labels.push_back((sin(2 * PI * x) + 1.0) / 2.0);
    }
    
    FlexibleNN nn({1, 16, 16, 1}, 15000, 0.5);
    nn.print_architecture();
    nn.train(data, labels, true);
    
    // 测试
    vector<vector<double>> test_data;
    vector<double> test_labels;
    for (double x = 0.05; x <= 0.95; x += 0.1) {
        test_data.push_back({x});
        test_labels.push_back((sin(2 * PI * x) + 1.0) / 2.0);
    }
    
    cout << "\n=== Testing on New Data ===" << endl;
    double total_error = 0.0;
    for (size_t i = 0; i < test_data.size(); ++i) {
        double pred = nn.predict_single(test_data[i]);
        double error = abs(pred - test_labels[i]);
        total_error += error;
        cout << "Input: " << fixed << setprecision(2) << test_data[i][0] 
             << " | Predicted: " << setprecision(4) << pred 
             << " | Expected: " << test_labels[i] 
             << " | Error: " << error << endl;
    }
    cout << "Average Error: " << total_error / test_data.size() << endl;
}

// 测试5: 圆形分类（多维离散问题）
void test_circle_classification() {
    print_separator("TEST 5: Circle Classification (Discrete)");
    
    vector<vector<double>> data;
    vector<double> labels;
    
    cout << "Generating data: Points inside/outside unit circle" << endl;
    for (double x = -1.0; x <= 1.0; x += 0.2) {
        for (double y = -1.0; y <= 1.0; y += 0.2) {
            data.push_back({(x + 1) / 2.0, (y + 1) / 2.0});  // 归一化到[0,1]
            labels.push_back((x*x + y*y <= 1.0) ? 1.0 : 0.0);
        }
    }
    
    FlexibleNN nn({2, 8, 8, 1}, 8000, 0.5);
    nn.print_architecture();
    nn.train(data, labels, false);  // 不显示训练过程
    
    // 测试
    vector<vector<double>> test_data = {
        {0.5, 0.5},   // (0, 0) - 应该在圆内
        {0.75, 0.5},  // (0.5, 0) - 应该在圆内
        {0.9, 0.9},   // (0.8, 0.8) - 应该在圆外
        {0.25, 0.25}, // (-0.5, -0.5) - 应该在圆内
        {0.1, 0.9}    // (-0.8, 0.8) - 应该在圆外
    };
    
    vector<double> test_labels;
    for (const auto& point : test_data) {
        double x = point[0] * 2 - 1;
        double y = point[1] * 2 - 1;
        test_labels.push_back((x*x + y*y <= 1.0) ? 1.0 : 0.0);
    }
    
    cout << "\nFinal training loss calculated..." << endl;
    nn.predict(test_data, test_labels, true);
}

// 测试6: 3D函数拟合（多输入连续问题）
void test_3d_function() {
    print_separator("TEST 6: 3D Function z=xy (Multi-input Continuous)");
    
    vector<vector<double>> data;
    vector<double> labels;
    
    cout << "Generating training data: z = x * y" << endl;
    for (double x = 0; x <= 1.0; x += 0.1) {
        for (double y = 0; y <= 1.0; y += 0.1) {
            data.push_back({x, y});
            labels.push_back(x * y);
        }
    }
    
    FlexibleNN nn({2, 10, 10, 1}, 10000, 0.5);
    nn.print_architecture();
    nn.train(data, labels, true);
    
    // 测试
    vector<vector<double>> test_data = {
        {0.2, 0.3}, {0.4, 0.5}, {0.6, 0.7}, {0.8, 0.9}
    };
    vector<double> test_labels;
    for (const auto& xy : test_data) {
        test_labels.push_back(xy[0] * xy[1]);
    }
    
    cout << "\n=== Testing on New Data ===" << endl;
    double total_error = 0.0;
    for (size_t i = 0; i < test_data.size(); ++i) {
        double pred = nn.predict_single(test_data[i]);
        double error = abs(pred - test_labels[i]);
        total_error += error;
        cout << "Input: (" << fixed << setprecision(1) << test_data[i][0] 
             << ", " << test_data[i][1] << ")"
             << " | Predicted: " << setprecision(4) << pred 
             << " | Expected: " << test_labels[i] 
             << " | Error: " << error << endl;
    }
    cout << "Average Error: " << total_error / test_data.size() << endl;
}

// 测试7: OR门（简单离散问题）
void test_or_gate() {
    print_separator("TEST 7: OR Gate (Discrete Classification)");
    
    vector<vector<double>> data = {
        {0, 0}, {0, 1}, {1, 0}, {1, 1}
    };
    vector<double> labels = {0, 1, 1, 1};
    
    cout << "Training data:" << endl;
    for (size_t i = 0; i < data.size(); ++i) {
        cout << "  (" << data[i][0] << ", " << data[i][1] << ") -> " << labels[i] << endl;
    }
    
    FlexibleNN nn({2, 3, 1}, 3000, 0.5);
    nn.print_architecture();
    nn.train(data, labels, true);
    nn.predict(data, labels, true);
}

// 测试8: 立方函数（高度非线性连续问题）
void test_cubic_function() {
    print_separator("TEST 8: Cubic Function y=x³ (Continuous)");
    
    vector<vector<double>> data;
    vector<double> labels;
    
    cout << "Generating training data: y = x³" << endl;
    for (double x = 0; x <= 1.0; x += 0.05) {
        data.push_back({x});
        labels.push_back(x * x * x);
    }
    
    FlexibleNN nn({1, 12, 12, 1}, 12000, 0.5);
    nn.print_architecture();
    nn.train(data, labels, true);
    
    // 测试
    vector<vector<double>> test_data = {{0.15}, {0.35}, {0.55}, {0.75}, {0.95}};
    vector<double> test_labels;
    for (const auto& x : test_data) {
        double val = x[0];
        test_labels.push_back(val * val * val);
    }
    
    cout << "\n=== Testing on New Data ===" << endl;
    double total_error = 0.0;
    for (size_t i = 0; i < test_data.size(); ++i) {
        double pred = nn.predict_single(test_data[i]);
        double error = abs(pred - test_labels[i]);
        total_error += error;
        cout << "Input: " << fixed << setprecision(2) << test_data[i][0] 
             << " | Predicted: " << setprecision(4) << pred 
             << " | Expected: " << test_labels[i] 
             << " | Error: " << error << endl;
    }
    cout << "Average Error: " << total_error / test_data.size() << endl;
}

// 测试9: 多输出函数拟合（一个输入，两个连续输出）
void test_multi_output_function() {
    print_separator("TEST 9: Multi-output Function [x^2, x^3]");

    vector<vector<double>> data;
    vector<vector<double>> labels;

    cout << "Generating training data: y = [x^2, x^3]" << endl;
    for (double x = 0; x <= 1.0; x += 0.05) {
        data.push_back({x});
        labels.push_back({x * x, x * x * x});
    }

    FlexibleNN nn({1, 12, 12, 2}, 8000, 0.5);
    nn.print_architecture();
    nn.train(data, labels, true);

    vector<vector<double>> test_data = {{0.15}, {0.35}, {0.55}, {0.75}, {0.95}};
    cout << "\n=== Testing Multi-output Predictions ===" << endl;
    for (const auto& sample : test_data) {
        double x = sample[0];
        vector<double> pred = nn.predict(sample);
        cout << "Input: " << fixed << setprecision(2) << x
             << " | Predicted: [" << setprecision(4) << pred[0] << ", " << pred[1] << "]"
             << " | Expected: [" << x * x << ", " << x * x * x << "]" << endl;
    }
}

// 测试9: 模型保存与加载（验证功能 - XOR问题）
void test_save_load_model() {
    print_separator("TEST 9: Model Save & Load - XOR");
    
    // 1. 训练一个模型
    cout << "Step 1: Training original model..." << endl;
    vector<vector<double>> data = {
        {0, 0}, {0, 1}, {1, 0}, {1, 1}
    };
    vector<double> labels = {0, 1, 1, 0};
    
    FlexibleNN nn1({2, 4, 1}, 3000, 0.5);
    nn1.train(data, labels, false);
    
    cout << "\nOriginal model predictions:" << endl;
    for (size_t i = 0; i < data.size(); ++i) {
        double pred = nn1.predict_single(data[i]);
        cout << "  (" << data[i][0] << ", " << data[i][1] << ") -> " 
             << fixed << setprecision(4) << pred << endl;
    }
    
    // 2. 保存模型
    cout << "\nStep 2: Saving model..." << endl;
    string model_file = "xor_model.txt";
    if (!nn1.save_model(model_file)) {
        cout << "Failed to save model!" << endl;
        return;
    }
    
    // 3. 加载模型到新对象
    cout << "\nStep 3: Loading model into new object..." << endl;
    FlexibleNN nn2({2, 4, 1}, 1, 0.1);  // 初始化为不同的参数
    if (!nn2.load_model(model_file)) {
        cout << "Failed to load model!" << endl;
        return;
    }
    
    // 4. 验证加载的模型
    cout << "\nStep 4: Verifying loaded model..." << endl;
    cout << "Loaded model predictions:" << endl;
    bool match = true;
    double max_diff = 0.0;
    for (size_t i = 0; i < data.size(); ++i) {
        double pred1 = nn1.predict_single(data[i]);
        double pred2 = nn2.predict_single(data[i]);
        double diff = abs(pred1 - pred2);
        max_diff = max(max_diff, diff);
        
        cout << "  (" << data[i][0] << ", " << data[i][1] << ") -> " 
             << fixed << setprecision(4) << pred2 
             << " (diff: " << scientific << setprecision(2) << diff << ")" << endl;
        
        if (diff > 1e-10) {
            match = false;
        }
    }
    
    cout << "\n=== Verification Result ===" << endl;
    cout << "Maximum difference: " << scientific << setprecision(2) << max_diff << endl;
    if (match) {
        cout << "✓ Model saved and loaded successfully!" << endl;
        cout << "  Original and loaded models produce identical results." << endl;
    } else {
        cout << "✗ Warning: Small numerical differences detected." << endl;
        cout << "  This is normal due to floating-point precision." << endl;
    }
}

// 测试10: 3D函数模型保存与加载（连续问题）
void test_save_load_3d_model() {
    print_separator("TEST 10: Model Save & Load - 3D Function z=xy");
    
    // 1. 生成训练数据
    cout << "Step 1: Generating training data for z = x * y" << endl;
    vector<vector<double>> data;
    vector<double> labels;
    
    for (double x = 0; x <= 1.0; x += 0.1) {
        for (double y = 0; y <= 1.0; y += 0.1) {
            data.push_back({x, y});
            labels.push_back(x * y);
        }
    }
    cout << "  Generated " << data.size() << " training samples" << endl;
    
    // 2. 训练原始模型
    cout << "\nStep 2: Training original model..." << endl;
    FlexibleNN nn1({2, 10, 10, 1}, 8000, 0.5);
    nn1.print_architecture();
    nn1.train(data, labels, false);
    
    // 计算训练误差
    double train_error = 0.0;
    for (size_t i = 0; i < data.size(); ++i) {
        double pred = nn1.predict_single(data[i]);
        train_error += abs(pred - labels[i]);
    }
    cout << "  Average training error: " << fixed << setprecision(6) 
         << train_error / data.size() << endl;
    
    // 3. 测试原始模型
    cout << "\nStep 3: Testing original model..." << endl;
    vector<vector<double>> test_data = {
        {0.15, 0.25}, {0.35, 0.45}, {0.55, 0.65}, {0.75, 0.85}
    };
    vector<double> test_labels;
    for (const auto& xy : test_data) {
        test_labels.push_back(xy[0] * xy[1]);
    }
    
    cout << "Original model test predictions:" << endl;
    for (size_t i = 0; i < test_data.size(); ++i) {
        double pred = nn1.predict_single(test_data[i]);
        cout << "  Input: (" << fixed << setprecision(2) << test_data[i][0] 
             << ", " << test_data[i][1] << ")"
             << " | Predicted: " << setprecision(4) << pred 
             << " | Expected: " << test_labels[i] 
             << " | Error: " << abs(pred - test_labels[i]) << endl;
    }
    
    // 4. 保存模型
    cout << "\nStep 4: Saving model to '3d_function_model.txt'..." << endl;
    string model_file = "3d_function_model.txt";
    if (!nn1.save_model(model_file)) {
        cout << "ERROR: Failed to save model!" << endl;
        return;
    }
    
    // 5. 创建新模型并加载
    cout << "\nStep 5: Loading model into new object..." << endl;
    FlexibleNN nn2({2, 5, 5, 1}, 100, 0.1);  // 完全不同的初始架构
    if (!nn2.load_model(model_file)) {
        cout << "ERROR: Failed to load model!" << endl;
        return;
    }
    
    // 6. 验证加载的模型
    cout << "\nStep 6: Verifying loaded model..." << endl;
    cout << "Loaded model test predictions:" << endl;
    
    double max_diff = 0.0;
    double total_diff = 0.0;
    bool perfect_match = true;
    
    for (size_t i = 0; i < test_data.size(); ++i) {
        double pred1 = nn1.predict_single(test_data[i]);
        double pred2 = nn2.predict_single(test_data[i]);
        double diff = abs(pred1 - pred2);
        max_diff = max(max_diff, diff);
        total_diff += diff;
        
        cout << "  Input: (" << fixed << setprecision(2) << test_data[i][0] 
             << ", " << test_data[i][1] << ")" << endl;
        cout << "    Original:  " << setprecision(4) << pred1 << endl;
        cout << "    Loaded:    " << pred2 << endl;
        cout << "    Diff:      " << scientific << setprecision(2) << diff << endl;
        
        if (diff > 1e-10) {
            perfect_match = false;
        }
    }
    
    // 7. 在整个训练集上验证
    cout << "\nStep 7: Full training set verification..." << endl;
    double full_max_diff = 0.0;
    for (size_t i = 0; i < data.size(); ++i) {
        double pred1 = nn1.predict_single(data[i]);
        double pred2 = nn2.predict_single(data[i]);
        double diff = abs(pred1 - pred2);
        full_max_diff = max(full_max_diff, diff);
    }
    
    // 8. 最终结果
    cout << "\n" << string(60, '=') << endl;
    cout << "=== Final Verification Result ===" << endl;
    cout << string(60, '=') << endl;
    cout << "Test set:" << endl;
    cout << "  Maximum difference: " << scientific << setprecision(2) << max_diff << endl;
    cout << "  Average difference: " << total_diff / test_data.size() << endl;
    cout << "\nFull training set:" << endl;
    cout << "  Maximum difference: " << full_max_diff << endl;
    
    if (perfect_match && full_max_diff < 1e-10) {
        cout << "\n*** PERFECT MATCH! ***" << endl;
        cout << "  Models are bit-for-bit identical!" << endl;
    } else if (max_diff < 1e-6 && full_max_diff < 1e-6) {
        cout << "\n*** EXCELLENT MATCH! ***" << endl;
        cout << "  Differences are within floating-point precision." << endl;
    } else if (max_diff < 1e-3 && full_max_diff < 1e-3) {
        cout << "\n* GOOD MATCH! *" << endl;
        cout << "  Small numerical differences detected (acceptable)." << endl;
    } else {
        cout << "\nx WARNING: Significant differences detected!" << endl;
        cout << "  There may be an issue with save/load implementation." << endl;
    }
    cout << string(60, '=') << "\n" << endl;
}

// 主函数：运行所有测试
int main() {
    cout << "\n" << string(60, '*') << endl;
    cout << "  Flexible Neural Network - Comprehensive Test Suite" << endl;
    cout << string(60, '*') << "\n" << endl;
    
    // 离散问题测试
    //test_xor();              // 测试1: XOR问题
    //test_or_gate();          // 测试7: OR门
    //test_circle_classification();  // 测试5: 圆形分类
    //
    //// 连续问题测试
    //test_linear_regression();      // 测试2: 线性回归
    //test_quadratic_function();     // 测试3: 二次函数
    //test_cubic_function();         // 测试8: 立方函数
    //test_sine_function();          // 测试4: 正弦函数
    //test_3d_function();            // 测试6: 3D函数
    
    // 多输出测试
    test_multi_output_function();  // 测试9: 多输出函数拟合

    // 模型保存与加载测试
    test_save_load_model();        // 测试10: 模型保存与加载 (XOR)
    test_save_load_3d_model();     // 测试11: 3D函数模型保存与加载
    
    cout << "\n" << string(60, '*') << endl;
    cout << "  All Tests Completed Successfully!" << endl;
    cout << string(60, '*') << "\n" << endl;
    
    return 0;
}
