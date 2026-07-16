#ifndef INCLUDE_NN_FLEXIBLE_
#define INCLUDE_NN_FLEXIBLE_

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

class FlexibleNN
{
public:
    struct Gradients {
        std::vector<std::vector<std::vector<double>>> weight_grads;
        std::vector<std::vector<double>> bias_grads;
    };

private:
    int epochs;
    double learning_rate;
    std::vector<int> layer_sizes;
    std::vector<std::vector<std::vector<double>>> weights;
    std::vector<std::vector<double>> biases;
    std::vector<std::vector<double>> activations;
    std::vector<std::vector<double>> z_values;
    std::mt19937 rng;

    void initialize_parameters();
    double sigmoid(double x);
    double deriv_sigmoid(double x);
    void forward_pass(const std::vector<double>& input);
    Gradients zero_gradients();
    Gradients compute_gradients(const std::vector<double>& target);
    void apply_gradients(const Gradients& gradients);
    void backward_pass(const std::vector<double>& input, const std::vector<double>& target);
    std::vector<std::vector<double>> wrap_scalar_labels(const std::vector<double>& labels);

public:
    FlexibleNN(const std::vector<int>& layers, int eps, double lr);

    void train(const std::vector<std::vector<double>>& data,
               const std::vector<std::vector<double>>& labels,
               bool verbose = true);
    void train(const std::vector<std::vector<double>>& data,
               const std::vector<double>& labels,
               bool verbose = true);

    std::vector<double> predict(const std::vector<double>& input);
    double predict_single(const std::vector<double>& input);
    void predict(const std::vector<std::vector<double>>& test_data,
                 const std::vector<std::vector<double>>& test_labels,
                 bool show_details = false);
    void predict(const std::vector<std::vector<double>>& test_data,
                 const std::vector<double>& test_labels,
                 bool show_details = false);

    double getMSEloss(const std::vector<double>& predicted, const std::vector<double>& target);
    double getMSEloss(double predicted, double target);
    void print_architecture();
    std::string get_architecture_string();

    bool save_model(const std::string& filename);
    bool load_model(const std::string& filename);

    Gradients compute_sample_gradients_for_debug(const std::vector<double>& input,
                                                 const std::vector<double>& target);
};

FlexibleNN::FlexibleNN(const std::vector<int>& layers, int eps, double lr)
    : epochs(eps), learning_rate(lr), layer_sizes(layers)
{
    if (layer_sizes.size() < 2) {
        throw std::invalid_argument("Network must have at least input and output layers.");
    }
    rng.seed(42);
    initialize_parameters();
}

void FlexibleNN::initialize_parameters() {
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    weights.clear();
    biases.clear();
    weights.resize(layer_sizes.size() - 1);
    biases.resize(layer_sizes.size() - 1);

    for (size_t layer = 0; layer < layer_sizes.size() - 1; ++layer) {
        int current_layer_size = layer_sizes[layer];
        int next_layer_size = layer_sizes[layer + 1];

        weights[layer].resize(next_layer_size);
        for (int neuron = 0; neuron < next_layer_size; ++neuron) {
            weights[layer][neuron].resize(current_layer_size);
            for (int input = 0; input < current_layer_size; ++input) {
                weights[layer][neuron][input] = dist(rng) * 0.5;
            }
        }

        biases[layer].resize(next_layer_size, 0.0);
    }
}

double FlexibleNN::sigmoid(double x) {
    if (x > 20) return 1.0;
    if (x < -20) return 0.0;
    return 1.0 / (1.0 + std::exp(-x));
}

double FlexibleNN::deriv_sigmoid(double x) {
    double s = sigmoid(x);
    return s * (1.0 - s);
}

void FlexibleNN::forward_pass(const std::vector<double>& input) {
    if (input.size() != static_cast<size_t>(layer_sizes.front())) {
        throw std::invalid_argument("Input size must match input layer size.");
    }

    activations.clear();
    z_values.clear();
    activations.resize(layer_sizes.size());
    z_values.resize(layer_sizes.size() - 1);
    activations[0] = input;

    for (size_t layer = 0; layer < layer_sizes.size() - 1; ++layer) {
        int next_layer_size = layer_sizes[layer + 1];
        activations[layer + 1].resize(next_layer_size);
        z_values[layer].resize(next_layer_size);

        for (int neuron = 0; neuron < next_layer_size; ++neuron) {
            double sum = biases[layer][neuron];
            for (size_t prev_neuron = 0; prev_neuron < activations[layer].size(); ++prev_neuron) {
                sum += weights[layer][neuron][prev_neuron] * activations[layer][prev_neuron];
            }
            z_values[layer][neuron] = sum;
            activations[layer + 1][neuron] = sigmoid(sum);
        }
    }
}

FlexibleNN::Gradients FlexibleNN::zero_gradients() {
    Gradients gradients;
    gradients.weight_grads.resize(weights.size());
    gradients.bias_grads.resize(biases.size());

    for (size_t layer = 0; layer < weights.size(); ++layer) {
        gradients.weight_grads[layer].resize(weights[layer].size());
        for (size_t neuron = 0; neuron < weights[layer].size(); ++neuron) {
            gradients.weight_grads[layer][neuron].resize(weights[layer][neuron].size(), 0.0);
        }
    }

    for (size_t layer = 0; layer < biases.size(); ++layer) {
        gradients.bias_grads[layer].resize(biases[layer].size(), 0.0);
    }

    return gradients;
}

FlexibleNN::Gradients FlexibleNN::compute_gradients(const std::vector<double>& target) {
    if (target.size() != static_cast<size_t>(layer_sizes.back())) {
        throw std::invalid_argument("Target size must match output layer size.");
    }

    Gradients gradients = zero_gradients();
    std::vector<std::vector<double>> deltas(layer_sizes.size() - 1);
    int output_layer_idx = static_cast<int>(layer_sizes.size()) - 2;
    deltas[output_layer_idx].resize(layer_sizes.back());

    for (size_t i = 0; i < deltas[output_layer_idx].size(); ++i) {
        double output = activations.back()[i];
        deltas[output_layer_idx][i] = 2.0 * (output - target[i]) * deriv_sigmoid(z_values[output_layer_idx][i]);
    }

    for (int layer = output_layer_idx - 1; layer >= 0; --layer) {
        deltas[layer].resize(layer_sizes[layer + 1]);
        for (int neuron = 0; neuron < layer_sizes[layer + 1]; ++neuron) {
            double error = 0.0;
            for (size_t next_neuron = 0; next_neuron < deltas[layer + 1].size(); ++next_neuron) {
                error += deltas[layer + 1][next_neuron] * weights[layer + 1][next_neuron][neuron];
            }
            deltas[layer][neuron] = error * deriv_sigmoid(z_values[layer][neuron]);
        }
    }

    for (size_t layer = 0; layer < weights.size(); ++layer) {
        for (size_t neuron = 0; neuron < weights[layer].size(); ++neuron) {
            gradients.bias_grads[layer][neuron] = deltas[layer][neuron];
            for (size_t prev_neuron = 0; prev_neuron < weights[layer][neuron].size(); ++prev_neuron) {
                gradients.weight_grads[layer][neuron][prev_neuron] =
                    deltas[layer][neuron] * activations[layer][prev_neuron];
            }
        }
    }

    return gradients;
}

void FlexibleNN::apply_gradients(const Gradients& gradients) {
    for (size_t layer = 0; layer < weights.size(); ++layer) {
        for (size_t neuron = 0; neuron < weights[layer].size(); ++neuron) {
            biases[layer][neuron] -= learning_rate * gradients.bias_grads[layer][neuron];
            for (size_t prev_neuron = 0; prev_neuron < weights[layer][neuron].size(); ++prev_neuron) {
                weights[layer][neuron][prev_neuron] -=
                    learning_rate * gradients.weight_grads[layer][neuron][prev_neuron];
            }
        }
    }
}

void FlexibleNN::backward_pass(const std::vector<double>& input, const std::vector<double>& target) {
    (void)input;
    Gradients gradients = compute_gradients(target);
    apply_gradients(gradients);
}

std::vector<std::vector<double>> FlexibleNN::wrap_scalar_labels(const std::vector<double>& labels) {
    std::vector<std::vector<double>> wrapped;
    wrapped.reserve(labels.size());
    for (double label : labels) {
        wrapped.push_back({label});
    }
    return wrapped;
}

void FlexibleNN::train(const std::vector<std::vector<double>>& data,
                       const std::vector<std::vector<double>>& labels,
                       bool verbose) {
    if (data.size() != labels.size()) {
        throw std::invalid_argument("Data and label counts must match.");
    }

    int total_n = static_cast<int>(data.size());
    for (int epoch = 0; epoch < epochs; ++epoch) {
        for (int i = 0; i < total_n; ++i) {
            forward_pass(data[i]);
            backward_pass(data[i], labels[i]);
        }

        if (verbose && (epoch % (epochs / 10 > 0 ? epochs / 10 : 1) == 0 || epoch == epochs - 1)) {
            double total_loss = 0.0;
            for (int i = 0; i < total_n; ++i) {
                total_loss += getMSEloss(predict(data[i]), labels[i]);
            }
            std::cout << "Epoch " << std::setw(5) << epoch
                      << " | Loss: " << std::fixed << std::setprecision(6) << total_loss / total_n
                      << std::endl;
        }
    }
}

void FlexibleNN::train(const std::vector<std::vector<double>>& data,
                       const std::vector<double>& labels,
                       bool verbose) {
    train(data, wrap_scalar_labels(labels), verbose);
}

std::vector<double> FlexibleNN::predict(const std::vector<double>& input) {
    forward_pass(input);
    return activations.back();
}

double FlexibleNN::predict_single(const std::vector<double>& input) {
    return predict(input)[0];
}

void FlexibleNN::predict(const std::vector<std::vector<double>>& test_data,
                         const std::vector<std::vector<double>>& test_labels,
                         bool show_details) {
    if (test_data.size() != test_labels.size()) {
        throw std::invalid_argument("Test data and label counts must match.");
    }

    int n = static_cast<int>(test_data.size());
    int correct = 0;
    double total_loss = 0.0;
    bool classification_view = layer_sizes.back() == 1;

    if (show_details) {
        std::cout << "\n=== Prediction Results ===" << std::endl;
    }

    for (int i = 0; i < n; ++i) {
        std::vector<double> pred_raw = predict(test_data[i]);
        total_loss += getMSEloss(pred_raw, test_labels[i]);

        if (show_details) {
            std::cout << "Sample " << i << ": Predicted=[";
            for (size_t j = 0; j < pred_raw.size(); ++j) {
                std::cout << std::fixed << std::setprecision(4) << pred_raw[j];
                if (j + 1 < pred_raw.size()) std::cout << ", ";
            }
            std::cout << "], Actual=[";
            for (size_t j = 0; j < test_labels[i].size(); ++j) {
                std::cout << std::fixed << std::setprecision(4) << test_labels[i][j];
                if (j + 1 < test_labels[i].size()) std::cout << ", ";
            }
            std::cout << "]";

            if (classification_view) {
                int pred_class = pred_raw[0] > 0.5 ? 1 : 0;
                int actual = static_cast<int>(test_labels[i][0]);
                bool is_correct = (pred_class == actual);
                correct += is_correct;
                std::cout << " Class=" << pred_class << " " << (is_correct ? "OK" : "MISS");
            }
            std::cout << std::endl;
        }
    }

    if (show_details) {
        if (classification_view) {
            std::cout << "\nAccuracy: " << std::fixed << std::setprecision(2)
                      << (100.0 * correct / n) << "% (" << correct << "/" << n << ")" << std::endl;
        }
        std::cout << "Average Loss: " << std::fixed << std::setprecision(6)
                  << total_loss / n << std::endl;
    }
}

void FlexibleNN::predict(const std::vector<std::vector<double>>& test_data,
                         const std::vector<double>& test_labels,
                         bool show_details) {
    predict(test_data, wrap_scalar_labels(test_labels), show_details);
}

double FlexibleNN::getMSEloss(const std::vector<double>& predicted, const std::vector<double>& target) {
    if (predicted.size() != target.size()) {
        throw std::invalid_argument("Prediction and target sizes must match.");
    }

    double loss = 0.0;
    for (size_t i = 0; i < predicted.size(); ++i) {
        double diff = predicted[i] - target[i];
        loss += diff * diff;
    }
    return loss / predicted.size();
}

double FlexibleNN::getMSEloss(double predicted, double target) {
    return (predicted - target) * (predicted - target);
}

FlexibleNN::Gradients FlexibleNN::compute_sample_gradients_for_debug(
        const std::vector<double>& input,
        const std::vector<double>& target) {
    forward_pass(input);
    return compute_gradients(target);
}

void FlexibleNN::print_architecture() {
    std::cout << "\n=== Network Architecture ===" << std::endl;
    std::cout << "Layers: ";
    for (size_t i = 0; i < layer_sizes.size(); ++i) {
        std::cout << layer_sizes[i];
        if (i < layer_sizes.size() - 1) std::cout << " -> ";
    }
    std::cout << std::endl;
    std::cout << "Learning Rate: " << learning_rate << std::endl;
    std::cout << "Epochs: " << epochs << std::endl;
    std::cout << "============================\n" << std::endl;
}

std::string FlexibleNN::get_architecture_string() {
    std::string result;
    for (size_t i = 0; i < layer_sizes.size(); ++i) {
        result += std::to_string(layer_sizes[i]);
        if (i < layer_sizes.size() - 1) result += "-";
    }
    return result;
}

bool FlexibleNN::save_model(const std::string& filename) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open file for writing: " << filename << std::endl;
        return false;
    }

    try {
        file << "# Flexible Neural Network Model File\n";
        file << "# Architecture: " << get_architecture_string() << "\n";
        file << "# Learning Rate: " << learning_rate << "\n";
        file << "# Epochs: " << epochs << "\n\n";

        file << "ARCHITECTURE\n";
        file << layer_sizes.size() << "\n";
        for (size_t i = 0; i < layer_sizes.size(); ++i) {
            file << layer_sizes[i] << " ";
        }
        file << "\n\n";

        file << "HYPERPARAMETERS\n";
        file << learning_rate << "\n";
        file << epochs << "\n\n";

        file << "WEIGHTS\n";
        file << weights.size() << "\n";
        for (size_t layer = 0; layer < weights.size(); ++layer) {
            file << weights[layer].size() << " " << weights[layer][0].size() << "\n";
            for (size_t neuron = 0; neuron < weights[layer].size(); ++neuron) {
                for (size_t input = 0; input < weights[layer][neuron].size(); ++input) {
                    file << std::setprecision(15) << weights[layer][neuron][input] << " ";
                }
                file << "\n";
            }
        }
        file << "\n";

        file << "BIASES\n";
        file << biases.size() << "\n";
        for (size_t layer = 0; layer < biases.size(); ++layer) {
            file << biases[layer].size() << "\n";
            for (size_t neuron = 0; neuron < biases[layer].size(); ++neuron) {
                file << std::setprecision(15) << biases[layer][neuron] << " ";
            }
            file << "\n";
        }

        file.close();
        std::cout << "Model saved successfully to: " << filename << std::endl;
        return true;
    }
    catch (const std::exception& e) {
        std::cerr << "Error saving model: " << e.what() << std::endl;
        file.close();
        return false;
    }
}

bool FlexibleNN::load_model(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open file for reading: " << filename << std::endl;
        return false;
    }

    try {
        std::string line;
        while (std::getline(file, line)) {
            if (line.empty() || line[0] == '#') continue;
            break;
        }

        if (line != "ARCHITECTURE") {
            std::cerr << "Error: Invalid model file format (expected ARCHITECTURE, got: '" << line << "')" << std::endl;
            return false;
        }

        size_t num_layers;
        file >> num_layers;
        layer_sizes.clear();
        layer_sizes.resize(num_layers);
        for (size_t i = 0; i < num_layers; ++i) {
            file >> layer_sizes[i];
        }

        while (std::getline(file, line)) {
            if (line == "HYPERPARAMETERS") break;
        }
        if (line != "HYPERPARAMETERS") {
            std::cerr << "Error: Invalid model file format (expected HYPERPARAMETERS)" << std::endl;
            return false;
        }

        file >> learning_rate;
        file >> epochs;

        while (std::getline(file, line)) {
            if (line == "WEIGHTS") break;
        }
        if (line != "WEIGHTS") {
            std::cerr << "Error: Invalid model file format (expected WEIGHTS)" << std::endl;
            return false;
        }

        size_t num_weight_layers;
        file >> num_weight_layers;
        weights.clear();
        weights.resize(num_weight_layers);

        for (size_t layer = 0; layer < num_weight_layers; ++layer) {
            size_t neurons, inputs;
            file >> neurons >> inputs;
            weights[layer].resize(neurons);
            for (size_t neuron = 0; neuron < neurons; ++neuron) {
                weights[layer][neuron].resize(inputs);
                for (size_t input = 0; input < inputs; ++input) {
                    file >> weights[layer][neuron][input];
                }
            }
        }

        while (std::getline(file, line)) {
            if (line == "BIASES") break;
        }
        if (line != "BIASES") {
            std::cerr << "Error: Invalid model file format (expected BIASES)" << std::endl;
            return false;
        }

        size_t num_bias_layers;
        file >> num_bias_layers;
        biases.clear();
        biases.resize(num_bias_layers);

        for (size_t layer = 0; layer < num_bias_layers; ++layer) {
            size_t neurons;
            file >> neurons;
            biases[layer].resize(neurons);
            for (size_t neuron = 0; neuron < neurons; ++neuron) {
                file >> biases[layer][neuron];
            }
        }

        file.close();
        std::cout << "Model loaded successfully from: " << filename << std::endl;
        std::cout << "Architecture: " << get_architecture_string() << std::endl;
        std::cout << "Learning Rate: " << learning_rate << ", Epochs: " << epochs << std::endl;
        return true;
    }
    catch (const std::exception& e) {
        std::cerr << "Error loading model: " << e.what() << std::endl;
        file.close();
        return false;
    }
}

#endif // INCLUDE_NN_FLEXIBLE_
