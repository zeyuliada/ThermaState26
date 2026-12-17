/*
 * Copyright (c) 2025-2026 ADA Lab, Soochow University
 */

//
// Created by redamancyguy on 23-8-2.
//

#ifndef THERMAINDEX_Q_MODEL_H
#define THERMAINDEX_Q_MODEL_H

#include <utility>

#include "../../include/Model.hpp"
#include "experience.hpp"

#include "../include/Parameter.h"
#define fc_neuron_size 256
std::string q_scalar_path = model_father_path + "AC" + "_Q_Scalar.pt";
std::string q_model_path = model_father_path + "AC" + "_Q_Net.pt";

/**
 * Online Welford variance scaler (paper Eq. 8):
 *   c_hat = c / sqrt(sigma^2 + eps)
 * where sigma^2 is the running variance estimated incrementally via Welford's algorithm.
 */
class RewardScalar {
public:
    torch::Tensor mean;
    torch::Tensor var;
    torch::Tensor M2;
    torch::Tensor std_var;
    double count = 0.0;

    explicit RewardScalar(int size) {
        mean = torch::zeros({size}).to(GPU_DEVICE);
        var = torch::ones({size}).to(GPU_DEVICE);
        M2 = torch::zeros({size}).to(GPU_DEVICE);
        std_var = torch::sqrt(var + WELFORD_EPS).to(GPU_DEVICE);
        count = 0.0;
    }

    void to_CPU() {
        mean = mean.to(CPU_DEVICE);
        var = var.to(CPU_DEVICE);
        M2 = M2.to(CPU_DEVICE);
        std_var = std_var.to(CPU_DEVICE);
    }

    void to_GPU() {
        mean = mean.to(GPU_DEVICE);
        var = var.to(GPU_DEVICE);
        M2 = M2.to(GPU_DEVICE);
        std_var = std_var.to(GPU_DEVICE);
    }

    /** Batch Welford parallel variance update (Chan et al. / Welford 1962) + Eq. 8 scaling. */
    torch::Tensor forward_and_fit(const torch::Tensor &x) {
        int64_t batch_n = x.size(0);
        if (batch_n > 0) {
            auto batch_mean = x.mean(0);
            auto centered = x - batch_mean;
            auto batch_m2 = (centered * centered).sum(0);

            if (count <= 0.0) {
                mean = batch_mean.detach();
                M2 = batch_m2.detach();
                count = double(batch_n);
            } else {
                double new_count = count + double(batch_n);
                auto delta = batch_mean - mean;
                mean = (mean + delta * float(double(batch_n) / new_count)).detach();
                M2 = (M2 + batch_m2 + delta * delta * float(count * double(batch_n) / new_count)).detach();
                count = new_count;
            }
            if (count > 1.0) {
                var = (M2 / float(count - 1.0)).detach();
            } else {
                var = torch::ones_like(mean).to(mean.device());
            }
            std_var = torch::sqrt(var + WELFORD_EPS).detach();
        }
        return forward(x);
    }

    /** Paper Eq. (8): c_hat = c / sqrt(sigma^2 + eps). */
    torch::Tensor forward(const torch::Tensor &x) const {
        return x / std_var;
    }

    torch::Tensor inverse(const torch::Tensor &x) const {
        return x * std_var;
    }

    void save(const std::string &model_name) {
        mean = mean.to(CPU_DEVICE);
        var = var.to(CPU_DEVICE);
        M2 = M2.to(CPU_DEVICE);
        std::ofstream file(model_name);
        file << std::setprecision(40);
        for (auto i: std::vector<float>(mean.data_ptr<float>(),
                                        mean.data_ptr<float>() + mean.numel())) {
            file << i << " ";
        }
        for (auto i: std::vector<float>(var.data_ptr<float>(),
                                        var.data_ptr<float>() + var.numel())) {
            file << i << " ";
        }
        for (auto i: std::vector<float>(M2.data_ptr<float>(),
                                        M2.data_ptr<float>() + M2.numel())) {
            file << i << " ";
        }
        file << count << " ";
        file.close();
        mean = mean.to(GPU_DEVICE);
        var = var.to(GPU_DEVICE);
        M2 = M2.to(GPU_DEVICE);
        std_var = torch::sqrt(var + WELFORD_EPS);
    }

    void load(const std::string &model_name) {
        mean = mean.to(CPU_DEVICE);
        var = var.to(CPU_DEVICE);
        M2 = M2.to(CPU_DEVICE);
        if (IsFileExist((model_name).c_str())) {
            std::ifstream file(model_name);
            for (int i = 0; i < mean.numel(); ++i) {
                float t = 0.0f;
                file >> t;
                mean.data_ptr<float>()[i] = t;
            }
            for (int i = 0; i < var.numel(); ++i) {
                float t = 1.0f;
                file >> t;
                var.data_ptr<float>()[i] = t;
            }
            // Optional Welford state (backward-compatible with legacy 2*size files)
            bool has_m2 = true;
            for (int i = 0; i < M2.numel(); ++i) {
                float t = 0.0f;
                if (!(file >> t)) { has_m2 = false; break; }
                M2.data_ptr<float>()[i] = t;
            }
            double c = 0.0;
            if (has_m2 && (file >> c)) {
                count = c;
            } else {
                M2 = var.clone();
                count = 2.0;
            }
            file.close();
        } else {
            mean = torch::zeros(mean.sizes());
            var = torch::ones(var.sizes());
            M2 = torch::zeros(M2.sizes());
            count = 0.0;
        }
        mean = mean.to(GPU_DEVICE);
        var = var.to(GPU_DEVICE);
        M2 = M2.to(GPU_DEVICE);
        std_var = torch::sqrt(var + WELFORD_EPS);
    }
};


class Global_Q_network : public torch::nn::Module {
private:
    ////////////////////////
    std::vector<int> pdf_cnn_channel = {1,16, 32,64, 128,192,256};
    std::vector<int> pdf_cnn_kernel = {6, 6, 7, 6, 4, 3};
    std::vector<int> pdf_cnn_stride = {5, 5, 5, 5, 2, 2};
    std::vector<int> pdf_cnn_padding = {1, 2, 1, 0, 1, 0};
    std::vector<int> pdf_pool_kernel = {2, 2, 2, 2, 3, 2};
    std::vector<int> pdf_pool_stride = {1, 1, 1, 1, 2, 1};
    std::vector<int> pdf_pool_padding = {1, 0, 1, 1, 0, 0};
    std::shared_ptr<CV_1D_STACK> pdf_cnn_stack;
    ///////////////////////////////////////////////////////
    std::vector<int> fanout_cnn_channel = {1, 16, 32, 64, 128};
    std::vector<int> fanout_cnn_kernel_x = {2, 1, 1, 1, 1, 1, 1, 1};
    std::vector<int> fanout_cnn_stride_x = {1, 1, 1, 1, 1, 1, 1, 1};
    std::vector<int> fanout_cnn_padding_x = {0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<int> fanout_pool_kernel_x = {1, 1, 1, 1, 1, 1, 1, 1};
    std::vector<int> fanout_pool_stride_x = {1, 1, 1, 1, 1, 1, 1, 1};
    std::vector<int> fanout_pool_padding_x = {0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<int> fanout_cnn_kernel_y =   {4, 4, 4, 3};
    std::vector<int> fanout_cnn_stride_y =   {3, 3, 3, 2};
    std::vector<int> fanout_cnn_padding_y =  {0, 0, 0, 0};
    std::vector<int> fanout_pool_kernel_y =  {2, 2, 2, 2};
    std::vector<int> fanout_pool_stride_y =  {1, 1, 1, 1};
    std::vector<int> fanout_pool_padding_y = {1, 1, 1, 0};
    std::shared_ptr<CV_2D_STACK> fanout_cnn_stack;
    ////////////////////////////////////////////////
    //////////////////////////////////////////////////////
    std::vector<int> fc_sizes = {fc_neuron_size, fc_neuron_size};
    std::vector<std::shared_ptr<LN>> fcs;
    torch::nn::Linear fc_out = nullptr;
    torch::nn::BatchNorm1d root_fanout_bn = nullptr;
    torch::nn::BatchNorm2d inner_fanout_bn = nullptr;
    torch::nn::BatchNorm1d value_bn = nullptr;
    // Paper Route Agent runtime state encoders: routing traffic r and branch imbalance b_im
    std::shared_ptr<LN> traffic_fc = nullptr;
    std::shared_ptr<LN> imbalance_fc = nullptr;
public:
    Global_Q_network() {
        int pdf_size = PDF_SIZE;
        pdf_cnn_stack = register_module(
                "pdf_cnn",
                std::make_shared<CV_1D_STACK>(CV_1D_STACK(pdf_cnn_channel,
                                                          pdf_cnn_kernel,
                                                          pdf_cnn_stride,
                                                          pdf_cnn_padding,
                                                          pdf_pool_kernel,
                                                          pdf_pool_stride,
                                                          pdf_pool_padding,
                                                          pdf_size
                )));
        int fanout_row = INNER_FANOUT_ROW + 1;
        int fanout_column = INNER_FANOUT_COLUMN;
        fanout_cnn_stack = register_module(
                "fanout_cnn",
                std::make_shared<CV_2D_STACK>(CV_2D_STACK(fanout_cnn_channel,
                                                          fanout_cnn_kernel_x,
                                                          fanout_cnn_stride_x,
                                                          fanout_cnn_padding_x,
                                                          fanout_pool_kernel_x,
                                                          fanout_pool_stride_x,
                                                          fanout_pool_padding_x,
                                                          fanout_row,
                                                          fanout_cnn_kernel_y,
                                                          fanout_cnn_stride_y,
                                                          fanout_cnn_padding_y,
                                                          fanout_pool_kernel_y,
                                                          fanout_pool_stride_y,
                                                          fanout_pool_padding_y,
                                                          fanout_column
                )));
        root_fanout_bn = register_module("root_fanout_bn", torch::nn::BatchNorm1d(torch::nn::BatchNorm1dOptions(1)));
        inner_fanout_bn = register_module("inner_fanout_bn", torch::nn::BatchNorm2d(torch::nn::BatchNorm2dOptions(1)));
        value_bn = register_module("value_bn", torch::nn::BatchNorm1d(torch::nn::BatchNorm1dOptions(1)));
        traffic_fc = register_module("traffic_fc", std::make_shared<LN>(LN(ROUTE_TRAFFIC_SIZE, 64)));
        imbalance_fc = register_module("imbalance_fc", std::make_shared<LN>(LN(BRANCH_IMBALANCE_SIZE, 64)));
        int out_size = pdf_size * pdf_cnn_channel.back()
                     + VALUE_SIZE
                     + 64  // encoded route_traffic r
                     + 64  // encoded branch_imbalance b_im
                     + fanout_row * fanout_column * fanout_cnn_channel.back();
        for (std::size_t i = 0; i < fc_sizes.size(); i++) {
            fcs.push_back(register_module("fc_" + std::to_string(i),
                                          std::make_shared<LN>(LN(out_size, fc_sizes[i]))));
            out_size = fc_sizes[i];
        }
        fc_out = register_module("fcs", torch::nn::Linear(out_size, REWARD_SIZE));
    }

    /** Full 4-feature Route Agent Q-forward: s_R = [PDF, |D|, r, b_im], a_R = (p0, M^f). */
    auto forward(torch::Tensor pdf, torch::Tensor value,
                 torch::Tensor route_traffic, torch::Tensor branch_imbalance,
                 torch::Tensor root_fanout, torch::Tensor inner_fanout) {
        auto sample_number = pdf.size(0);
        pdf = pdf.view({pdf.size(0), 1, pdf.size(1)});
        pdf = pdf_cnn_stack->forward(pdf);
        pdf = pdf.view({sample_number, -1});
        ////////fanout_cnn
        root_fanout = root_fanout.view({sample_number, 1, root_fanout.size(1)});
        root_fanout = root_fanout_bn->forward(root_fanout);
        root_fanout = root_fanout.view({sample_number, 1, root_fanout.size(2), 1});
        root_fanout = root_fanout.mul(
                torch::ones({sample_number, 1, root_fanout.size(2), INNER_FANOUT_COLUMN}).to(GPU_DEVICE));
        inner_fanout = inner_fanout.view({sample_number, 1, inner_fanout.size(1), inner_fanout.size(2)});
        inner_fanout = inner_fanout_bn->forward(inner_fanout);
        auto all_fanout = torch::cat({root_fanout, inner_fanout}, 2);
        all_fanout = fanout_cnn_stack->forward(all_fanout);
        all_fanout = all_fanout.view({sample_number, -1});//decrease one dimension
        ////////////////////////
        value = value.view({sample_number, 1, value.size(1)});
        value = value_bn->forward(value);
        value = value.view({sample_number, 1});
        auto route_traffic_in = route_traffic.view({sample_number, ROUTE_TRAFFIC_SIZE});
        auto branch_imbalance_in = branch_imbalance.view({sample_number, BRANCH_IMBALANCE_SIZE});
        auto r_feat = traffic_fc->forward(route_traffic_in);
        auto b_feat = imbalance_fc->forward(branch_imbalance_in);
        std::vector<torch::Tensor> parts = {pdf, all_fanout, value, r_feat, b_feat};
        auto concat = torch::cat(parts, 1);
        /////out_fc
        for (auto &fc: fcs) {
            concat = fc->forward(concat);
        }
        concat = fc_out->forward(concat);
        return concat;
    }

    /** Compatibility overload with default uniform traffic r and zero imbalance b_im. */
    auto forward(torch::Tensor pdf, torch::Tensor value,
                 torch::Tensor root_fanout, torch::Tensor inner_fanout) {
        auto sample_number = pdf.size(0);
        auto def_r = torch::full({sample_number, ROUTE_TRAFFIC_SIZE},
                                 1.0f / float(ROUTE_TRAFFIC_SIZE), pdf.options());
        auto def_b = torch::zeros({sample_number, BRANCH_IMBALANCE_SIZE}, pdf.options());
        return forward(std::move(pdf), std::move(value),
                       std::move(def_r), std::move(def_b),
                       std::move(root_fanout), std::move(inner_fanout));
    }
};

// 11-action Leaf Agent space (ordered: leaf types first, then expand)
//   0=Cold  1=HotRead  2=HotWrite  (leaf types)
//   3..10=expand(fanout=2^(action-2)): 2,4,8,16,32,64,128,256
std::vector<float> action_space = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

// Decode action_id → (is_leaf, value)
//   is_leaf=true  → value = leaf_type (0=Cold, 1=HotRead, 2=HotWrite)
//   is_leaf=false → value = fanout = 2^(action_id-2) (2,4,...,256)
inline void decode_action(int action_id, bool& is_leaf, int& value) {
    if (action_id <= 2) {
        is_leaf = true;
        value = action_id;  // 0=Cold, 1=HotRead, 2=HotWrite
    } else {
        is_leaf = false;
        value = 1 << (action_id - 2);  // 3→2, 4→4, ..., 10→256
    }
}

// Filter valid actions based on data size.
// Too small to expand → only leaf types (0-2). Otherwise all 11 actions.
inline std::vector<int> get_valid_actions(int data_size) {
    if (data_size > DATA_NODE_SIZE) {
        return {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    } else {
        return {0, 1, 2};
    }
}

/// LeafAgentNetwork — temperature-aware leaf decision (paper Leaf Agent).
/// Input:  [PDF(1024), dataSize, fr, fw]  → 1027 dims after CNN flatten
/// Output: 11-dim Q vector [Q_Cold, Q_HR, Q_HW, Q_expand(2..256)]
class LeafAgentNetwork: public torch::nn::Module {
    std::vector<int> pdf_cnn_channel =  {1,  16,  32, 64};
    std::vector<int> pdf_cnn_kernel =   {15, 15, 5};
    std::vector<int> pdf_cnn_stride =   {1,  1,  1};
    std::vector<int> pdf_cnn_padding =  {7,  7,  0};
    std::vector<int> pdf_pool_kernel =  {12, 11, 1};
    std::vector<int> pdf_pool_stride =  {8,  8,  1};
    std::vector<int> pdf_pool_padding = {6,  5,  0};
    std::vector<std::shared_ptr<LN>> fcs;
    std::vector<int> fcs_sizes = {fc_neuron_size, fc_neuron_size / 2};
    torch::nn::Linear fc_out = nullptr;
    std::shared_ptr<CV_1D_STACK> pdf_cnn_stack;
    int n_actions;
public:
    LeafAgentNetwork() {
        n_actions = (int)action_space.size();  // 11
        int pdf_size = SMALL_PDF_SIZE;
        pdf_cnn_stack = register_module(
                "pdf_cnn",
                std::make_shared<CV_1D_STACK>(CV_1D_STACK(pdf_cnn_channel,
                                                          pdf_cnn_kernel,
                                                          pdf_cnn_stride,
                                                          pdf_cnn_padding,
                                                          pdf_pool_kernel,
                                                          pdf_pool_stride,
                                                          pdf_pool_padding,
                                                          pdf_size
                )));
        // CNN output + dataSize(1) + fr(1) + fw(1)
        int out_size = pdf_size * pdf_cnn_channel.back() + 1 + 1 + 1;
        for (std::size_t i = 0; i < fcs_sizes.size(); i++) {
            fcs.push_back(register_module("fc_" + std::to_string(i),
                                          std::make_shared<LN>(LN(out_size, fcs_sizes[i]))));
            out_size = fcs_sizes[i];
        }
        fc_out = register_module("fc_out", torch::nn::Linear(out_size, n_actions));
    }
    auto
    forward(torch::Tensor pdf, torch::Tensor data_size, torch::Tensor fr, torch::Tensor fw) {
        pdf = pdf.view({pdf.size(0), 1, pdf.size(1)});
        pdf = pdf_cnn_stack->forward(pdf);
        pdf = pdf.view({pdf.size(0), -1});
        auto concat = torch::hstack({std::move(pdf), std::move(data_size),
                                     std::move(fr) * 10.0f, std::move(fw) * 10.0f});
        for (auto &fc: fcs) {
            concat = fc->forward(concat);
        }
        return fc_out->forward(concat);  // [batch, 11]
    }
};

#endif //THERMAINDEX_Q_MODEL_H
