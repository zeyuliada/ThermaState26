/*
 * Copyright (c) 2025-2026 ADA Lab, Soochow University
 */

//
// Created by redamancyguy on 23-5-11.
//

#ifndef THERMAINDEX_TRAIN_HPP
#define THERMAINDEX_TRAIN_HPP

#include <torch/torch.h>
#include "../../include/DEFINE.h"
#include <iostream>
#include<functional>
#include<vector>
#include<ctime>
#include "../include/experience.hpp"
#include "../../include/TimerClock.hpp"
#include "../include/RL_network.hpp"

int break_times = 10;

#define buffer_size 350

ExpGenerator exp_g;
void training_Q(Global_Q_network &q_model, RewardScalar &scalar, torch::optim::Adam &q_optimizer) {
    std::cout << "exp-num:" << exp_g.exps.size() << "  " << std::endl;
    float loss_count = 0;
    for (int flush_count = 0;flush_count < break_times; flush_count++) {
        for (int i = 0; i < train_steps; ++i) {
            auto exp_tensor_batch = exp_g.exp_batch(BATCH_SIZE);
            auto pdf = std::get<0>(exp_tensor_batch).to(GPU_DEVICE);
            auto value = std::get<1>(exp_tensor_batch).to(GPU_DEVICE);
            auto route_traffic = std::get<2>(exp_tensor_batch).to(GPU_DEVICE);
            auto branch_imbalance = std::get<3>(exp_tensor_batch).to(GPU_DEVICE);
            auto root_fanout = std::get<4>(exp_tensor_batch).to(GPU_DEVICE);
            auto inner_fanout = std::get<5>(exp_tensor_batch).to(GPU_DEVICE);
            auto reward = std::get<6>(exp_tensor_batch).to(GPU_DEVICE);
            auto std_reward = scalar.forward_and_fit(reward);
            auto pred = q_model.forward(pdf, value, route_traffic, branch_imbalance,
                                        root_fanout, inner_fanout);
            auto loss = torch::nn::L1Loss()->forward(pred, std_reward);
            q_optimizer.zero_grad();
            loss.backward();
            q_optimizer.step();
            fflush(stdout);
            tc.synchronization();
            loss_count += loss.to(CPU_DEVICE).item().toFloat();
            printf("loss:%f\r",loss.to(CPU_DEVICE).item().toFloat());
        }
    }
    printf("loss_count:%f\n",loss_count / float(train_steps * break_times));
}


#endif //THERMAINDEX_TRAIN_HPP
