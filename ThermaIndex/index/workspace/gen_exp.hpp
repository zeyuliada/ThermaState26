/*
 * Copyright (c) 2025-2026 ADA Lab, Soochow University
 */

//
// Created by redamancyguy on 23-3-23.
//
#include <iostream>
#include <cmath>
#include <functional>
#include <vector>
#include <iomanip>
#include <torch/torch.h>
#include "../../include/DEFINE.h"
#include "../include/experience.hpp"
#include "../../include/TimerClock.hpp"
#include "../include/Index.hpp"
#include "../include/Controller.hpp"
#include "train.hpp"


class RunningStatus {
public:
    double random_rate = 1;
    long long exp_num = 0;
    char buffer[4096]{};
};

void gen_exp(GlobalController &controller, std::FILE *exp_file, int exp_batch, double random_rate,int pid) {
    TimerClock tc_speed;
    static std::vector<std::string> dataset_names = scanFiles(train_dataset_path);
    auto exp_chosen = experience_t();
    for (int _ = 0; _ < exp_batch; ++_) {
        ThermaIndex::inner_cost =0;
        ThermaIndex::leaf_cost =0;
        ThermaIndex::node_memory_count =0;
        auto dataset_name = dataset_names[e() % dataset_names.size()];
        auto dataset = dataset_source::get_dataset<std::pair<KEY_TYPE, VALUE_TYPE>>(
                train_dataset_path + dataset_name);
        // Log-uniform |D| from a few dozen keys up to the file. The old draw was
        // clamped to [10M, 50M] and then to 90% of a ~2M file, so every sample
        // had nearly the same cardinality.
        const double len_lo = 64.0;
        const double file_cap = std::max(len_lo, double(dataset.size()) * (0.90 + random_u_0_1() * 0.09));
        const double u = std::min(1.0 - 1e-12, std::max(1e-12, random_u_0_1()));
        int random_length = int(std::exp(std::log(len_lo) + u * (std::log(file_cap) - std::log(len_lo))));
        random_length = std::max(64, std::min(random_length, int(dataset.size())));
        auto random_start = (int) (e() % std::max<size_t>(1, dataset.size() - random_length));
        dataset.erase(dataset.begin(), dataset.begin() + random_start);
        dataset.erase(dataset.begin() + random_length, dataset.end());
        std::sort(dataset.begin(), dataset.end(),[=](std::pair<KEY_TYPE, VALUE_TYPE> &a,std::pair<KEY_TYPE, VALUE_TYPE> &b){return a.first < b.first;});
        auto min_max = get_min_max<KEY_TYPE,VALUE_TYPE>(dataset.begin(),dataset.end());
        auto pdf = get_pdf<KEY_TYPE,VALUE_TYPE>(dataset.begin(),dataset.end(), min_max.first, min_max.second,BUCKET_SIZE);
        std::copy(pdf.begin(),pdf.end(),exp_chosen.distribution);
        exp_chosen.data_size = float(dataset.size());
        float traffic_skew = float(random_u_0_1() * 2.0);
        int hotspot_bucket = int(e() % ROUTE_TRAFFIC_SIZE);
        compute_route_state_features(exp_chosen.distribution, traffic_skew, hotspot_bucket,
                                     exp_chosen.route_traffic, exp_chosen.branch_imbalance);
        exp_chosen.conf.root_fan_out = float(dataset.size());
        ThermaIndex::Configuration conf;
        if (random_rate > 0.5) {
            // GA result would be mostly discarded; skip the search until it carries real weight.
            conf = ThermaIndex::Configuration::random_configuration();
            // Half the random actions draw the root on a log scale so small |D|
            // is paired with both tiny and oversized fanouts.
            if (random_u_0_1() < 0.5) {
                double rlo = 4.0;
                double rhi = std::min(double(max_root_fan_out),
                                      std::max(32.0, 16.0 * double(random_length)));
                double ru = std::min(1.0 - 1e-12, std::max(1e-12, random_u_0_1()));
                conf.root_fan_out = shrink_root_fan_out(
                        float(std::exp(std::log(rlo) + ru * (std::log(rhi) - std::log(rlo)))));
            }
        } else {
            conf = controller.get_best_action_GA(exp_chosen).conf * float(1 - random_rate)
                 + ThermaIndex::Configuration::random_configuration() * float(random_rate);
        }
        exp_chosen.conf = conf;
        std::cout << BLUE <<"pid:"<<pid<< "  speed : " << "   conf.fan_outs[0]:" << conf.fan_outs[0][0]
        << "   "<< 3600 / tc_speed.get_timer_second() << "/hour  " << RESET;
        tc_speed.synchronization();
        std::cout << MAGENTA << "  length:" << std::setw(4) << double(dataset.size()) / double(1000000) << "*10**6"
                  << "  root size:" << std::setw(10) << conf.root_fan_out << RESET << std::endl;
        auto index = new ThermaIndex::Index<KEY_TYPE, VALUE_TYPE>(conf, min_max.first, min_max.second);
//        tc.synchronization();
//        for (auto &i: dataset) {
//            index->add(i.first, i.second);
//        }
        index->bulk_load(dataset.begin(),dataset.end());
        auto memory = index->memory_occupied() / float(float(dataset.size()) *(sizeof(ThermaIndex::DataNode<KEY_TYPE,VALUE_TYPE>::slot_type )));
        tc.synchronization();
        VALUE_TYPE value;
        double range = std::max(1e-12, double(min_max.second - min_max.first));
        double bucket_cost_sum[ROUTE_TRAFFIC_SIZE]{};
        long long bucket_cnt[ROUTE_TRAFFIC_SIZE]{};
        for (auto &i: dataset) {
            long long prev_in = ThermaIndex::inner_cost;
            long long prev_lf = ThermaIndex::leaf_cost;
            if (!index->get_with_cost(i.first, value)) {
                std::cout << "get error:" << i.first << std::endl;
            }
            int b = std::max(0, std::min(ROUTE_TRAFFIC_SIZE - 1,
                    int((i.first - min_max.first) / range * ROUTE_TRAFFIC_SIZE)));
            bucket_cost_sum[b] += double(ThermaIndex::inner_cost - prev_in) * inner_cost_weight
                                + double(ThermaIndex::leaf_cost - prev_lf) * leaf_cost_weight;
            bucket_cnt[b]++;
        }
        double weighted_cost = 0.0;
        double weight_sum = 0.0;
        for (int b = 0; b < ROUTE_TRAFFIC_SIZE; ++b) {
            if (bucket_cnt[b] > 0) {
                double avg_b = bucket_cost_sum[b] / double(bucket_cnt[b]);
                weighted_cost += double(exp_chosen.route_traffic[b]) * avg_b;
                weight_sum += double(exp_chosen.route_traffic[b]);
            }
        }
        auto get_cost = float(weight_sum > 0.0
                ? (weighted_cost / weight_sum)
                : (double(ThermaIndex::inner_cost) * inner_cost_weight + double(ThermaIndex::leaf_cost) * leaf_cost_weight) / double(dataset.size()));
        exp_chosen.cost.memory = memory;
        exp_chosen.cost.get = get_cost;
        std::fwrite(&exp_chosen, sizeof(experience_t), 1, exp_file);
        delete index;
        std::cout <<RED<<"Cost:"<<exp_chosen.cost<<RESET<< "   memory:"<<ThermaIndex::node_memory_count<< std::endl;
    }
}


void
gen(RunningStatus* rs, int pid, int exp_batch) {
    GlobalController controller;
    auto file_num = rs->exp_num++;
    std::cout << "file num : " << file_num << std::endl;
    if (!access((experience_father_path + std::to_string(file_num) + ".exp").c_str(), F_OK)) {
        throw MyException("file exist !");
    }
    auto file = std::fopen((experience_father_path + std::to_string(file_num) + ".exp").c_str(), "w");
    controller.load_in();
    gen_exp(controller, file, exp_batch, rs->random_rate, pid);
    std::fclose(file);
}
