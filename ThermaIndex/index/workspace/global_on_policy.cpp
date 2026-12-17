/*
 * Copyright (c) 2025-2026 ADA Lab, Soochow University
 */

//
// Created by redamancyguy on 23-5-18.
//
#include <iostream>
#include <fstream>
#include <iomanip>
#include <cstdio>
#include "../../include/DEFINE.h"
#include "gen_exp.hpp"

static const double ROUTE_RATE_DISCOUNT = 0.9;
static const double ROUTE_RATE_STOP = 0.3;

static std::string schedule_path() {
    return model_father_path + "route_schedule.txt";
}

static bool load_schedule(double& random_rate, std::size_t& sample_count) {
    std::ifstream in(schedule_path());
    if (!in) return false;
    std::string key;
    double rate = 1;
    long long samples = 0;
    bool got_rate = false;
    while (in >> key) {
        if (key == "random_rate") {
            in >> rate;
            got_rate = true;
        } else if (key == "sample_count") {
            in >> samples;
        }
    }
    if (!got_rate || !(rate > 0.0) || !(rate <= 1.0)) return false;
    random_rate = rate;
    if (samples >= 0) sample_count = static_cast<std::size_t>(samples);
    return true;
}

static void save_schedule(double random_rate, std::size_t sample_count) {
    const std::string path = schedule_path();
    const std::string tmp = path + ".writing";
    {
        std::ofstream out(tmp);
        out << std::setprecision(17);
        out << "random_rate " << random_rate << "\n";
        out << "sample_count " << sample_count << "\n";
    }
    std::remove(path.c_str());
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::ofstream out(path);
        out << std::setprecision(17);
        out << "random_rate " << random_rate << "\n";
        out << "sample_count " << sample_count << "\n";
        std::remove(tmp.c_str());
    }
}

template<class T>
static void save_replacing(T& obj, const std::string& path) {
    const std::string tmp = path + ".writing";
    std::remove(tmp.c_str());
    torch::save(obj, tmp);
    std::remove(path.c_str());
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(path.c_str());
        torch::save(obj, path);
        std::remove(tmp.c_str());
    }
}

int main(int argc, char const *argv[]) {
    auto *rs = create_shared_memory<RunningStatus>();
    const std::size_t sample_batch = 10;
    std::size_t sample_count = 0;
    const bool resumed = load_schedule(rs->random_rate, sample_count);
    if (!resumed) rs->random_rate = 1;
    std::cout << "rs->random_rate:" << std::setprecision(10) << rs->random_rate
              << " sample_count:" << sample_count
              << (resumed ? " [resume schedule]" : " [fresh schedule]") << std::endl;
    // clear_exp(experience_father_path, scanFiles(experience_father_path));  // keep existing files
    rs->exp_num = max_exp_number(scanFiles(experience_father_path)) + 1;
    std::cout << "start_exp:" << rs->exp_num << std::endl;

    // Fresh runs build the first random pool. A resumed run already has it.
    if (!resumed) {
        const int initial_files = 10;
        std::cout << "Generating " << initial_files << " experience files in main process..." << std::endl;
        for (int i = 0; i < initial_files; i++) {
            gen(rs, 0, sample_batch);
        }
        std::cout << "Experience pool ready." << std::endl;
        save_schedule(rs->random_rate, sample_count);
    }

    break_times = 10;
    auto q_model = std::make_shared<Global_Q_network>(Global_Q_network());
    q_model->to(GPU_DEVICE);
    q_model->train();
    RewardScalar scalar(2);
    if (IsFileExist(q_model_path.c_str())) {
        try {
            torch::load(q_model, q_model_path);
            scalar.load(q_scalar_path);
            q_model->to(GPU_DEVICE);
            std::cout << "[Resume] Loaded AC_Q_Net.pt + Welford AC_Q_Scalar.pt" << std::endl;
        } catch (const std::exception& ex) {
            std::cout << "[Fresh] Incompatible existing checkpoint, starting from scratch: "
                      << ex.what() << std::endl;
        }
    }
    auto q_optimizer = torch::optim::Adam(q_model->parameters(),
                                          torch::optim::AdamOptions(train_lr).
                                                  weight_decay(train_wd));

    // One coverage pass: log-uniform |D| experiences, then fine-tune the
    // existing Q network. Does not rewrite route_schedule.txt.
    if (argc > 1 && std::string(argv[1]) == "cover") {
        const double saved_rate = rs->random_rate;
        rs->random_rate = 1;
        const int cover_files = 40;
        std::cout << "Coverage pass: " << cover_files * sample_batch
                  << " experiences, |D| log-uniform from 64" << std::endl;
        for (int i = 0; i < cover_files; i++) {
            gen(rs, 0, sample_batch);
        }
        rs->random_rate = saved_rate;
        const int rounds = 6;
        for (int round = 0; round < rounds; round++) {
            std::cout << "coverage train round " << (round + 1) << "/" << rounds << std::endl;
            training_Q(*q_model, scalar, q_optimizer);
            q_model->to(CPU_DEVICE);
            save_replacing(q_model, q_model_path);
            scalar.save(q_scalar_path);
            q_model->to(GPU_DEVICE);
        }
        std::cout << GREEN << "coverage training finished" << RESET << std::endl;
        return 0;
    }

    while (rs->random_rate > ROUTE_RATE_STOP) {
        std::cout << "random rate:" << "  " << std::setprecision(10)
                  << rs->random_rate << std::setprecision(6) << std::endl;
        if (sample_count + sample_batch + BATCH_SIZE < count_exp(scanFiles(experience_father_path))) {
            std::cout << "writing shared memory:" << rs->random_rate << std::endl;
            rs->random_rate *= ROUTE_RATE_DISCOUNT;
            sample_count += sample_batch;
            save_schedule(rs->random_rate, sample_count);
            training_Q(*q_model, scalar, q_optimizer);
            q_model->to(CPU_DEVICE);
            save_replacing(q_model, q_model_path);
            scalar.save(q_scalar_path);
            q_model->to(GPU_DEVICE);
            std::cout << GREEN << "Q finished:" << sample_count / sample_batch << RESET << std::endl;
            continue;
        }
        // Generate more experience in main process
        std::cout << "Generating more experience..." << std::endl;
        for (int i = 0; i < 10; i++) {
            gen(rs, 0, sample_batch);
        }
    }

    return 0;
}