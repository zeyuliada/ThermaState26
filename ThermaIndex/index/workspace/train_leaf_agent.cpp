/*
 * Copyright (c) 2025-2026 ADA Lab, Soochow University
 */

/**
 * Train LeafAgentNetwork strictly following Paper Sec. III-C2:
 *
 *   State:   s_L^(t) = [PDF_t(1024), |D_t|(1), fr_t(1), fw_t(1)]
 *   Actions: A_L = {0:Cold, 1:HotRead, 2:HotWrite} U {3..10: expand(2^1..2^8)}
 *   Cost normalization (Eq. 8):
 *     c_hat = c / sqrt(sigma^2 + eps), online Welford variance per cost stream (q, u, m)
 *   Reward (Eq. 11):
 *     r_L^(t) = -(fr_t * C_hat_q + fw_t * C_hat_u + lambda * C_hat_m),  lambda = 0.5
 *   Recursive DQN target (Eq. 12):
 *     - Leaf action (0..2):   y_t = r_L^(t)
 *     - Expand action (3..10):
 *         y_t = r_L^(t) + gamma * sum_{z=1}^{xi_i} w_z * max_{a'} Q^-(s_L^(t+1,z), a')
 *       where gamma = 0.97, w_z = |D_z| / |D_t|, Q^- is the periodic target network.
 *   Loss:
 *     Masked MSE over valid actions only (invalid actions masked to 0, never -1e9).
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

#include "../include/Parameter.h"
#include "../../include/DataSet.hpp"
#include "../include/Index.hpp"
#include "../include/RL_network.hpp"

#undef  BATCH_SIZE
#define BATCH_SIZE 64
#define REPLAY_CAPACITY 4096
#define MAX_TREES 100
#define SAMPLES_PER_TREE 40
#define TARGET_SYNC_STEPS 50

#define LEAF_QUERY_OPS 500
#define LEAF_WRITE_OPS 200

static constexpr float LEAF_LAMBDA = 0.5f;     // paper Eq. (11): lambda = 0.5
static constexpr float LEAF_GAMMA  = 0.97f;    // paper Sec. IV-A: gamma = 0.97
static constexpr double LEAF_WELFORD_EPS = 1e-6;

// ── Online 3-stream Welford Variance Scaler (Paper Eq. 8) ────────

struct WelfordCostScaler3 {
    double count[3]{0.0, 0.0, 0.0};
    double mean[3]{0.0, 0.0, 0.0};
    double M2[3]{0.0, 0.0, 0.0};

    void update_one(int idx, double x) {
        if (!std::isfinite(x)) return;
        count[idx] += 1.0;
        double delta = x - mean[idx];
        mean[idx] += delta / count[idx];
        double delta2 = x - mean[idx];
        M2[idx] += delta * delta2;
    }

    void update(float cq, float cu, float cm) {
        update_one(0, cq);
        update_one(1, cu);
        update_one(2, cm);
    }

    double variance(int idx) const {
        if (count[idx] <= 1.0) return 1.0;
        double v = M2[idx] / (count[idx] - 1.0);
        return std::max(v, LEAF_WELFORD_EPS);
    }

    float scale(int idx, float c) const {
        return float(double(c) / std::sqrt(variance(idx) + LEAF_WELFORD_EPS));
    }

    void save(const std::string& path) const {
        std::ofstream f(path);
        f << std::setprecision(18);
        for (int i = 0; i < 3; ++i) f << count[i] << " " << mean[i] << " " << M2[i] << "\n";
    }

    bool load(const std::string& path) {
        if (!IsFileExist(path.c_str())) return false;
        std::ifstream f(path);
        for (int i = 0; i < 3; ++i) {
            if (!(f >> count[i] >> mean[i] >> M2[i])) return false;
        }
        return true;
    }
};

// ── Synthetic (fr, fw) workload profiles ─────────────────────────

struct SynthWL { float fr; float fw; };

static SynthWL gen_fr_fw(int idx) {
    switch (idx % 6) {
        case 0: return {float(0.85 + random_u_0_1() * 0.14), float(0.01 + random_u_0_1() * 0.05)}; // hot read
        case 1: return {float(0.70 + random_u_0_1() * 0.20), float(0.05 + random_u_0_1() * 0.15)}; // read-leaning
        case 2: return {float(0.05 + random_u_0_1() * 0.15), float(0.70 + random_u_0_1() * 0.25)}; // write-leaning
        case 3: return {float(0.01 + random_u_0_1() * 0.05), float(0.85 + random_u_0_1() * 0.14)}; // hot write
        case 4: return {float(0.35 + random_u_0_1() * 0.30), float(0.35 + random_u_0_1() * 0.30)}; // mixed
        default:return {float(random_u_0_1() * 0.03),        float(random_u_0_1() * 0.03)};        // cold
    }
}

// ── Skewed query/update index generation ─────────────────────────

static std::vector<int> gen_access_indices(int n, int data_size, float skew) {
    std::vector<int> idx(n);
    if (data_size <= 1) {
        std::fill(idx.begin(), idx.end(), 0);
        return idx;
    }
    if (skew < 0.05f) {
        for (int i = 0; i < n; ++i) idx[i] = int(e() % data_size);
    } else {
        double alpha = std::max(0.3, double(skew));
        for (int i = 0; i < n; ++i) {
            int j = int(data_size * std::pow(random_u_0_1(), 1.0 / alpha));
            if (j < 0) j = 0;
            if (j >= data_size) j = data_size - 1;
            idx[i] = j;
        }
    }
    return idx;
}

// ── Raw 3-tuple cost measurement for ALL 3 leaf types ────────────

struct LeafRawCost {
    float c_q;  // query cost per lookup
    float c_u;  // update/insert cost per write
    float c_m;  // memory cost per entry (normalized by slot_type size)
};

template<typename KT, typename VT>
static LeafRawCost measure_leaf_raw_cost(
    int action,
    const std::vector<std::pair<KT, VT>>& data,
    double lo, double hi,
    float fr, float fw) {

    const int ds = (int)data.size();
    const float slot_bytes = float(sizeof(typename ThermaIndex::DataNode<KT, VT>::slot_type));
    const float qskew = std::max(fr, fw);
    const int n_read  = std::min(LEAF_QUERY_OPS, std::max(32, ds));
    const int n_write = std::min(LEAF_WRITE_OPS, std::max(16, ds / 2));

    auto r_idx = gen_access_indices(n_read, ds, qskew);
    auto w_idx = gen_access_indices(n_write, ds, qskew);
    double range = std::max(1e-9, hi - lo);
    double eps_step = range / double(std::max(1000, ds * 10));

    auto last_mem = ThermaIndex::node_memory_count;

    if (action == 0) {
        // ColdLeaf: compact B+tree
        int cap = std::max(DATA_NODE_SIZE, ds);
        auto leaf = ThermaIndex::ColdLeaf<KT, VT>::new_segment(cap, lo, hi);
        leaf->bulk_load(data.begin(), data.end());

        ThermaIndex::leaf_cost = 0;
        for (int i = 0; i < n_read; ++i) {
            leaf->find_with_cost(data[r_idx[i]].first);
        }
        float cq = float(ThermaIndex::leaf_cost) / float(n_read);

        ThermaIndex::leaf_cost = 0;
        for (int i = 0; i < n_write; ++i) {
            const auto& kv = data[w_idx[i]];
            // Mix 50% new key inserts + 50% in-place updates
            KT wk = (i & 1) ? kv.first : (kv.first + eps_step * (i + 1));
            leaf->insert_with_cost(wk, kv.second);
        }
        float cu = float(ThermaIndex::leaf_cost) / float(n_write);

        float cm = float(ThermaIndex::node_memory_count - last_mem) / slot_bytes / float(std::max(1, ds));
        ThermaIndex::ColdLeaf<KT, VT>::delete_segment(leaf);
        return {cq, cu, cm};
    }

    if (action == 1) {
        // HotReadLeaf: dense sorted array (1.05x) + linear model + shift on insert
        int cap = std::max(DATA_NODE_SIZE, int(ds * 1.05f) + n_write + 4);
        auto leaf = ThermaIndex::HotReadLeaf<KT, VT>::new_segment(cap, lo, hi);
        for (const auto& kv : data) {
            int pos = leaf->find_insert(kv.first);
            if (pos >= 0) {
                leaf->array[pos] = kv;
                ++leaf->size;
            }
        }

        ThermaIndex::leaf_cost = 0;
        for (int i = 0; i < n_read; ++i) {
            leaf->find_with_cost(data[r_idx[i]].first);
        }
        float cq = float(ThermaIndex::leaf_cost) / float(n_read);

        ThermaIndex::leaf_cost = 0;
        for (int i = 0; i < n_write; ++i) {
            const auto& kv = data[w_idx[i]];
            KT wk = (i & 1) ? kv.first : (kv.first + eps_step * (i + 1));
            leaf->insert_with_cost(wk, kv.second);
        }
        float cu = float(ThermaIndex::leaf_cost) / float(n_write);

        float cm = float(ThermaIndex::node_memory_count - last_mem) / slot_bytes / float(std::max(1, ds));
        ThermaIndex::HotReadLeaf<KT, VT>::delete_segment(leaf);
        return {cq, cu, cm};
    }

    if (action == 2) {
        // HotWriteLeaf: slack array (1.3x) + linear model + O(1) chained overflow
        int cap = std::max(DATA_NODE_SIZE, int(ds * 1.3f) + 16);
        auto leaf = ThermaIndex::HotWriteLeaf<KT, VT>::new_segment(cap, lo, hi);
        for (const auto& kv : data) {
            int pos = leaf->find_insert(kv.first);
            if (pos >= 0) {
                leaf->array[pos] = kv;
                ++leaf->size;
            }
        }

        // Measure writes first (creates realistic overflow chains), then measure reads
        ThermaIndex::leaf_cost = 0;
        for (int i = 0; i < n_write; ++i) {
            const auto& kv = data[w_idx[i]];
            KT wk = (i & 1) ? kv.first : (kv.first + eps_step * (i + 1));
            leaf->insert_with_cost(wk, kv.second);
        }
        float cu = float(ThermaIndex::leaf_cost) / float(n_write);

        ThermaIndex::leaf_cost = 0;
        for (int i = 0; i < n_read; ++i) {
            leaf->find_with_cost(data[r_idx[i]].first);
        }
        float cq = float(ThermaIndex::leaf_cost) / float(n_read);

        float cm = float(ThermaIndex::node_memory_count - last_mem) / slot_bytes / float(std::max(1, ds));
        ThermaIndex::HotWriteLeaf<KT, VT>::delete_segment(leaf);
        return {cq, cu, cm};
    }

    return {1e6f, 1e6f, 1e6f};
}

// ── Paper Eq. (11): r_L = -(fr * C_hat_q + fw * C_hat_u + lambda * C_hat_m) ──

static float compute_leaf_reward(const WelfordCostScaler3& scaler,
                                 const LeafRawCost& raw,
                                 float fr, float fw) {
    float cq_hat = scaler.scale(0, raw.c_q);
    float cu_hat = scaler.scale(1, raw.c_u);
    float cm_hat = scaler.scale(2, raw.c_m);
    return -(fr * cq_hat + fw * cu_hat + LEAF_LAMBDA * cm_hat);
}

// ── Target Network Synchronization (Q^- <- Q) ───────────────────

static void sync_target_network(LeafAgentNetwork& target, const LeafAgentNetwork& src) {
    torch::NoGradGuard no_grad;
    auto tgt_params = target.named_parameters();
    for (const auto& kv : src.named_parameters()) {
        tgt_params[kv.key()].copy_(kv.value());
    }
    auto tgt_bufs = target.named_buffers();
    for (const auto& kv : src.named_buffers()) {
        tgt_bufs[kv.key()].copy_(kv.value());
    }
}

// ── Evaluate ALL valid actions using Paper Eq. (11) & Eq. (12) ───

template<typename KT, typename VT>
static void build_dqn_targets(
    LeafAgentNetwork& target_net,
    WelfordCostScaler3& scaler,
    const std::vector<std::pair<KT, VT>>& data,
    const std::vector<float>& pdf,
    double lo, double hi,
    float fr, float fw,
    float* q_target,     // out[11]
    float* valid_mask) { // out[11]: 1.0 for valid action, 0.0 for invalid

    const int ds = (int)data.size();
    const float slot_bytes = float(sizeof(typename ThermaIndex::DataNode<KT, VT>::slot_type));
    auto valid = get_valid_actions(ds);

    for (int i = 0; i < 11; ++i) {
        q_target[i] = 0.0f;
        valid_mask[i] = 0.0f;
    }

    for (int ai : valid) {
        valid_mask[ai] = 1.0f;
        bool is_leaf;
        int val;
        decode_action(ai, is_leaf, val);

        if (is_leaf) {
            // Terminal leaf action: y_t = r_L^(t)
            LeafRawCost raw = measure_leaf_raw_cost<KT, VT>(ai, data, lo, hi, fr, fw);
            scaler.update(raw.c_q, raw.c_u, raw.c_m);
            q_target[ai] = compute_leaf_reward(scaler, raw, fr, fw);
        } else {
            // Expansion action b_i -> fanout = xi_i = 2^i:
            // Paper Eq. (12): y_t = r_L^(t) + gamma * sum_z w_z * max_{a'} Q^-(s_z, a')
            int fanout = val;
            auto last_mem = ThermaIndex::node_memory_count;
            auto inner = ThermaIndex::InnerNode<KT, VT>::new_segment(fanout, lo, hi);
            float inner_mem = float(ThermaIndex::node_memory_count - last_mem)
                              / slot_bytes / float(std::max(1, ds));

            LeafRawCost inner_raw{float(inner_cost_weight), float(inner_cost_weight), inner_mem};
            scaler.update(inner_raw.c_q, inner_raw.c_u, inner_raw.c_m);
            float r_immediate = compute_leaf_reward(scaler, inner_raw, fr, fw);

            auto splits = ThermaIndex::split_dataset<KT, VT>(data.begin(), data.end(), inner);
            ThermaIndex::InnerNode<KT, VT>::delete_segment(inner);

            // Gather all non-empty children for one batched Q^- evaluation
            std::vector<std::vector<float>> child_pdfs;
            std::vector<int> child_counts;
            child_pdfs.reserve(fanout);
            child_counts.reserve(fanout);

            for (int ci = 0; ci < fanout && ci < (int)splits.size(); ++ci) {
                int cs = splits[ci].first.first;
                int ce = splits[ci].first.second;
                if (ce <= cs) continue;
                int c_ds = ce - cs;
                double clo = splits[ci].second.first;
                double chi = splits[ci].second.second;
                auto c_pdf = get_pdf<KT, VT>(data.begin() + cs, data.begin() + ce,
                                             clo, chi, SMALL_PDF_SIZE);
                child_pdfs.push_back(std::move(c_pdf));
                child_counts.push_back(c_ds);
            }

            float bootstrap_value = 0.0f;
            int n_children = (int)child_counts.size();
            if (n_children > 0) {
                auto c_pdf_t  = torch::zeros({n_children, SMALL_PDF_SIZE});
                auto c_size_t = torch::zeros({n_children, 1});
                auto c_fr_t   = torch::full({n_children, 1}, fr);
                auto c_fw_t   = torch::full({n_children, 1}, fw);

                auto pp = c_pdf_t.data_ptr<float>();
                auto sp = c_size_t.data_ptr<float>();
                for (int ci = 0; ci < n_children; ++ci) {
                    std::copy(child_pdfs[ci].begin(), child_pdfs[ci].end(), pp);
                    pp += SMALL_PDF_SIZE;
                    *sp++ = float(child_counts[ci]);
                }

                torch::Tensor q_next;
                {
                    torch::NoGradGuard no_grad;
                    target_net.eval();
                    q_next = target_net.forward(
                        c_pdf_t.to(GPU_DEVICE),
                        c_size_t.to(GPU_DEVICE),
                        c_fr_t.to(GPU_DEVICE),
                        c_fw_t.to(GPU_DEVICE)).to(CPU_DEVICE);
                }

                auto q_acc = q_next.accessor<float, 2>();
                for (int ci = 0; ci < n_children; ++ci) {
                    int c_ds = child_counts[ci];
                    float w_z = float(c_ds) / float(ds);
                    auto c_valid = get_valid_actions(c_ds);
                    float max_q = -std::numeric_limits<float>::infinity();
                    for (int ca : c_valid) {
                        if (q_acc[ci][ca] > max_q) max_q = q_acc[ci][ca];
                    }
                    if (std::isfinite(max_q)) {
                        bootstrap_value += w_z * max_q;
                    }
                }
            }

            q_target[ai] = r_immediate + LEAF_GAMMA * bootstrap_value;
        }
    }
}

// ── Replay Buffer & Masked Loss Training ────────────────────────

struct Sample {
    float pdf[SMALL_PDF_SIZE];
    float data_size;
    float fr;
    float fw;
    float q_target[11];
    float valid_mask[11];
};

static float train_step_masked(LeafAgentNetwork& net,
                               torch::optim::Adam& opt,
                               const std::deque<Sample>& replay,
                               int batch_size) {
    int n = (int)replay.size();
    int bs = std::min(batch_size, n);
    if (bs <= 0) return 0.0f;

    auto pdf_t  = torch::zeros({bs, SMALL_PDF_SIZE});
    auto size_t = torch::zeros({bs, 1});
    auto fr_t   = torch::zeros({bs, 1});
    auto fw_t   = torch::zeros({bs, 1});
    auto tgt_t  = torch::zeros({bs, 11});
    auto msk_t  = torch::zeros({bs, 11});

    auto pp = pdf_t.data_ptr<float>();
    auto sp = size_t.data_ptr<float>();
    auto fp = fr_t.data_ptr<float>();
    auto wp = fw_t.data_ptr<float>();
    auto tp = tgt_t.data_ptr<float>();
    auto mp = msk_t.data_ptr<float>();

    for (int i = 0; i < bs; ++i) {
        const auto& s = replay[e() % n];
        std::copy(s.pdf, s.pdf + SMALL_PDF_SIZE, pp); pp += SMALL_PDF_SIZE;
        *sp++ = s.data_size;
        *fp++ = s.fr;
        *wp++ = s.fw;
        std::copy(s.q_target, s.q_target + 11, tp);     tp += 11;
        std::copy(s.valid_mask, s.valid_mask + 11, mp); mp += 11;
    }

    pdf_t  = pdf_t.to(GPU_DEVICE);
    size_t = size_t.to(GPU_DEVICE);
    fr_t   = fr_t.to(GPU_DEVICE);
    fw_t   = fw_t.to(GPU_DEVICE);
    tgt_t  = tgt_t.to(GPU_DEVICE);
    msk_t  = msk_t.to(GPU_DEVICE);

    net.train();
    opt.zero_grad();
    auto pred = net.forward(pdf_t, size_t, fr_t, fw_t);
    // Masked Huber (Smooth-L1) loss over valid actions ONLY (invalid actions zero-weighted)
    auto diff = pred - tgt_t;
    auto abs_d = diff.abs();
    auto huber = torch::where(abs_d < 1.0f, 0.5f * diff * diff, abs_d - 0.5f);
    auto elem_loss = huber * msk_t;
    auto loss = elem_loss.sum() / msk_t.sum().clamp_min(1.0f);
    loss.backward();
    torch::nn::utils::clip_grad_norm_(net.parameters(), 10.0);
    opt.step();

    return loss.item<float>();
}

// ── Main ────────────────────────────────────────────────────────

static std::string ckpt_path()   { return model_father_path + "leaf_agent.pt"; }
static std::string optim_path()  { return model_father_path + "leaf_agent_optim.pt"; }
static std::string scalar_path() { return model_father_path + "leaf_agent_scalar.pt"; }

// LibTorch keeps a loaded .pt mapped, and /mnt/f (drvfs) rejects replacing that file.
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

int main() {
    std::cout.setf(std::ios::unitbuf);
    torch::set_num_threads(1);

    auto net = std::make_shared<LeafAgentNetwork>();
    auto target_net = std::make_shared<LeafAgentNetwork>();
    net->to(GPU_DEVICE);
    target_net->to(GPU_DEVICE);
    net->train();
    target_net->eval();

    auto opt = torch::optim::Adam(net->parameters(), torch::optim::AdamOptions(train_lr).weight_decay(train_wd));
    WelfordCostScaler3 scaler;

    if (IsFileExist(ckpt_path().c_str())) {
        torch::load(net, ckpt_path());
        net->to(GPU_DEVICE);
        if (IsFileExist(optim_path().c_str())) {
            torch::load(opt, optim_path());
        }
        scaler.load(scalar_path());
        std::cout << "[Resume] Loaded leaf_agent.pt + optimizer + Welford scalar" << std::endl;
    }
    sync_target_network(*target_net, *net);

    auto names = scanFiles(data_father_path);
    struct DS { std::string name; int fd; size_t sz; };
    std::vector<DS> dss;
    for (auto& nm : names) {
        std::string fp = data_father_path + nm;
        int fd = open(fp.c_str(), O_RDONLY);
        if (fd < 0) continue;
        size_t s = lseek(fd, 0, SEEK_END) / sizeof(std::pair<KEY_TYPE, VALUE_TYPE>);
        if (s >= 10000) dss.push_back({nm, fd, s});
        else close(fd);
    }
    if (dss.empty()) {
        std::cerr << "No datasets found in " << data_father_path << std::endl;
        return 1;
    }
    std::cout << "[Data] " << dss.size() << " datasets loaded." << std::endl;

    std::deque<Sample> replay;
    int total_samples = 0;
    int grad_steps = 0;

    for (int tid = 0; tid < MAX_TREES; ++tid) {
        auto& ds = dss[tid % dss.size()];
        int len = std::max(10000, std::min(50000, int(ds.sz * random_u_0_1_skew(0.3f))));
        int start = int(e() % std::max<size_t>(1, ds.sz - len));

        using KV = std::pair<KEY_TYPE, VALUE_TYPE>;
        std::vector<KV> data(len);
        pread(ds.fd, data.data(), len * sizeof(KV), start * sizeof(KV));
        std::sort(data.begin(), data.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        auto ue = std::unique(data.begin(), data.end(),
                              [](const auto& a, const auto& b) { return a.first == b.first; });
        data.erase(ue, data.end());
        if ((int)data.size() < 2000) continue;

        for (int si = 0; si < SAMPLES_PER_TREE; ++si) {
            // Log-uniform region size in [32, 20000] so the agent learns BOTH
            // small-region leaf specialization (Cold/HR/HW) and large-region expansion.
            double u = random_u_0_1();
            int sub_l = int(std::round(std::exp(std::log(32.0) + u * (std::log(20000.0) - std::log(32.0)))));
            sub_l = std::max(32, std::min((int)data.size(), sub_l));
            int max_start = std::max(1, (int)data.size() - sub_l);
            int sub_s = int(e() % max_start);

            std::vector<KV> sub(data.begin() + sub_s, data.begin() + sub_s + sub_l);
            double lo = sub.front().first;
            double hi = sub.back().first;
            if (hi <= lo) continue;

            auto pdf = get_pdf<KEY_TYPE, VALUE_TYPE>(sub.begin(), sub.end(), lo, hi, SMALL_PDF_SIZE);

            Sample sp{};
            std::copy(pdf.begin(), pdf.end(), sp.pdf);
            sp.data_size = float(sub.size());
            auto wl = gen_fr_fw(total_samples);
            sp.fr = wl.fr;
            sp.fw = wl.fw;

            build_dqn_targets<KEY_TYPE, VALUE_TYPE>(
                *target_net, scaler, sub, pdf, lo, hi, sp.fr, sp.fw,
                sp.q_target, sp.valid_mask);

            if ((int)replay.size() >= REPLAY_CAPACITY) replay.pop_front();
            replay.push_back(sp);
            ++total_samples;

            // Train once replay buffer has enough diverse samples
            if ((int)replay.size() >= BATCH_SIZE) {
                float loss = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    loss = train_step_masked(*net, opt, replay, BATCH_SIZE);
                    ++grad_steps;
                    if (grad_steps % TARGET_SYNC_STEPS == 0) {
                        sync_target_network(*target_net, *net);
                    }
                }
                if (grad_steps % 40 == 0) {
                    std::cout << "  [train] step=" << grad_steps
                              << " samples=" << total_samples
                              << " loss=" << loss
                              << " std=(q:" << std::sqrt(scaler.variance(0))
                              << ", u:" << std::sqrt(scaler.variance(1))
                              << ", m:" << std::sqrt(scaler.variance(2)) << ")"
                              << std::endl;
                }
            }
        }

        if (tid % 5 == 0 && tid > 0) {
            net->to(CPU_DEVICE);
            save_replacing(net, ckpt_path());
            save_replacing(opt, optim_path());
            scaler.save(scalar_path());
            net->to(GPU_DEVICE);
            std::cout << "[Save] tree=" << tid
                      << " samples=" << total_samples
                      << " steps=" << grad_steps << std::endl;
        }
    }

    net->to(CPU_DEVICE);
    save_replacing(net, ckpt_path());
    save_replacing(opt, optim_path());
    scaler.save(scalar_path());
    std::cout << "[Done] total_samples=" << total_samples
              << " grad_steps=" << grad_steps << std::endl;
    return 0;
}
