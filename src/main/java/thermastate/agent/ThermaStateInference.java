/*
 * Copyright (c) 2025-2026 ADA Lab, Soochow University
 */

package thermastate.agent;

import com.sun.jna.Library;
import com.sun.jna.Native;
import com.sun.jna.Pointer;

/**
 * JNA mapping to the native thermastate_inference shared library.
 *
 * The native library wraps Global_Q_network + RewardScalar + LeafAgent,
 * compiled from ThermaIndex/index/workspace/inference_bridge.cpp.
 *
 * <p>Loading is lazy and optional — when the native library is not available
 * (e.g. on Windows without a compiled DLL), {@link #isAvailable()} returns
 * false and callers should fall back to heuristic tree construction.
 */
public interface ThermaStateInference extends Library {

    /** Lazy singleton — null when the native library cannot be loaded. */
    static ThermaStateInference instance() {
        return Holder.INSTANCE;
    }

    /** True when the native inference library was loaded successfully. */
    static boolean isAvailable() {
        return Holder.INSTANCE != null;
    }

    /** Holder class defers loading until first access. */
    final class Holder {
        static final ThermaStateInference INSTANCE = load();

        private static ThermaStateInference load() {
            try {
                String path = System.getProperty("thermastate.lib.path");
                if (path != null && !path.isEmpty()) {
                    return Native.load(path, ThermaStateInference.class);
                }
                return Native.load("thermastate_inference", ThermaStateInference.class);
            } catch (UnsatisfiedLinkError e) {
                System.err.println("[ThermaState] native inference library not available: "
                    + e.getMessage());
                System.err.println("[ThermaState] Agent-driven tree planning disabled; "
                    + "will use heuristic fallback.");
                return null;
            }
        }
    }

    /** Load model and scalar from files. Returns opaque handle; null on failure. */
    Pointer thermastate_load(String modelPath, String scalarPath);

    /**
     * Batch inference (paper 4-feature state s_R = [PDF, |D|, r, b_im]).
     *
     * @param handle          opaque native handle
     * @param pdf             packed float[batch * 16384]
     * @param dataSize        float[batch]  data_size per candidate
     * @param routeTraffic    packed float[batch * 64]
     * @param branchImbalance packed float[batch * 64]
     * @param rootFanout      float[batch]  root_fanout per candidate
     * @param innerFanout     packed float[batch * INNER_FANOUT_SIZE]
     * @param batchSize       number of candidates
     * @param output          float[batch * 2] interleaved normalized (c_hat_m, c_hat_q)
     * @return 0 on success, -1 on error
     */
    int thermastate_predict_v2(Pointer handle,
                               float[] pdf,
                               float[] dataSize,
                               float[] routeTraffic,
                               float[] branchImbalance,
                               float[] rootFanout,
                               float[] innerFanout,
                               int batchSize,
                               float[] output);

    /**
     * Batch inference — legacy 2-feature wrapper (defaults r=uniform, b_im=0).
     */
    int thermastate_predict(Pointer handle,
                            float[] pdf,
                            float[] dataSize,
                            float[] rootFanout,
                            float[] innerFanout,
                            int batchSize,
                            float[] output);

    /**
     * Run GA search for the optimal Configuration using the 4-feature Route Agent state
     * s_R = [PDF, |D|, r, b_im] in Welford-normalized cost space (paper Eq. 8-9).
     *
     * @param handle          opaque native handle
     * @param pdf             float[16384] data distribution (PDF)
     * @param dataSize        dataset size in records
     * @param routeTraffic    float[64] normalized routing traffic vector r (nullable)
     * @param branchImbalance float[64] branch imbalance vector b_im (nullable)
     * @param outRootFanout   float[1]  receives best root_fanout p_0
     * @param outInnerFanout  float[INNER_FANOUT_SIZE] receives best M^f matrix
     * @return 0 on success, -1 on error
     */
    int thermastate_search_v2(Pointer handle,
                              float[] pdf,
                              float dataSize,
                              float[] routeTraffic,
                              float[] branchImbalance,
                              float[] outRootFanout,
                              float[] outInnerFanout);

    /**
     * Run GA search — legacy 2-feature wrapper.
     */
    int thermastate_search(Pointer handle,
                           float[] pdf,
                           float dataSize,
                           float[] outRootFanout,
                           float[] outInnerFanout);

    /** Release native resources. */
    void thermastate_free(Pointer handle);

    // ── Leaf Agent (temperature-aware leaf type decision) ─────────

    /** Load LeafAgentNetwork from leaf_agent.pt. */
    Pointer thermastate_leaf_agent_load(String modelPath);

    /**
     * Decide best leaf action given temperature state.
     * @param handle     native handle
     * @param pdf        float[1024] local data distribution
     * @param dataCount  number of keys in region
     * @param fr         read frequency [0,1]
     * @param fw         write frequency [0,1]
     * @param outResult  float[3]: [0]=isLeaf(1/0), [1]=value, [2]=Q_value
     */
    int thermastate_leaf_agent_decide(Pointer handle,
                                       float[] pdf,
                                       float dataCount,
                                       float fr,
                                       float fw,
                                       float[] outResult);

    void thermastate_leaf_agent_free(Pointer handle);

    // ── Tree Plan (LeafAgent-powered recursive planner) ───────────

    /** Create tree-planning handle. modelPath="" for heuristic-only. */
    Pointer thermastate_plan_create(String modelPath,
                                     float[] fanoutTable,  // [256] or null
                                     float rootFanout,
                                     double globalLo,
                                     double globalHi,
                                     float fr,
                                     float fw);

    /**
     * Generate complete tree plan.
     *
     * One int32 per node: bit 16 = is_leaf, low 16 bits = leaf type or fanout.
     * outOffsets are node-indexed.
     *
     * @return actual node count, or -1 on error
     */
    int thermastate_plan_generate(Pointer handle,
                                   float[] pdfs,
                                   int[] dataCounts,
                                   double[] lowers,
                                   double[] uppers,
                                   int numBuckets,
                                   int[] outPlan,       // [maxPlanNodes] one int32 per node
                                   int maxPlanNodes,
                                   int[] outOffsets);    // [numBuckets * 2]

    void thermastate_plan_free(Pointer handle);
}
