/*
 * Copyright (c) 2025-2026 ADA Lab, Soochow University
 */

package thermastate.agent;

import com.sun.jna.Pointer;

/**
 * Wraps the native tree-plan generator (Route Agent + Leaf Agent).
 *
 * One JNA call per bulkLoad: send PDF+count per root bucket,
 * receive the full tree structure packed as int32[] (8 nodes per int).
 *
 * Packed format: one int32 per node.
 *   bit 16 = is_leaf
 *   low 16 bits = leaf type (0 Cold, 1 HotRead, 2 HotWrite) or inner fanout
 */
public final class TreePlan implements AutoCloseable {

    public static final int SMALL_PDF_SIZE = LeafAgent.SMALL_PDF_SIZE; // 1024

    private static final int LEAF_BIT = 0x10000;

    /** A single node in the tree plan. */
    public static final class Node {
        /** Leaf type when isLeaf; fanout when this is an inner node. */
        public final int action;
        public final boolean isLeaf;

        Node(int action, boolean isLeaf) {
            this.action = action;
            this.isLeaf = isLeaf;
        }

        public static Node leaf(int type) { return new Node(type, true); }

        public static Node inner(int fanout) { return new Node(fanout, false); }

        /** Valid when isLeaf. 0=Cold, 1=HotRead, 2=HotWrite. */
        public int leafType() { return action; }

        /** Valid when !isLeaf. */
        public int fanout() { return action; }

        @Override
        public String toString() {
            return isLeaf
                ? ("Leaf(" + (action == 0 ? "Cold" : action == 1 ? "HotRead" : "HotWrite") + ")")
                : ("Inner(fanout=" + fanout() + ")");
        }
    }

    /** Per-bucket descriptor: where its subtree starts in the node array. */
    public static final class Bucket {
        public final int offset;  // start index in nodes[]
        public final int count;   // number of nodes for this bucket

        Bucket(int offset, int count) { this.offset = offset; this.count = count; }
    }

    private final ThermaStateInference lib;
    private final Pointer handle;
    private final int rootFanout;
    public final Node[] nodes;
    public final Bucket[] buckets;

    private TreePlan(ThermaStateInference lib, Pointer handle,
                     int rootFanout, Node[] nodes, Bucket[] buckets) {
        this.lib = lib;
        this.handle = handle;
        this.rootFanout = rootFanout;
        this.nodes = nodes;
        this.buckets = buckets;
    }

    public int rootFanout() { return rootFanout; }

    private static Node[] unpack(int[] packed, int totalNodes) {
        Node[] nodes = new Node[totalNodes];
        for (int i = 0; i < totalNodes; i++) {
            int word = packed[i];
            nodes[i] = new Node(word & 0xFFFF, (word & LEAF_BIT) != 0);
        }
        return nodes;
    }

    /**
     * Generate a tree plan for a set of root buckets.
     *
     * @param modelPath   path to leaf_agent.pt, or "" for heuristic-only
     * @param fanoutTable float[256] Route Agent inner fanout table, or null for defaults
     * @param pdfs        float[numBuckets * SMALL_PDF_SIZE] one PDF per bucket
     * @param dataCounts  int[numBuckets] data count per bucket
     * @param lowers      double[numBuckets] lower bound per bucket
     * @param uppers      double[numBuckets] upper bound per bucket
     * @param globalLo    global key space lower bound
     * @param globalHi    global key space upper bound
     * @param fr          read frequency  [0,1] (0.5 for bulk load)
     * @param fw          write frequency [0,1] (0.5 for bulk load)
     * @param maxNodes    safety limit on output nodes
     */
    public static TreePlan generate(
            String modelPath,
            float[] fanoutTable,
            float rootFanout,
            float[] pdfs,
            int[] dataCounts,
            double[] lowers,
            double[] uppers,
            double globalLo,
            double globalHi,
            float fr, float fw,
            int maxNodes) {

        ThermaStateInference lib = ThermaStateInference.instance();
        if (lib == null) return null;
        Pointer handle = lib.thermastate_plan_create(
            modelPath, fanoutTable, rootFanout, globalLo, globalHi, fr, fw);
        if (handle == null) throw new RuntimeException("thermastate_plan_create failed");

        int numBuckets = dataCounts.length;
        int[] packed = new int[maxNodes];
        int[] offsets = new int[numBuckets * 2];

        int nNodes = lib.thermastate_plan_generate(
            handle, pdfs, dataCounts, lowers, uppers,
            numBuckets, packed, maxNodes, offsets);
        if (nNodes < 0) throw new RuntimeException("thermastate_plan_generate failed");

        Node[] nodes = unpack(packed, nNodes);

        Bucket[] buckets = new Bucket[numBuckets];
        for (int b = 0; b < numBuckets; b++)
            buckets[b] = new Bucket(offsets[b * 2], offsets[b * 2 + 1]);

        return new TreePlan(lib, handle, (int)rootFanout, nodes, buckets);
    }

    @Override
    public void close() {
        if (handle != null) lib.thermastate_plan_free(handle);
    }
}
