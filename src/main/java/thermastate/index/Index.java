/*
 * Copyright (c) 2025-2026 ADA Lab, Soochow University
 */

package thermastate.index;

import java.io.PrintStream;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import com.sun.jna.Pointer;

import thermastate.agent.QNetwork;
import thermastate.agent.RouteAgent;
import thermastate.agent.ThermaStateInference;
import thermastate.agent.TreePlan;
import thermastate.monitor.TemperatureMonitor;
import thermastate.profile.StageTimer;
import thermastate.reorganizer.DriftDetector;
import thermastate.reorganizer.IntervalLock;

/**
 * Variable-depth learned index. Stores {@code double key → int bundleId} mappings.
 * Actual values live in {@code ValueBundleBlock<V>}; this tree stores only bundle IDs.
 *
 * Tree building: C++ recursively plans the complete tree using LeafAgentNetwork
 * (one JNA call), Java consumes the preorder PlanNode[] and inserts data.
 */
public class Index {

    private static final int PDF_SIZE = 1024;
    static final float DEFAULT_FR = 0.5f;
    static final float DEFAULT_FW = 0.5f;

    /** Hard ceiling on entries per leaf (incl. overflow chain). Above this the
     *  leaf is too large for its learned model / array layout, so the enclosing
     *  interval is forced through a LeafAgent-driven subtree reconstruction
     *  (split) instead of the unbounded {@link Leaf#expand()}. */
    public static final int MAX_LEAF_ENTRIES = 1024;

    private final double lower;
    private final double upper;
    private final Configuration conf;
    private volatile InnerNode root;
    private final Map<Integer, LeafType> regionLeafType;
    private final java.util.Set<Node> forcedRebuilds = java.util.concurrent.ConcurrentHashMap.newKeySet();
    private TemperatureMonitor monitor;
    private String modelPath;
    private String globalModelPath;
    private String globalScalarPath;
    /** Plan nodes at this depth and below are collapsed into one leaf. */
    private int maxBuildDepth = Integer.MAX_VALUE;
    private DriftDetector driftDetector;
    private IntervalLock intervalLock;
    /** Counts lookups so one in 1024 can split route cost. Single task thread. */
    private int profileTicks;

    public Index(Configuration conf, double lower, double upper) {
        this(conf, lower, upper, null);
    }

    public Index(Configuration conf, double lower, double upper,
                 Map<Integer, LeafType> regionLeafType) {
        this.conf = conf;
        this.lower = lower;
        this.upper = upper;
        this.regionLeafType = regionLeafType;
        int rootFanout = (int) conf.rootFanOut;
        this.root = InnerNode.create(rootFanout, lower, upper);
    }

    public void setModelPath(String path) { this.modelPath = path; }
    public String getModelPath() { return modelPath; }

    public void setMaxBuildDepth(int depth) {
        this.maxBuildDepth = Math.max(1, depth);
    }

    public void setGlobalModelPath(String qPath, String scalarPath) {
        this.globalModelPath = qPath;
        this.globalScalarPath = scalarPath;
    }

    /** Compute global PDF (16384-bin) for Route Agent. */
    static float[] computeGlobalPDF(List<IntEntry> sortedData,
                                     double kMin, double kMax, int pdfSize) {
        float[] pdf = new float[pdfSize];
        if (sortedData.isEmpty() || kMax <= kMin) return pdf;
        double total = 0.0;
        for (IntEntry e : sortedData) total += e.weight;
        if (total <= 0.0) return pdf;
        double range = kMax - kMin;
        for (IntEntry e : sortedData) {
            int bin = (int) (pdfSize * (e.key - kMin) / range);
            if (bin < 0) bin = 0;
            if (bin >= pdfSize) bin = pdfSize - 1;
            pdf[bin] += (float) (e.weight / total);
        }
        return pdf;
    }

    public void setMonitor(TemperatureMonitor monitor) { this.monitor = monitor; }
    public TemperatureMonitor getMonitor() { return monitor; }

    public void setDriftDetector(DriftDetector dd) { this.driftDetector = dd; }
    public DriftDetector getDriftDetector() { return driftDetector; }

    public void setIntervalLock(IntervalLock il) {
        this.intervalLock = il;
        if (il != null) registerIntervalRoots();
    }
    public IntervalLock getIntervalLock() { return intervalLock; }

    // ── Diagnostics: track which agents were used during bulkLoad ──

    private volatile boolean lastBulkLoadUsedRouteAgent;
    private volatile boolean lastBulkLoadUsedTreePlan;
    private volatile boolean lastBulkLoadUsedMonitorFreq;
    private volatile int lastBulkLoadHotRegions;
    private volatile int lastBulkLoadColdRegions;
    private volatile float[] lastRouteTraffic;
    private volatile float[] lastBranchImbalance;
    private volatile String lastBulkLoadSummary;

    public boolean lastBulkLoadUsedRouteAgent() { return lastBulkLoadUsedRouteAgent; }
    public boolean lastBulkLoadUsedTreePlan() { return lastBulkLoadUsedTreePlan; }
    public boolean lastBulkLoadUsedMonitorFreq() { return lastBulkLoadUsedMonitorFreq; }
    public int lastBulkLoadHotRegions() { return lastBulkLoadHotRegions; }
    public int lastBulkLoadColdRegions() { return lastBulkLoadColdRegions; }
    public float[] lastRouteTraffic() { return lastRouteTraffic; }
    public float[] lastBranchImbalance() { return lastBranchImbalance; }
    public String lastBulkLoadSummary() { return lastBulkLoadSummary; }

    /** Register all routing nodes in the tree with the IntervalLock. */
    private void registerIntervalRoots() {
        if (intervalLock == null) return;
        registerRoutingNodes(root);
    }

    /** Register all routing nodes in a subtree (e.g. after rebuild) with the IntervalLock. */
    public void registerSubtreeLocks(Node subtreeRoot) {
        if (intervalLock == null || subtreeRoot == null) return;
        registerRoutingNodes(subtreeRoot);
    }

    private void registerRoutingNodes(Node node) {
        if (node == null || !isRoutingNode(node)) return;
        intervalLock.register(node);
        int cap = node.capacity();
        for (int i = 0; i < cap; i++) {
            Node child = routingGetChild(node, i);
            if (child != null) registerRoutingNodes(child);
        }
    }

    /** Collect all routing nodes in a subtree in deterministic preorder (top-down, left-to-right). */
    public List<Node> collectRoutingNodesPreorder(Node subtreeRoot) {
        List<Node> out = new ArrayList<>();
        collectRoutingNodesPreorderRec(subtreeRoot, out);
        return out;
    }

    private void collectRoutingNodesPreorderRec(Node node, List<Node> out) {
        if (node == null || !isRoutingNode(node)) return;
        out.add(node);
        int cap = node.capacity();
        for (int i = 0; i < cap; i++) {
            Node child = routingGetChild(node, i);
            if (child != null && isRoutingNode(child)) {
                collectRoutingNodesPreorderRec(child, out);
            }
        }
    }

    /** Mark all routing nodes in a retired subtree so in-flight online ops retry from root. */
    public void markSubtreeRetired(Node subtreeRoot) {
        if (subtreeRoot == null || !isRoutingNode(subtreeRoot)) return;
        subtreeRoot.markRetired();
        int cap = subtreeRoot.capacity();
        for (int i = 0; i < cap; i++) {
            Node child = routingGetChild(subtreeRoot, i);
            if (child != null && isRoutingNode(child)) {
                markSubtreeRetired(child);
            }
        }
    }

    /** Collect all leaf nodes inside a subtree. */
    public List<Leaf> collectLeavesInSubtree(Node subtreeRoot) {
        List<Leaf> out = new ArrayList<>();
        collectLeavesInSubtreeRec(subtreeRoot, out);
        return out;
    }

    private void collectLeavesInSubtreeRec(Node node, List<Leaf> out) {
        if (node == null) return;
        if (!isRoutingNode(node)) {
            out.add((Leaf) node);
            return;
        }
        int cap = node.capacity();
        for (int i = 0; i < cap; i++) {
            Node child = routingGetChild(node, i);
            if (child != null) collectLeavesInSubtreeRec(child, out);
        }
    }

    /** Snapshot all (key, bundleId) entries in a subtree. */
    public List<IntEntry> snapshotSubtreeEntries(Node subtreeRoot) {
        List<IntEntry> out = new ArrayList<>();
        collectSubtreeEntries(subtreeRoot, out);
        return out;
    }
    public Configuration getConfig() { return conf; }
    public double lower() { return lower; }
    public double upper() { return upper; }
    public InnerNode root() { return root; }

    static LeafType leafTypeFromAction(int action) {
        switch (action) {
            case 0:  return LeafType.COLD;
            case 1:  return LeafType.HOT_READ;
            case 2:  return LeafType.HOT_WRITE;
            default: return LeafType.COLD;
        }
    }

    public static Leaf createLeaf(LeafType type, int capacity, double lower, double upper) {
        switch (type) {
            case HOT_READ:  return HotReadLeaf.create(capacity, lower, upper);
            case HOT_WRITE: return HotWriteLeaf.create(capacity, lower, upper);
            case COLD:
            default:        return ColdLeaf.create(capacity, lower, upper);
        }
    }

    public static void bulkInsertInto(Leaf leaf, double key, int bundleId) {
        if (leaf instanceof HotReadLeaf) {
            ((HotReadLeaf) leaf).bulkInsert(key, bundleId);
        } else if (leaf instanceof HotWriteLeaf) {
            ((HotWriteLeaf) leaf).bulkInsert(key, bundleId);
        } else if (leaf instanceof ColdLeaf) {
            ((ColdLeaf) leaf).bulkInsert(key, bundleId);
        } else {
            leaf.put(key, bundleId);
        }
    }

    public static float[] computeLocalPDF(List<IntEntry> entries, int from, int to,
                                           double lo, double hi) {
        float[] pdf = new float[PDF_SIZE];
        int n = to - from;
        if (n == 0 || hi <= lo) return pdf;

        double range = hi - lo;
        for (int i = from; i < to; i++) {
            int bin = (int) ((entries.get(i).key - lo) / range * PDF_SIZE);
            if (bin < 0) bin = 0;
            if (bin >= PDF_SIZE) bin = PDF_SIZE - 1;
            pdf[bin] += 1.0f / n;
        }
        return pdf;
    }

    private static float[] flattenFanouts(Configuration conf) {
        float[] table = new float[Configuration.INNER_FANOUT_SIZE];
        for (int r = 0; r < Configuration.INNER_FANOUT_ROW; r++) {
            System.arraycopy(conf.fanOuts[r], 0,
                             table, r * Configuration.INNER_FANOUT_COLUMN,
                             Configuration.INNER_FANOUT_COLUMN);
        }
        return table;
    }

    // ── Routing helpers ──

    private static boolean isRoutingNode(Node node) {
        return node instanceof InnerNode || node instanceof ColdInnerNode;
    }

    private static Node routingGetChild(Node node, int pos) {
        if (node instanceof InnerNode) return ((InnerNode) node).getChild(pos);
        return ((ColdInnerNode) node).getChild(pos);
    }

    private static void routingSetChild(Node node, int pos, Node child) {
        if (node instanceof InnerNode) ((InnerNode) node).setChild(pos, child);
        else ((ColdInnerNode) node).setChild(pos, child);
    }

    private static int routingChildCount(Node node) {
        if (node instanceof InnerNode) return ((InnerNode) node).childCount();
        return ((ColdInnerNode) node).childCount();
    }

    // ── Tree building ──

    private Node buildPlanTree(TreePlan.Node[] planNodes, int[] posRef,
                                double lo, double hi) {
        return buildPlanTree(planNodes, posRef, lo, hi, 0);
    }

    private Node buildPlanTree(TreePlan.Node[] planNodes, int[] posRef,
                                double lo, double hi, int depth) {
        if (posRef[0] >= planNodes.length) {
            throw new IllegalStateException(
                "tree plan ended early at node " + posRef[0] + " of " + planNodes.length);
        }
        if (depth >= maxBuildDepth) {
            skipPlanSubtree(planNodes, posRef);
            int cap = Math.max(DataNode.DATA_NODE_SIZE * 4, 32);
            return createLeaf(LeafType.COLD, cap, lo, hi);
        }
        TreePlan.Node pn = planNodes[posRef[0]++];
        if (pn.isLeaf) {
            int cap = Math.max(DataNode.DATA_NODE_SIZE * 4, 32);
            return createLeaf(leafTypeFromAction(pn.action), cap, lo, hi);
        } else {
            int fanout = pn.fanout();
            InnerNode inner = InnerNode.create(fanout, lo, hi);
            for (int i = 0; i < fanout; i++) {
                double[] ci = inner.subInterval(i);
                Node child = buildPlanTree(planNodes, posRef, ci[0], ci[1], depth + 1);
                inner.setChild(i, child);
            }
            return inner;
        }
    }

    private static void skipPlanSubtree(TreePlan.Node[] planNodes, int[] posRef) {
        if (posRef[0] >= planNodes.length) return;
        TreePlan.Node pn = planNodes[posRef[0]++];
        if (pn.isLeaf) return;
        int fanout = Math.max(0, pn.fanout());
        for (int i = 0; i < fanout; i++) {
            skipPlanSubtree(planNodes, posRef);
        }
    }

    /** Insert one existing bundle into a tree that is not yet published. */
    public void ingestInto(InnerNode root, double key, int bundleId) {
        insertIntoTree(root, key, bundleId);
    }

    /** Depth of a plan after the cold-start cap. One means a single leaf. */
    public int layoutDepth(TreePlan.Node[] nodes, int cap) {
        int saved = maxBuildDepth;
        maxBuildDepth = Math.max(1, cap);
        try {
            Node built = buildPlanTree(nodes, new int[] {0}, 0, 1, 0);
            return nodeDepth(built);
        } finally {
            maxBuildDepth = saved;
        }
    }

    private int nodeDepth(Node node) {
        if (node == null) return 0;
        if (!isRoutingNode(node)) return 1;
        int best = 1;
        int n = node.capacity();
        for (int i = 0; i < n; i++) {
            Node child = routingGetChild(node, i);
            if (child != null) best = Math.max(best, 1 + nodeDepth(child));
        }
        return best;
    }

    private static void insertIntoTree(Node root, double key, int bundleId) {
        Node node = root;
        while (isRoutingNode(node)) {
            int pos = node.forward(key);
            node = routingGetChild(node, pos);
        }
        Leaf leaf = (Leaf) node;
        bulkInsertInto(leaf, key, bundleId);
    }

    /**
     * Rebuild the subtree rooted at {@code intervalRoot} into a fresh subtree,
     * re-partitioning its entries across a data-driven fanout. This is the
     * subtree-reconstruction step of the paper's three-stage pipeline: snapshot
     * the interval, sort, re-partition into a new InnerNode whose leaf children
     * are recreated from the snapshot, and return the new root.
     *
     * The caller holds the Interval Lock for the interval and atomically swaps
     * the returned root into place via {@link #replaceChild}.
     */
    public Node rebuildSubtree(Node intervalRoot) {
        List<IntEntry> entries = snapshotSubtreeEntries(intervalRoot);
        return buildSubtreeFromSnapshot(intervalRoot, entries, DEFAULT_FR, DEFAULT_FW, null, false);
    }

    /**
     * Lock-free Copy-on-Rebuild of a subtree from a pre-collected snapshot and
     * observed regional read/write ratios {@code (fr, fw)}.
     * Does NOT read mutable child slots of {@code intervalRoot}.
     *
     * @param usedAgentOut optional 1-element array set to true when LeafAgent TreePlan is used
     */
    public Node buildSubtreeFromSnapshot(Node intervalRoot, List<IntEntry> entries,
                                         float fr, float fw, boolean[] usedAgentOut) {
        return buildSubtreeFromSnapshot(intervalRoot, entries, fr, fw, usedAgentOut, true);
    }

    private Node buildSubtreeFromSnapshot(Node intervalRoot, List<IntEntry> entries,
                                          float fr, float fw, boolean[] usedAgentOut,
                                          boolean specializeHeuristicLeaves) {
        if (entries.isEmpty()) return intervalRoot;

        List<IntEntry> sorted = new ArrayList<>(entries);
        sorted.sort(Comparator.comparingDouble(e -> e.key));

        int dc = sorted.size();
        int fanout;
        if (dc <= 10)          fanout = 1;
        else if (dc <= 50)     fanout = 2;
        else if (dc <= 200)    fanout = 4;
        else if (dc <= 1000)   fanout = 8;
        else if (dc <= 5000)   fanout = 16;
        else if (dc <= 20000)  fanout = 32;
        else if (dc <= 100000) fanout = 64;
        else                   fanout = 128;

        // Never shrink below the current fanout — avoids collapsing an
        // already-deep interval and preserves split-only growth semantics.
        fanout = Math.max(fanout, intervalRoot.capacity());

        InnerNode newRoot = InnerNode.create(fanout, intervalRoot.lower(), intervalRoot.upper());

        int[] buckets = new int[fanout];
        for (IntEntry e : sorted) {
            int pos = newRoot.forward(e.key);
            buckets[Math.min(fanout - 1, Math.max(0, pos))]++;
        }

        // LeafAgent-driven recursive plan when the model is available
        if (modelPath != null && !modelPath.isEmpty()) {
            Node planned = buildPlannedSubtree(sorted, buckets, fanout, newRoot, fr, fw);
            if (planned != null) {
                if (usedAgentOut != null && usedAgentOut.length > 0) usedAgentOut[0] = true;
                return planned;
            }
        }
        if (usedAgentOut != null && usedAgentOut.length > 0) usedAgentOut[0] = false;

        int left = 0;
        for (int i = 0; i < fanout; i++) {
            int right = left + buckets[i];
            if (buckets[i] == 0) {
                left = right;
                continue;
            }
            double[] sub = newRoot.subInterval(i);
            int cap = Math.max(DataNode.DATA_NODE_SIZE * 4, buckets[i] * 2);
            LeafType leafType = LeafType.COLD;
            if (specializeHeuristicLeaves && buckets[i] > 8) {
                if (fw > 0.4f) {
                    leafType = LeafType.HOT_WRITE;
                } else if (fr > 0.6f) {
                    leafType = LeafType.HOT_READ;
                }
            }
            Leaf leaf = createLeaf(leafType, cap, sub[0], sub[1]);
            for (int k = left; k < right; k++) {
                IntEntry e = sorted.get(k);
                bulkInsertInto(leaf, e.key, e.bundleId);
            }
            newRoot.setLeafChild(i, leaf);
            left = right;
        }

        return newRoot;
    }

    /**
     * Replay all concurrent write/erase ops from a HotWriteLeaf's DeltaBuffer
     * onto a freshly rebuilt subtree in strict FIFO order.
     * Caller holds exclusive write lock over the interval during publication.
     *
     * @return number of replayed operations
     */
    public int replayDeltaToSubtree(Node subtreeRoot, Leaf.DeltaBuffer delta) {
        if (subtreeRoot == null || delta == null || delta.isEmpty()) return 0;
        return delta.drainTo(
            (key, bundleId) -> applyReplayPut(subtreeRoot, key, bundleId),
            key -> applyReplayErase(subtreeRoot, key)
        );
    }

    private void applyReplayPut(Node subtreeRoot, double key, int bundleId) {
        Node node = subtreeRoot;
        while (isRoutingNode(node)) {
            int pos = node.forward(key);
            Node child = routingGetChild(node, pos);
            if (child == null) {
                double[] sub = (node instanceof InnerNode)
                    ? ((InnerNode) node).subInterval(pos)
                    : ((ColdInnerNode) node).subInterval(pos);
                int cap = DataNode.DATA_NODE_SIZE * 4;
                Leaf created = createLeaf(LeafType.HOT_WRITE, cap, sub[0], sub[1]);
                routingSetChild(node, pos, created);
                created.put(key, bundleId);
                return;
            }
            if (!isRoutingNode(child)) {
                Leaf leaf = (Leaf) child;
                if (leaf.isFull()) {
                    leaf = leaf.expand();
                    routingSetChild(node, pos, leaf);
                }
                if (leaf.leafType() == LeafType.HOT_READ) {
                    // HotReadLeaf rejects shifts > SHIFT_RANGE (16); fallback preserves sorted invariant
                    boolean inserted = leaf.put(key, bundleId);
                    if (!inserted && leaf.get(key) != bundleId) {
                        if (leaf.size() >= leaf.capacity()) {
                            leaf = leaf.expand();
                            routingSetChild(node, pos, leaf);
                        }
                        bulkInsertInto(leaf, key, bundleId);
                        leaf.sortByKey();
                    }
                } else {
                    boolean inserted = leaf.put(key, bundleId);
                    if (!inserted && leaf.get(key) != bundleId) {
                        // Fallback if capacity / chain slot was exhausted
                        leaf = leaf.expand();
                        routingSetChild(node, pos, leaf);
                        leaf.put(key, bundleId);
                    }
                }
                return;
            }
            node = child;
        }
        // Single-leaf subtreeRoot fallback
        if (node instanceof Leaf) {
            ((Leaf) node).put(key, bundleId);
        }
    }

    private void applyReplayErase(Node subtreeRoot, double key) {
        Node node = subtreeRoot;
        while (isRoutingNode(node)) {
            int pos = node.forward(key);
            Node child = routingGetChild(node, pos);
            if (child == null) return;
            if (!isRoutingNode(child)) {
                ((Leaf) child).erase(key);
                return;
            }
            node = child;
        }
        if (node instanceof Leaf) {
            ((Leaf) node).erase(key);
        }
    }

    /**
     * Build the rebuilt subtree from a LeafAgent (TreePlan) recursive plan.
     * Returns null to signal the caller to fall back to the heuristic layout.
     */
    private Node buildPlannedSubtree(List<IntEntry> entries, int[] buckets,
                                     int fanout, InnerNode newRoot,
                                     float fr, float fw) {
        try {
            int numBuckets = 0;
            for (int b : buckets) if (b > 0) numBuckets++;

            float[] allPdfs = new float[numBuckets * PDF_SIZE];
            int[] dataCounts = new int[numBuckets];
            double[] lowers = new double[numBuckets];
            double[] uppers = new double[numBuckets];

            int left = 0, bi = 0;
            for (int i = 0; i < fanout; i++) {
                int right = left + buckets[i];
                if (buckets[i] == 0) { left = right; continue; }
                double[] sub = newRoot.subInterval(i);
                float[] pdf = computeLocalPDF(entries, left, right, sub[0], sub[1]);
                System.arraycopy(pdf, 0, allPdfs, bi * PDF_SIZE, PDF_SIZE);
                dataCounts[bi] = buckets[i];
                lowers[bi] = sub[0];
                uppers[bi] = sub[1];
                bi++;
                left = right;
            }

            TreePlan plan = TreePlan.generate(
                modelPath, flattenFanouts(conf), fanout,
                allPdfs, dataCounts, lowers, uppers,
                newRoot.lower(), newRoot.upper(),
                fr, fw, 500_000);
            if (plan == null) return null;

            try {
                left = 0; bi = 0;
                for (int i = 0; i < fanout; i++) {
                    int right = left + buckets[i];
                    if (buckets[i] == 0) { left = right; continue; }
                    TreePlan.Bucket bucket = plan.buckets[bi];
                    int[] posRef = new int[]{bucket.offset};
                    double[] sub = newRoot.subInterval(i);
                    Node subtree = buildPlanTree(plan.nodes, posRef, sub[0], sub[1]);
                    newRoot.setChild(i, subtree);
                    for (int k = left; k < right; k++) {
                        IntEntry e = entries.get(k);
                        insertIntoTree(subtree, e.key, e.bundleId);
                    }
                    bi++;
                    left = right;
                }
                return newRoot;
            } finally {
                plan.close();
            }
        } catch (Exception e) {
            // Native inference unavailable — fall back to heuristic layout.
            return null;
        }
    }

    private void collectSubtreeEntries(Node node, List<IntEntry> out) {
        if (node == null) return;
        if (node instanceof InnerNode) {
            InnerNode inner = (InnerNode) node;
            for (int i = 0; i < inner.capacity(); i++) {
                Node child = inner.getChild(i);
                if (child != null) collectSubtreeEntries(child, out);
            }
        } else if (node instanceof ColdInnerNode) {
            ColdInnerNode cold = (ColdInnerNode) node;
            for (int i = 0; i < cold.capacity(); i++) {
                Node child = cold.getChild(i);
                if (child != null) collectSubtreeEntries(child, out);
            }
        } else if (node instanceof Leaf) {
            Leaf leaf = (Leaf) node;
            leaf.forEachEntry((k, v) -> out.add(new IntEntry(k, v)));
        }
    }

    // ── bulkLoad ─────────────────────────────────────────────────────

    /**
     * Build the index from sorted (key, bundleId) data and atomically publish
     * the completed tree as the new root.
     */
    public void bulkLoad(List<IntEntry> sortedData) {
        InnerNode oldRoot = this.root;
        InnerNode newRoot = buildTreeOffline(sortedData);
        if (newRoot != null) {
            publishGlobalRoot(oldRoot, newRoot);
        }
    }

    /**
     * Build a complete replacement tree off the critical path WITHOUT mutating
     * {@code this.root}. Safe to run lock-free while online threads continue
     * serving reads and writes from the old tree.
     *
     * <p>Follows paper Sec. III-C1 + III-C2 execution order:
     * <ol>
     *   <li>Extract full 4-feature Route Agent state {@code s_R = [PDF, |D|, r, b_im]}
     *       from the current window monitor and existing tree.</li>
     *   <li>Invoke Route Agent (GA + Global_Q_network in Welford-normalized cost space)
     *       to obtain {@code a_R = (p_0, M^f)} and build the upper root partition.</li>
     *   <li>Perform the lightweight temperature labeling pass (Eq. 5-7) using real
     *       sliding-window frequencies BEFORE leaf specialization.</li>
     *   <li>Hand ONLY HOT regions to Leaf Agent ({@link TreePlan}) for refinement;
     *       immediately collapse COLD regions into compact {@link ColdInnerNode} +
     *       {@link ColdLeaf} subtrees (preserving the cold-subtree root as wake-up anchor).</li>
     * </ol>
     */
    public InnerNode buildTreeOffline(List<IntEntry> sortedData) {
        if (sortedData == null || sortedData.isEmpty()) return null;

        // Capture runtime state features (r, b_im) from existing monitor & tree
        InnerNode currentRoot = this.root;
        float[] globalPdf = computeGlobalPDF(sortedData, lower, upper, QNetwork.PDF_SIZE);
        float[] routeTraffic = RouteAgent.computeRouteTraffic(monitor, globalPdf, lower, upper);
        float[] branchImbalance = RouteAgent.computeBranchImbalance(currentRoot, lower, upper);
        this.lastRouteTraffic = routeTraffic;
        this.lastBranchImbalance = branchImbalance;

        // Phase 1: Route Agent GA search with full 4-feature state s_R = [PDF, |D|, r, b_im]
        int rootFanout = currentRoot.capacity();
        float[] routeAgentFanOuts = flattenFanouts(conf);
        float[][] fanOutMatrix = conf.fanOuts;
        boolean routeAgentOk = false;

        if (globalModelPath != null && !globalModelPath.isEmpty()
                && globalScalarPath != null && !globalScalarPath.isEmpty()) {
            ThermaStateInference lib = ThermaStateInference.instance();
            if (lib != null) {
                Pointer handle = lib.thermastate_load(globalModelPath, globalScalarPath);
                if (handle != null) {
                    try {
                        RouteAgent.RouteConfig rc = RouteAgent.search(
                            lib, handle, globalPdf, (float) sortedData.size(),
                            routeTraffic, branchImbalance);
                        rootFanout = rc.rootFanout;
                        routeAgentFanOuts = rc.fanOuts;
                        fanOutMatrix = rc.fanOutMatrix;
                        routeAgentOk = true;
                    } catch (Exception e) {
                        System.err.println("[Index] Route Agent inference failed: "
                            + e.getMessage());
                    } finally {
                        lib.thermastate_free(handle);
                    }
                }
            }
        }
        lastBulkLoadUsedRouteAgent = routeAgentOk;
        InnerNode newRoot = InnerNode.create(rootFanout, lower, upper);

        // Phase 2: Partition data by root slots and run temperature labeling pass BEFORE Leaf Agent
        int[] rootBuckets = new int[rootFanout];
        for (IntEntry e : sortedData) {
            rootBuckets[newRoot.forward(e.key)]++;
        }

        int numBuckets = 0;
        for (int i = 0; i < rootFanout; i++) {
            if (rootBuckets[i] > 0) numBuckets++;
        }
        if (numBuckets == 0) return null;

        int[] bucketRootIdx = new int[numBuckets];
        int[] bucketLeft = new int[numBuckets];
        int[] bucketRight = new int[numBuckets];
        RouteAgent.Region[] regions = new RouteAgent.Region[numBuckets];

        int left = 0;
        int bi = 0;
        double kRange = Math.max(1e-12, upper - lower);
        for (int rootIdx = 0; rootIdx < rootFanout; rootIdx++) {
            int right = left + rootBuckets[rootIdx];
            if (rootBuckets[rootIdx] > 0) {
                double[] interval = newRoot.subInterval(rootIdx);
                RouteAgent.Region reg = new RouteAgent.Region(interval[0], interval[1]);
                double midNorm = ((interval[0] + interval[1]) * 0.5 - lower) / kRange;
                reg.setFanout(RouteAgent.routeAgentFanout(fanOutMatrix, 0, midNorm));
                bucketRootIdx[bi] = rootIdx;
                bucketLeft[bi] = left;
                bucketRight[bi] = right;
                regions[bi] = reg;
                bi++;
            }
            left = right;
        }

        // Paper Eq. (5)-(7): label internal regions Hot/Cold from window frequencies (or PDF prior)
        boolean usedMonitorFreq = RouteAgent.labelRegions(
            regions, monitor, globalPdf, (float) sortedData.size(), lower, upper);
        this.lastBulkLoadUsedMonitorFreq = usedMonitorFreq;

        // Separate HOT regions (for Leaf Agent refinement) vs COLD regions (for immediate collapse)
        int hotCount = 0;
        int coldCount = 0;
        for (RouteAgent.Region reg : regions) {
            if (reg.isHot()) hotCount++;
            else coldCount++;
        }
        this.lastBulkLoadHotRegions = hotCount;
        this.lastBulkLoadColdRegions = coldCount;

        // Phase 3: Plan ONLY HOT regions via Leaf Agent (TreePlan)
        TreePlan hotPlan = null;
        int[] hotPlanIndex = new int[numBuckets];
        java.util.Arrays.fill(hotPlanIndex, -1);

        if (hotCount > 0 && modelPath != null && !modelPath.isEmpty()) {
            float[] hotPdfs = new float[hotCount * PDF_SIZE];
            int[] hotCounts = new int[hotCount];
            double[] hotLowers = new double[hotCount];
            double[] hotUppers = new double[hotCount];
            double sumReads = 0.0;
            double sumWrites = 0.0;
            int hi = 0;
            for (int b = 0; b < numBuckets; b++) {
                if (!regions[b].isHot()) continue;
                int bl = bucketLeft[b];
                int br = bucketRight[b];
                double loB = regions[b].lo;
                double hiB = regions[b].hi;
                float[] pdf = computeLocalPDF(sortedData, bl, br, loB, hiB);
                System.arraycopy(pdf, 0, hotPdfs, hi * PDF_SIZE, PDF_SIZE);
                hotCounts[hi] = br - bl;
                hotLowers[hi] = loB;
                hotUppers[hi] = hiB;
                sumReads += regions[b].freq() * regions[b].readRatio();
                sumWrites += regions[b].freq() * regions[b].writeRatio();
                hotPlanIndex[b] = hi;
                hi++;
            }
            double totalRw = sumReads + sumWrites;
            float planFr = (usedMonitorFreq && totalRw > 0) ? (float) (sumReads / totalRw) : DEFAULT_FR;
            float planFw = (usedMonitorFreq && totalRw > 0) ? (float) (sumWrites / totalRw) : DEFAULT_FW;

            hotPlan = TreePlan.generate(
                modelPath, routeAgentFanOuts, (float) rootFanout,
                hotPdfs, hotCounts, hotLowers, hotUppers,
                lower, upper, planFr, planFw, 500_000);
            lastBulkLoadUsedTreePlan = (hotPlan != null);
        } else {
            lastBulkLoadUsedTreePlan = false;
        }

        // Phase 4: Build HOT subtrees (Leaf Agent / heuristic) and COLLAPSE COLD subtrees
        for (int b = 0; b < numBuckets; b++) {
            int rootIdx = bucketRootIdx[b];
            int bl = bucketLeft[b];
            int br = bucketRight[b];
            int dc = br - bl;
            RouteAgent.Region reg = regions[b];

            Node subtree;
            if (!reg.isHot() && regionLeafType == null) {
                // Paper Sec. III-C1: terminate refinement and collapse into compact cold subtree
                // rooted at ColdInnerNode (wake-up anchor for Stage-2 promotion).
                subtree = buildCollapsedColdSubtree(sortedData, bl, br, reg.lo, reg.hi);
            } else if (hotPlan != null && hotPlanIndex[b] >= 0) {
                TreePlan.Bucket bucket = hotPlan.buckets[hotPlanIndex[b]];
                int[] posRef = new int[]{bucket.offset};
                subtree = buildPlanTree(hotPlan.nodes, posRef, reg.lo, reg.hi);
                for (int k = bl; k < br; k++) {
                    IntEntry e = sortedData.get(k);
                    insertIntoTree(subtree, e.key, e.bundleId);
                }
            } else {
                // Hot region heuristic fallback using Route Agent fanout + observed (fr, fw)
                int fanout = chooseHotHeuristicFanout(dc, reg.fanout());
                InnerNode inner = InnerNode.create(fanout, reg.lo, reg.hi);
                int[] innerBuckets = new int[fanout];
                for (int k = bl; k < br; k++) {
                    innerBuckets[inner.forward(sortedData.get(k).key)]++;
                }
                int il = bl;
                for (int innerIdx = 0; innerIdx < fanout; innerIdx++) {
                    int ir = il + innerBuckets[innerIdx];
                    if (innerBuckets[innerIdx] > 0) {
                        double[] di = inner.subInterval(innerIdx);
                        int cap = Math.max(DataNode.DATA_NODE_SIZE * 4, innerBuckets[innerIdx] * 2);
                        LeafType lt = chooseBulkLeafType(rootIdx, innerBuckets[innerIdx], reg, usedMonitorFreq);
                        Leaf leaf = createLeaf(lt, cap, di[0], di[1]);
                        for (int k = il; k < ir; k++) {
                            IntEntry e = sortedData.get(k);
                            bulkInsertInto(leaf, e.key, e.bundleId);
                        }
                        inner.setLeafChild(innerIdx, leaf);
                    }
                    il = ir;
                }
                subtree = inner;
            }

            newRoot.setChild(rootIdx, subtree);
        }

        if (hotPlan != null) hotPlan.close();

        // Pre-register locks for the new tree while it is still private
        registerSubtreeLocks(newRoot);
        return newRoot;
    }

    /**
     * Atomically publish a fully built replacement root, retire the old tree
     * so in-flight online ops retry from the new root, and refresh DriftDetector.
     */
    public void publishGlobalRoot(InnerNode oldRoot, InnerNode newRoot) {
        if (newRoot == null) return;
        registerSubtreeLocks(newRoot);
        this.root = newRoot;
        if (oldRoot != null && oldRoot != newRoot) {
            markSubtreeRetired(oldRoot);
        }
        if (driftDetector != null) {
            driftDetector.reset();
            registerDriftRegions();
        }
        IndexStats st = getStats();
        lastBulkLoadSummary = String.format(
            "bulkLoad: %d entries, rootFanout=%d, hot=%d cold=%d (monitorFreq=%s), routeAgent=%s, treePlan=%s, stats=%s",
            st.totalEntries, newRoot.capacity(), lastBulkLoadHotRegions, lastBulkLoadColdRegions,
            lastBulkLoadUsedMonitorFreq ? "YES" : "prior",
            lastBulkLoadUsedRouteAgent ? "YES" : "no",
            lastBulkLoadUsedTreePlan ? "YES" : "no",
            st);
        System.out.println("[ThermaState] " + lastBulkLoadSummary);
    }

    /**
     * Collapse a cold region into a compact tree-routed cold subtree rooted at a
     * {@link ColdInnerNode} with {@link ColdLeaf} children, terminating Leaf Agent refinement.
     */
    private static ColdInnerNode buildCollapsedColdSubtree(
            List<IntEntry> sortedData, int left, int right, double lo, double hi) {
        int dc = right - left;
        // Compact fanout: 1 leaf when small, up to 4 cold leaves when larger
        int fanout;
        if (dc <= DataNode.DATA_NODE_SIZE * 4) fanout = 1;
        else if (dc <= 512)                    fanout = 2;
        else                                   fanout = 4;

        ColdInnerNode coldRoot = ColdInnerNode.create(fanout, lo, hi);
        if (fanout == 1) {
            int cap = Math.max(DataNode.DATA_NODE_SIZE * 2, dc);
            Leaf leaf = createLeaf(LeafType.COLD, cap, lo, hi);
            for (int k = left; k < right; k++) {
                IntEntry e = sortedData.get(k);
                bulkInsertInto(leaf, e.key, e.bundleId);
            }
            coldRoot.setChild(0, leaf);
            return coldRoot;
        }

        // Partition evenly by entry count so B+tree separator keys stay balanced
        int chunk = (dc + fanout - 1) / fanout;
        int cur = left;
        for (int i = 0; i < fanout && cur < right; i++) {
            int end = (i == fanout - 1) ? right : Math.min(right, cur + chunk);
            double subLo = (i == 0) ? lo : sortedData.get(cur).key;
            double subHi = (end >= right) ? hi : sortedData.get(end).key;
            if (subHi <= subLo) subHi = Math.nextUp(subLo);
            int cap = Math.max(DataNode.DATA_NODE_SIZE * 2, end - cur);
            Leaf leaf = createLeaf(LeafType.COLD, cap, subLo, subHi);
            for (int k = cur; k < end; k++) {
                IntEntry e = sortedData.get(k);
                bulkInsertInto(leaf, e.key, e.bundleId);
            }
            coldRoot.setChild(i, leaf);
            cur = end;
        }
        return coldRoot;
    }

    private static int chooseHotHeuristicFanout(int dc, int routeAgentFanout) {
        int dataFanout;
        if (dc <= 10)           dataFanout = 1;
        else if (dc <= 50)      dataFanout = 2;
        else if (dc <= 200)     dataFanout = 4;
        else if (dc <= 1000)    dataFanout = 8;
        else if (dc <= 5000)    dataFanout = 16;
        else if (dc <= 20000)   dataFanout = 32;
        else if (dc <= 100000)  dataFanout = 64;
        else                    dataFanout = 128;
        // Respect Route Agent interpolated fanout bounded within reasonable data scale
        if (routeAgentFanout > 0) {
            return Math.max(1, Math.min(Math.max(dataFanout * 2, 16), routeAgentFanout));
        }
        return dataFanout;
    }

    private LeafType chooseBulkLeafType(int rootIdx, int bucketSize,
                                        RouteAgent.Region reg, boolean usedMonitorFreq) {
        if (regionLeafType != null) {
            LeafType explicit = regionLeafType.get(rootIdx);
            if (explicit != null) return explicit;
        }
        if (usedMonitorFreq && bucketSize > 8) {
            if (reg.writeRatio() > 0.4f) return LeafType.HOT_WRITE;
            if (reg.readRatio() > 0.6f)  return LeafType.HOT_READ;
        }
        return LeafType.COLD;
    }

    // ── Tree traversal helpers ──

    private static class PositionedNode {
        final Node node;
        final Node parent;
        final int position;
        double freq;

        PositionedNode(Node node, Node parent, int position) {
            this.node = node;
            this.parent = parent;
            this.position = position;
        }
    }

    private static void collectRoutingNodes(Node node, List<PositionedNode> out) {
        collectRoutingNodes(node, null, -1, out);
    }

    private static void collectRoutingNodes(Node node, Node parent, int pos,
                                             List<PositionedNode> out) {
        if (node == null) return;
        if (node instanceof InnerNode) {
            out.add(new PositionedNode(node, parent, pos));
            InnerNode inner = (InnerNode) node;
            for (int i = 0; i < inner.capacity(); i++) {
                Node child = inner.getChild(i);
                if (child != null) collectRoutingNodes(child, node, i, out);
            }
        } else if (node instanceof ColdInnerNode) {
            out.add(new PositionedNode(node, parent, pos));
            ColdInnerNode cold = (ColdInnerNode) node;
            for (int i = 0; i < cold.capacity(); i++) {
                Node child = cold.getChild(i);
                if (child != null) collectRoutingNodes(child, node, i, out);
            }
        }
    }

    // ── Tree navigation ──

    public static final class ParentRef {
        public final Node parent;
        public final int position;

        public ParentRef(Node parent, int position) {
            this.parent = parent;
            this.position = position;
        }
    }

    /** Result from routing: leaf + its direct parent in the tree. */
    static final class RouteResult {
        final Leaf leaf;
        final Node parent;
        final int position;
        /** Number of routing nodes visited, root included. */
        final int hops;
        final boolean sampled;
        final long monitorNanos;
        final long walkNanos;

        RouteResult(Leaf leaf, Node parent, int position, int hops,
                    boolean sampled, long monitorNanos, long walkNanos) {
            this.leaf = leaf;
            this.parent = parent;
            this.position = position;
            this.hops = hops;
            this.sampled = sampled;
            this.monitorNanos = monitorNanos;
            this.walkNanos = walkNanos;
        }
    }

    public ParentRef findParent(Node target) {
        if (target == root) return null;
        return findParentRec(root, target);
    }

    private ParentRef findParentRec(Node node, Node target) {
        if (!isRoutingNode(node)) return null;
        int cap = node.capacity();
        for (int i = 0; i < cap; i++) {
            Node child = routingGetChild(node, i);
            if (child == null) continue;
            if (child == target) return new ParentRef(node, i);
            if (isRoutingNode(child)) {
                ParentRef found = findParentRec(child, target);
                if (found != null) return found;
            }
        }
        return null;
    }

    public void replaceChild(Node parent, int position, Node newChild) {
        if (parent instanceof InnerNode) {
            ((InnerNode) parent).setChild(position, newChild);
        } else if (parent instanceof ColdInnerNode) {
            ((ColdInnerNode) parent).setChild(position, newChild);
        }
    }

    /**
     * Re-route to the leaf at a known parent + position.
     * Returns null if the slot is empty or points to a routing node.
     * Used by Reorganizer to verify leaf identity after re-acquiring writeLock.
     */
    public Leaf routeToLeafForRef(ParentRef ref) {
        Node child = routingGetChild(ref.parent, ref.position);
        if (child != null && !isRoutingNode(child)) return (Leaf) child;
        return null;
    }

    /** Re-route to the child at a known parent + position (leaf or routing node). */
    public Node childAt(ParentRef ref) {
        return routingGetChild(ref.parent, ref.position);
    }

    /** Mark an interval root for a size-driven forced subtree reconstruction. */
    public void forceRebuild(Node intervalRoot) {
        forcedRebuilds.add(intervalRoot);
    }

    /** Drain and clear the set of intervals flagged for forced reconstruction. */
    public java.util.Set<Node> drainForcedRebuilds() {
        if (forcedRebuilds.isEmpty()) return java.util.Set.of();
        java.util.Set<Node> out = new java.util.HashSet<>(forcedRebuilds);
        forcedRebuilds.clear();
        return out;
    }

    public void replaceRoot(InnerNode newRoot) {
        this.root = newRoot;
        registerIntervalRoots();
    }

    // ── Drift Detection ──

    private void registerDriftRegions() {
        if (driftDetector == null) return;

        List<PositionedNode> routingNodes = new ArrayList<>();
        collectRoutingNodes(root, routingNodes);

        for (PositionedNode pn : routingNodes) {
            if (pn.node == root) continue;
            Set<Leaf> leaves = new HashSet<>();
            collectSubtreeLeaves(pn.node, leaves);
            if (!leaves.isEmpty()) {
                driftDetector.registerRegion(pn.node, leaves);
            }
        }
    }

    private static void collectSubtreeLeaves(Node node, Set<Leaf> out) {
        if (node == null) return;
        if (!isRoutingNode(node)) {
            out.add((Leaf) node);
            return;
        }
        int cap = node.capacity();
        for (int i = 0; i < cap; i++) {
            Node child = routingGetChild(node, i);
            if (child != null) collectSubtreeLeaves(child, out);
        }
    }

    // ── CRUD ──

    private Leaf routeToLeaf(double key) {
        Node node = root;
        int depth = 0;
        while (isRoutingNode(node)) {
            if (monitor != null && node instanceof InnerNode) {
                monitor.recordRoute((InnerNode) node, depth);
            }
            int pos = node.forward(key);
            node = routingGetChild(node, pos);
            if (node == null) return null;
            depth++;
        }
        return (Leaf) node;
    }

    /**
     * Route to a leaf, tracking the parent routing node and position.
     * Returns null if the tree has insufficient depth to find a leaf.
     */
    private RouteResult routeToLeafWithParent(double key) {
        Node node = root;
        int depth = 0;
        int hops = 0;
        Node parent = root;
        int position = -1;
        // One lookup in 1024 also splits monitor bookkeeping from the pointer walk.
        boolean sample = StageTimer.ENABLED && ((++profileTicks & 1023) == 0);
        long monitorNanos = 0L;
        long walkNanos = 0L;
        while (isRoutingNode(node)) {
            hops++;
            if (monitor != null && node instanceof InnerNode) {
                long a = sample ? System.nanoTime() : 0L;
                monitor.recordRoute((InnerNode) node, depth);
                if (sample) monitorNanos += System.nanoTime() - a;
            }
            long b = sample ? System.nanoTime() : 0L;
            position = node.forward(key);
            Node child = routingGetChild(node, position);
            if (sample) walkNanos += System.nanoTime() - b;
            if (child == null) {
                return new RouteResult(null, node, position, hops, sample, monitorNanos, walkNanos);
            }
            if (!isRoutingNode(child)) {
                return new RouteResult((Leaf) child, node, position, hops, sample, monitorNanos, walkNanos);
            }
            parent = child;
            node = child;
            depth++;
        }
        return new RouteResult((Leaf) node, parent, position, hops, sample, monitorNanos, walkNanos);
    }

    /** Re-route to leaf directly under a known parent, returning the current leaf ref. */
    private Leaf routeToLeafUnderParent(double key, Node parent, int position) {
        int pos = parent.forward(key);
        Node child = routingGetChild(parent, pos);
        if (child != null && !isRoutingNode(child)) {
            return (Leaf) child;
        }
        return null;
    }

    // ── Lock-aware CRUD ──

    /** Returns bundleId or -1 if not found. */
    public int get(double key) {
        boolean timing = StageTimer.ENABLED;
        long t0 = timing ? System.nanoTime() : 0L;
        int hops = 0;
        long monitorNanos = 0L;
        long walkNanos = 0L;
        boolean sampled = false;
        try {
            if (intervalLock != null) {
                while (true) {
                    RouteResult rr = routeToLeafWithParent(key);
                    if (rr == null) return -1;
                    hops = rr.hops;
                    sampled = rr.sampled;
                    monitorNanos = rr.monitorNanos;
                    walkNanos = rr.walkNanos;
                    intervalLock.readLock(rr.parent);
                    try {
                        if (rr.parent.isRetired()) continue;
                        Node current = routingGetChild(rr.parent, rr.position);
                        if (current != rr.leaf) continue;
                        if (rr.leaf == null) return -1;

                        int result;
                        if (rr.leaf.pendingDelta != null) {
                            // Phase 2 of HotWriteLeaf delta rebuild: base array is frozen,
                            // DeltaBuffer is lock-free concurrent.
                            result = rr.leaf.get(key);
                        } else {
                            rr.leaf.readLock();
                            try {
                                result = rr.leaf.get(key);
                            } finally {
                                rr.leaf.readUnlock();
                            }
                        }
                        if (monitor != null && result >= 0) monitor.recordRead(rr.leaf);
                        return result;
                    } finally {
                        intervalLock.readUnlock(rr.parent);
                    }
                }
            }
            // Lock-free fallback
            Leaf leaf = routeToLeaf(key);
            if (leaf == null) return -1;
            int result = leaf.get(key);
            if (monitor != null && result >= 0) monitor.recordRead(leaf);
            return result;
        } finally {
            if (timing) {
                String part = StageTimer.partition();
                StageTimer.shared(part + ".indexGet").add(System.nanoTime() - t0, hops);
                if (sampled) {
                    StageTimer.shared(part + ".routeMonitor").add(monitorNanos, hops);
                    StageTimer.shared(part + ".routeWalk").add(walkNanos, hops);
                }
            }
        }
    }

    public boolean put(double key, int bundleId) {
        boolean timing = StageTimer.ENABLED;
        long t0 = timing ? System.nanoTime() : 0L;
        try {
            if (intervalLock != null) {
                return putLocked(key, bundleId);
            }
            return putInternal(key, bundleId);
        } finally {
            if (timing) {
                StageTimer.shared(StageTimer.partition() + ".indexPut")
                    .add(System.nanoTime() - t0);
            }
        }
    }

    /** Lock-protected put. Escalates from readLock to writeLock for expand/gap cases. */
    private boolean putLocked(double key, int bundleId) {
        while (true) {
            RouteResult rr = routeToLeafWithParent(key);
            if (rr == null) return false;

            if (rr.leaf != null) {
                // Normal case: leaf exists
                intervalLock.readLock(rr.parent);
                boolean readLockHeld = true;
                try {
                    if (rr.parent.isRetired() || routingGetChild(rr.parent, rr.position) != rr.leaf) {
                        continue;
                    }
                    // Single-node ceiling: independent of isFull, since expand
                    // grows capacity faster than size and may keep a leaf under
                    // the fill threshold long past the ceiling.
                    if (rr.leaf.pendingDelta != null) {
                        // Phase 2 of HotWriteLeaf delta rebuild: append directly to ConcurrentLinkedQueue
                        boolean ok = rr.leaf.put(key, bundleId);
                        if (monitor != null && ok) monitor.recordWrite(rr.leaf);
                        return ok;
                    }

                    rr.leaf.writeLock();
                    boolean needExpand = false;
                    try {
                        // Re-check pendingDelta under leaf lock (unlikely since Phase 1 holds parent writeLock)
                        if (rr.leaf.size() > MAX_LEAF_ENTRIES
                                || (rr.leaf.isFull() && rr.leaf.totalEntries() > MAX_LEAF_ENTRIES)) {
                            forceRebuild(rr.parent);
                        } else if (rr.leaf.isFull()) {
                            needExpand = true;
                        }
                        if (!needExpand) {
                            boolean ok = rr.leaf.put(key, bundleId);
                            rr.parent.recordMutation();
                            if (monitor != null && ok) monitor.recordWrite(rr.leaf);
                            return ok;
                        }
                    } finally {
                        rr.leaf.writeUnlock();
                    }

                    // Escalate to writeLock for expand
                    intervalLock.readUnlock(rr.parent);
                    readLockHeld = false;
                    intervalLock.writeLock(rr.parent);
                    try {
                        if (rr.parent.isRetired()) continue;
                        Leaf current = routeToLeafUnderParent(key, rr.parent, rr.position);
                        if (current == rr.leaf && current.pendingDelta == null && current.isFull()) {
                            Leaf expanded = rr.leaf.expand();
                            replaceChild(rr.parent, rr.position, expanded);
                            rr.parent.recordMutation();
                        }
                    } finally {
                        intervalLock.writeUnlock(rr.parent);
                    }
                    continue;
                } finally {
                    if (readLockHeld) intervalLock.readUnlock(rr.parent);
                }
            } else {
                // Tree gap — structural change under writeLock
                intervalLock.writeLock(rr.parent);
                try {
                    if (rr.parent.isRetired()) continue;
                    Node existing = routingGetChild(rr.parent, rr.position);
                    if (existing != null) continue;
                    boolean ok = putInternalAt(key, bundleId, rr.parent, rr.position);
                    rr.parent.recordMutation();
                    return ok;
                } finally {
                    intervalLock.writeUnlock(rr.parent);
                }
            }
        }
    }

    /** Original put logic, extracted for both locked and lock-free paths. */
    private boolean putInternal(double key, int bundleId) {
        Leaf leaf = routeToLeaf(key);
        if (leaf == null) {
            int rootPos = root.forward(key);
            Node child = root.getChild(rootPos);
            if (child == null) {
                double[] interval = root.subInterval(rootPos);
                int fanout = conf.getInnerFanout(rootPos);
                InnerNode inner = InnerNode.create(fanout, interval[0], interval[1]);
                root.setInnerChild(rootPos, inner);
                int innerPos = inner.forward(key);
                double[] leafInterval = inner.subInterval(innerPos);
                int cap = DataNode.DATA_NODE_SIZE * 4;
                Leaf newLeaf = createLeaf(LeafType.COLD, cap, leafInterval[0], leafInterval[1]);
                inner.setLeafChild(innerPos, newLeaf);
                leaf = newLeaf;
            } else if (isRoutingNode(child)) {
                int innerPos = child.forward(key);
                double[] leafInterval;
                if (child instanceof InnerNode) {
                    leafInterval = ((InnerNode) child).subInterval(innerPos);
                } else {
                    leafInterval = ((ColdInnerNode) child).subInterval(innerPos);
                }
                int cap = DataNode.DATA_NODE_SIZE * 4;
                Leaf newLeaf = createLeaf(LeafType.COLD, cap, leafInterval[0], leafInterval[1]);
                routingSetChild(child, innerPos, newLeaf);
                leaf = newLeaf;
            } else {
                leaf = (Leaf) child;
            }
        }

        if (leaf.isFull()) {
            leaf = leaf.expand();
            Node node = root;
            while (isRoutingNode(node)) {
                int pos = node.forward(key);
                Node next = routingGetChild(node, pos);
                if (next == leaf) {
                    routingSetChild(node, pos, leaf);
                    break;
                }
                node = next;
            }
        }

        boolean ok = leaf.put(key, bundleId);
        if (monitor != null && ok) monitor.recordWrite(leaf);
        return ok;
    }

    /** Structural put into a known parent slot (gap fill). Caller holds writeLock. */
    private boolean putInternalAt(double key, int bundleId,
                                   Node parent, int position) {
        Node child = routingGetChild(parent, position);
        Leaf leaf;
        if (child == null) {
            double[] interval;
            if (parent instanceof InnerNode) {
                interval = ((InnerNode) parent).subInterval(position);
            } else {
                interval = ((ColdInnerNode) parent).subInterval(position);
            }
            int cap = DataNode.DATA_NODE_SIZE * 4;
            leaf = createLeaf(LeafType.COLD, cap, interval[0], interval[1]);
            routingSetChild(parent, position, leaf);
        } else if (isRoutingNode(child)) {
            int innerPos = child.forward(key);
            double[] leafInterval;
            if (child instanceof InnerNode) {
                leafInterval = ((InnerNode) child).subInterval(innerPos);
            } else {
                leafInterval = ((ColdInnerNode) child).subInterval(innerPos);
            }
            int cap = DataNode.DATA_NODE_SIZE * 4;
            leaf = createLeaf(LeafType.COLD, cap, leafInterval[0], leafInterval[1]);
            routingSetChild(child, innerPos, leaf);
        } else {
            leaf = (Leaf) child;
        }

        if (leaf.isFull()) {
            leaf = leaf.expand();
            replaceChild(parent, position, leaf);
        }

        boolean ok = leaf.put(key, bundleId);
        if (monitor != null && ok) monitor.recordWrite(leaf);
        return ok;
    }

    public boolean erase(double key) {
        if (intervalLock != null) {
            while (true) {
                RouteResult rr = routeToLeafWithParent(key);
                if (rr == null) return false;

                intervalLock.readLock(rr.parent);
                boolean readLockHeld = true;
                try {
                    if (rr.parent.isRetired()) continue;
                    Node current = routingGetChild(rr.parent, rr.position);
                    if (current != rr.leaf) continue;
                    if (rr.leaf == null) return false;

                    if (rr.leaf.pendingDelta != null) {
                        return rr.leaf.erase(key);
                    }

                    boolean needShrink = false;
                    rr.leaf.writeLock();
                    try {
                        if (rr.leaf instanceof DataNode && ((DataNode) rr.leaf).isUnderMin()) {
                            needShrink = true;
                        } else {
                            boolean erased = rr.leaf.erase(key);
                            if (erased) rr.parent.recordMutation();
                            return erased;
                        }
                    } finally {
                        rr.leaf.writeUnlock();
                    }

                    if (needShrink) {
                        intervalLock.readUnlock(rr.parent);
                        readLockHeld = false;
                        intervalLock.writeLock(rr.parent);
                        try {
                            if (rr.parent.isRetired()) continue;
                            Leaf curLeaf = routeToLeafUnderParent(key, rr.parent, rr.position);
                            if (curLeaf == rr.leaf) {
                                DataNode dn = DataNode.shrink((DataNode) rr.leaf);
                                replaceChild(rr.parent, rr.position, dn);
                                boolean erased = dn.erase(key);
                                rr.parent.recordMutation();
                                return erased;
                            }
                            continue;
                        } finally {
                            intervalLock.writeUnlock(rr.parent);
                        }
                    }
                } finally {
                    if (readLockHeld) intervalLock.readUnlock(rr.parent);
                }
            }
        }
        // Lock-free fallback
        Leaf leaf = routeToLeaf(key);
        if (leaf == null) return false;

        if (leaf instanceof DataNode && ((DataNode) leaf).isUnderMin()) {
            DataNode dn = DataNode.shrink((DataNode) leaf);
            Node node = root;
            while (isRoutingNode(node)) {
                int pos = node.forward(key);
                if (routingGetChild(node, pos) == leaf) {
                    routingSetChild(node, pos, dn);
                    break;
                }
                node = routingGetChild(node, pos);
            }
            leaf = dn;
        }

        return leaf.erase(key);
    }

    /** Returns old bundleId or -1. */
    public int update(double key, int bundleId) {
        if (intervalLock != null) {
            while (true) {
                RouteResult rr = routeToLeafWithParent(key);
                if (rr == null) return -1;

                intervalLock.readLock(rr.parent);
                try {
                    if (rr.parent.isRetired()) continue;
                    Node current = routingGetChild(rr.parent, rr.position);
                    if (current != rr.leaf) continue;
                    if (rr.leaf == null) return -1;

                    if (rr.leaf.pendingDelta != null) {
                        int old = rr.leaf.get(key);
                        if (old < 0) return -1;
                        if (monitor != null) {
                            monitor.recordRead(rr.leaf);
                            monitor.recordWrite(rr.leaf);
                        }
                        rr.leaf.put(key, bundleId);
                        return old;
                    }

                    rr.leaf.writeLock();
                    try {
                        int old = rr.leaf.get(key);
                        if (old < 0) return -1;

                        if (monitor != null) {
                            monitor.recordRead(rr.leaf);
                            monitor.recordWrite(rr.leaf);
                        }

                        rr.leaf.erase(key);
                        rr.leaf.put(key, bundleId);
                        rr.parent.recordMutation();
                        return old;
                    } finally {
                        rr.leaf.writeUnlock();
                    }
                } finally {
                    intervalLock.readUnlock(rr.parent);
                }
            }
        }
        // Lock-free fallback
        Leaf leaf = routeToLeaf(key);
        if (leaf == null) return -1;

        int old = leaf.get(key);
        if (old < 0) return -1;

        if (monitor != null) {
            monitor.recordRead(leaf);
            monitor.recordWrite(leaf);
        }

        leaf.erase(key);
        leaf.put(key, bundleId);
        return old;
    }

    // ── Traversal ──

    public void forEach(IntEntryVisitor visitor) {
        forEachNode(root, visitor);
    }

    private void forEachNode(Node node, IntEntryVisitor visitor) {
        if (node instanceof InnerNode) {
            InnerNode inner = (InnerNode) node;
            for (int i = 0; i < inner.capacity(); i++) {
                if (inner.isInnerSlot(i)) {
                    Node child = inner.getInnerChild(i);
                    if (child != null) forEachNode(child, visitor);
                } else {
                    Leaf leaf = inner.getLeafChild(i);
                    if (leaf != null) leaf.forEachEntry(visitor::visit);
                }
            }
        } else if (node instanceof ColdInnerNode) {
            ColdInnerNode cold = (ColdInnerNode) node;
            for (int i = 0; i < cold.capacity(); i++) {
                Node child = cold.getChild(i);
                if (child instanceof Leaf) {
                    Leaf leaf = (Leaf) child;
                    leaf.forEachEntry(visitor::visit);
                } else if (child != null) {
                    forEachNode(child, visitor);
                }
            }
        }
    }

    public int size() {
        int[] count = {0};
        forEach((k, v) -> count[0]++);
        return count[0];
    }

    // ── Stats ──

    public static class IndexStats {
        public int innerNodeCount;
        public int dataNodeCount;
        public int maxDepth;
        public int totalEntries;
        public double minDensity = Double.MAX_VALUE;
        public double maxDensity;
        public double avgDensity;

        @Override
        public String toString() {
            return String.format(
                "innerNodes=%d dataNodes=%d maxDepth=%d entries=%d density=[%.3f, %.3f] avg=%.3f",
                innerNodeCount, dataNodeCount, maxDepth, totalEntries,
                minDensity, maxDensity, avgDensity);
        }
    }

    public IndexStats getStats() {
        IndexStats stats = new IndexStats();
        stats.innerNodeCount = 1;
        collectStats(root, 1, stats);
        if (stats.dataNodeCount > 0) {
            stats.avgDensity /= stats.dataNodeCount;
        } else {
            stats.minDensity = 0;
        }
        return stats;
    }

    private void collectStats(Node node, int depth, IndexStats stats) {
        stats.maxDepth = Math.max(stats.maxDepth, depth);
        if (node instanceof InnerNode) {
            InnerNode inner = (InnerNode) node;
            for (int i = 0; i < inner.capacity(); i++) {
                if (inner.isInnerSlot(i)) {
                    Node child = inner.getInnerChild(i);
                    if (child != null) {
                        stats.innerNodeCount++;
                        collectStats(child, depth + 1, stats);
                    }
                } else {
                    Leaf leaf = inner.getLeafChild(i);
                    if (leaf == null) continue;
                    stats.dataNodeCount++;
                    double density = (double) leaf.size() / leaf.capacity();
                    stats.minDensity = Math.min(stats.minDensity, density);
                    stats.maxDensity = Math.max(stats.maxDensity, density);
                    stats.avgDensity += density;
                    stats.totalEntries += leaf.size();
                }
            }
        } else if (node instanceof ColdInnerNode) {
            ColdInnerNode cold = (ColdInnerNode) node;
            for (int i = 0; i < cold.capacity(); i++) {
                Node child = cold.getChild(i);
                if (child instanceof Leaf) {
                    Leaf leaf = (Leaf) child;
                    stats.dataNodeCount++;
                    double density = (double) leaf.size() / leaf.capacity();
                    stats.minDensity = Math.min(stats.minDensity, density);
                    stats.maxDensity = Math.max(stats.maxDensity, density);
                    stats.avgDensity += density;
                    stats.totalEntries += leaf.size();
                } else if (child != null) {
                    stats.innerNodeCount++;
                    collectStats(child, depth + 1, stats);
                }
            }
        }
    }

    // ── Tree dump ──

    public void dumpTree() { dumpTree(System.out); }

    public void dumpTree(PrintStream out) {
        out.printf("=== Index Tree (rootFanout=%d, range=[%.0f, %.0f]) ===%n",
                   root.capacity(), lower, upper);
        dumpInner(out, root, 0, "");
        out.println();
    }

    private void dumpInner(PrintStream out, Node node, int depth, String prefix) {
        if (node instanceof InnerNode) {
            dumpInnerNode(out, (InnerNode) node, depth, prefix, "HotInnerNode");
        } else if (node instanceof ColdInnerNode) {
            ColdInnerNode cold = (ColdInnerNode) node;
            for (int i = 0; i < cold.capacity(); i++) {
                Node child = cold.getChild(i);
                if (child == null) continue;
                double[] iv = cold.subInterval(i);
                if (cold.isInnerSlot(i)) {
                    out.printf("%s├─[L%d slot %d] ColdInnerNode(fanout=%d) range=[%.0f,%.0f)%n",
                               prefix, depth, i, child.capacity(), iv[0], iv[1]);
                    dumpInner(out, child, depth + 1, prefix + "│  ");
                } else {
                    Leaf leaf = cold.getLeafChild(i);
                    out.printf("%s├─[L%d slot %d] %s size=%d range=[%.0f,%.0f)%n",
                               prefix, depth, i, leaf.getClass().getSimpleName(),
                               leaf.size(), iv[0], iv[1]);
                }
            }
        }
    }

    private void dumpInnerNode(PrintStream out, InnerNode inner, int depth,
                                String prefix, String label) {
        for (int i = 0; i < inner.capacity(); i++) {
            Node child = inner.getChild(i);
            if (child == null) continue;
            double[] iv = inner.subInterval(i);
            if (inner.isInnerSlot(i)) {
                out.printf("%s├─[L%d slot %d] %s(fanout=%d) range=[%.0f,%.0f)%n",
                           prefix, depth, i, label, child.capacity(), iv[0], iv[1]);
                dumpInner(out, child, depth + 1, prefix + "│  ");
            } else {
                Leaf leaf = (Leaf) child;
                String name = (leaf instanceof DataNode) ? "DataNode"
                            : leaf.leafType().toString();
                out.printf("%s├─[L%d slot %d] %s(cap=%d, size=%d) range=[%.0f,%.0f)%n",
                           prefix, depth, i, name, leaf.capacity(), leaf.size(), iv[0], iv[1]);
            }
        }
    }

    // ── Types ──

    public static class IntEntry {
        public final double key;
        public final int bundleId;
        /** Accesses observed for this key. One means an unweighted key. */
        public final long weight;

        public IntEntry(double key, int bundleId) {
            this(key, bundleId, 1L);
        }

        public IntEntry(double key, int bundleId, long weight) {
            this.key = key;
            this.bundleId = bundleId;
            this.weight = Math.max(1L, weight);
        }
    }

    public interface IntEntryVisitor {
        void visit(double key, int bundleId);
    }
}
