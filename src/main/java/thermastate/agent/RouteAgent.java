/*
 * Copyright (c) 2025-2026 ADA Lab, Soochow University
 */

package thermastate.agent;

import java.util.List;

import com.sun.jna.Pointer;

import thermastate.index.ColdInnerNode;
import thermastate.index.Configuration;
import thermastate.index.InnerNode;
import thermastate.index.Leaf;
import thermastate.index.Node;
import thermastate.monitor.InnerNodeStats;
import thermastate.monitor.LeafStats;
import thermastate.monitor.MonitorSummary;
import thermastate.monitor.TemperatureMonitor;

/**
 * Route Agent — paper Sec. III-C1 implemented over the GA + Global_Q_network framework.
 *
 * <p>Full paper state: {@code s_R = [PDF(16384), |D|(1), r(64), b_im(64)]}
 * <ul>
 *   <li>{@code PDF} — bucketized global key distribution</li>
 *   <li>{@code |D|} — window / dataset volume</li>
 *   <li>{@code r} — normalized routing traffic vector across key-space buckets</li>
 *   <li>{@code b_im} — branch-level imbalance vector of the current upper tree</li>
 * </ul>
 *
 * <p>Action: {@code a_R = (p_0, M^f)} where {@code p_0} is the root fanout and
 * {@code M^f in R^{(h-2) x L}} ({@code INNER_FANOUT_ROW x INNER_FANOUT_COLUMN}).
 *
 * <p>Transition:
 * <ol>
 *   <li>GA search via JNA {@code thermastate_search_v2} in Welford-normalized cost space (Eq. 8-9).</li>
 *   <li>Per-level Route Agent linear interpolation over {@code M^f} (Eq. 3-4).</li>
 *   <li>Lightweight temperature pass (Eq. 5-7) using real sliding-window access frequencies
 *       from {@link TemperatureMonitor} (with PDF-density prior on cold start) BEFORE
 *       handing only HOT regions to the Leaf Agent and collapsing COLD regions.</li>
 * </ol>
 */
public final class RouteAgent {

    public static final int GLOBAL_PDF_SIZE = QNetwork.PDF_SIZE;                // 16384
    public static final int ROUTE_TRAFFIC_SIZE = QNetwork.ROUTE_TRAFFIC_SIZE;   // 64
    public static final int BRANCH_IMBALANCE_SIZE = QNetwork.BRANCH_IMBALANCE_SIZE; // 64
    public static final int FANOUT_ROWS = Configuration.INNER_FANOUT_ROW;       // 3
    public static final int FANOUT_TABLE_SIZE = Configuration.INNER_FANOUT_COLUMN;  // 256
    public static final int FANOUT_FLAT_SIZE = Configuration.INNER_FANOUT_SIZE; // 768

    // Temperature scoring parameters (paper Eq. 5-7, Sec. IV-A)
    public static final double RHO = 0.5;   // range correction weight
    public static final double TAU = 0.3;   // hot/cold threshold

    private RouteAgent() {}

    // ── Result types ──

    /** Output of GA search via Global_Q_network: a_R = (p_0, M^f). */
    public static final class RouteConfig {
        public final int rootFanout;
        /** Flattened M^f [INNER_FANOUT_ROW * 256] for JNA/TreePlan consumption. */
        public final float[] fanOuts;
        /** Multi-level fanout matrix M^f [INNER_FANOUT_ROW][256] (paper Eq. 2). */
        public final float[][] fanOutMatrix;

        public RouteConfig(int rootFanout, float[] flatFanOuts) {
            this.rootFanout = Math.max(1, rootFanout);
            this.fanOuts = new float[FANOUT_FLAT_SIZE];
            this.fanOutMatrix = new float[FANOUT_ROWS][FANOUT_TABLE_SIZE];
            if (flatFanOuts != null) {
                if (flatFanOuts.length >= FANOUT_FLAT_SIZE) {
                    System.arraycopy(flatFanOuts, 0, this.fanOuts, 0, FANOUT_FLAT_SIZE);
                } else {
                    // Legacy single-row fallback: broadcast row 0 to all rows
                    int rowLen = Math.min(flatFanOuts.length, FANOUT_TABLE_SIZE);
                    for (int r = 0; r < FANOUT_ROWS; r++) {
                        System.arraycopy(flatFanOuts, 0, this.fanOuts, r * FANOUT_TABLE_SIZE, rowLen);
                    }
                }
            } else {
                for (int i = 0; i < FANOUT_FLAT_SIZE; i++) this.fanOuts[i] = 8.0f;
            }
            for (int r = 0; r < FANOUT_ROWS; r++) {
                System.arraycopy(this.fanOuts, r * FANOUT_TABLE_SIZE,
                                 this.fanOutMatrix[r], 0, FANOUT_TABLE_SIZE);
            }
        }
    }

    /** Per-region descriptor for temperature labeling (paper Eq. 5-7). */
    public static final class Region {
        public final double lo;
        public final double hi;
        double freq;        // observed window frequency (or cold-start density prior)
        double readFreq;    // observed read ratio in [0, 1]
        double writeFreq;   // observed write ratio in [0, 1]
        double hotnessScore;// T_ij
        boolean isHot;      // T_ij >= TAU
        int fanout;         // filled via Route Agent interpolation

        public Region(double lo, double hi) {
            this.lo = lo;
            this.hi = hi;
            this.readFreq = 0.5;
            this.writeFreq = 0.5;
        }

        public double freq() { return freq; }
        public double hotnessScore() { return hotnessScore; }
        public boolean isHot() { return isHot; }
        public float readRatio() { return (float) readFreq; }
        public float writeRatio() { return (float) writeFreq; }
        public int fanout() { return fanout; }
        public void setFanout(int fanout) { this.fanout = fanout; }
    }

    // ── State Feature Extraction: s_R = [PDF, |D|, r, b_im] ──

    /**
     * Compute normalized routing traffic vector {@code r[64]} from sliding-window
     * {@link TemperatureMonitor} observations. Falls back to downsampled {@code globalPdf}
     * on cold start when no window traffic has been recorded yet.
     */
    public static float[] computeRouteTraffic(TemperatureMonitor monitor,
                                              float[] globalPdf,
                                              double kMin, double kMax) {
        float[] traffic = new float[ROUTE_TRAFFIC_SIZE];
        double range = kMax - kMin;

        if (monitor != null && range > 0) {
            MonitorSummary summary = monitor.getSummary();
            if (summary != null && summary.totalOps() > 0) {
                double sum = 0.0;
                // Prefer leaf read+write counts (exact key-interval access demand)
                List<LeafStats> leafStats = summary.leafStats();
                for (LeafStats ls : leafStats) {
                    long ops = ls.readCount() + ls.writeCount();
                    if (ops <= 0) continue;
                    sum += accumulateOverlap(traffic, ls.lower(), ls.upper(), ops, kMin, range);
                }
                // Fallback to internal routing counts if leaf stats are empty
                if (sum <= 0.0) {
                    for (InnerNodeStats is : summary.innerStats()) {
                        if (is.level() == 0 || is.routeCount() <= 0) continue;
                        sum += accumulateOverlap(traffic, is.lower(), is.upper(), is.routeCount(), kMin, range);
                    }
                }
                if (sum > 0.0) {
                    for (int i = 0; i < ROUTE_TRAFFIC_SIZE; i++) {
                        traffic[i] = (float) (traffic[i] / sum);
                    }
                    return traffic;
                }
            }
        }

        // Cold-start prior: aggregate globalPdf[16384] into 64 buckets
        if (globalPdf != null && globalPdf.length > 0) {
            int binsPerBucket = Math.max(1, globalPdf.length / ROUTE_TRAFFIC_SIZE);
            double sum = 0.0;
            for (int b = 0; b < ROUTE_TRAFFIC_SIZE; b++) {
                int start = b * binsPerBucket;
                int end = (b == ROUTE_TRAFFIC_SIZE - 1) ? globalPdf.length : Math.min(globalPdf.length, start + binsPerBucket);
                float acc = 0.0f;
                for (int i = start; i < end; i++) acc += globalPdf[i];
                traffic[b] = acc;
                sum += acc;
            }
            if (sum > 0.0) {
                for (int b = 0; b < ROUTE_TRAFFIC_SIZE; b++) {
                    traffic[b] = (float) (traffic[b] / sum);
                }
                return traffic;
            }
        }

        float uniform = 1.0f / ROUTE_TRAFFIC_SIZE;
        for (int i = 0; i < ROUTE_TRAFFIC_SIZE; i++) traffic[i] = uniform;
        return traffic;
    }

    /**
     * Compute branch-level imbalance vector {@code b_im[64]} from the current tree:
     * for each key-space bucket b, {@code b_im[b] = (entries_b - mean) / (mean + eps)}.
     * Returns zeros on cold start (when the tree is empty).
     */
    public static float[] computeBranchImbalance(Node currentRoot, double kMin, double kMax) {
        float[] imbalance = new float[BRANCH_IMBALANCE_SIZE];
        double range = kMax - kMin;
        if (currentRoot == null || range <= 0) return imbalance;

        double[] bucketLoad = new double[BRANCH_IMBALANCE_SIZE];
        double totalEntries = accumulateTreeLoad(currentRoot, bucketLoad, kMin, range);
        if (totalEntries <= 0.0) return imbalance;

        double mean = totalEntries / BRANCH_IMBALANCE_SIZE;
        for (int b = 0; b < BRANCH_IMBALANCE_SIZE; b++) {
            imbalance[b] = (float) ((bucketLoad[b] - mean) / (mean + 1e-6));
        }
        return imbalance;
    }

    private static double accumulateTreeLoad(Node node, double[] bucketLoad, double kMin, double range) {
        if (node == null) return 0.0;
        if (node instanceof InnerNode) {
            InnerNode inner = (InnerNode) node;
            double total = 0.0;
            for (int i = 0; i < inner.capacity(); i++) {
                Node child = inner.getChild(i);
                if (child != null) total += accumulateTreeLoad(child, bucketLoad, kMin, range);
            }
            return total;
        } else if (node instanceof ColdInnerNode) {
            ColdInnerNode cold = (ColdInnerNode) node;
            double total = 0.0;
            for (int i = 0; i < cold.capacity(); i++) {
                Node child = cold.getChild(i);
                if (child != null) total += accumulateTreeLoad(child, bucketLoad, kMin, range);
            }
            return total;
        } else if (node instanceof Leaf) {
            Leaf leaf = (Leaf) node;
            int entries = leaf.totalEntries();
            if (entries <= 0) return 0.0;
            return accumulateOverlapDouble(bucketLoad, leaf.lower(), leaf.upper(), entries, kMin, range);
        }
        return 0.0;
    }

    private static double accumulateOverlap(float[] buckets, double lo, double hi,
                                            double weight, double kMin, double range) {
        int n = buckets.length;
        double clampedLo = Math.max(kMin, Math.min(kMin + range, lo));
        double clampedHi = Math.max(clampedLo, Math.min(kMin + range, hi));
        double width = clampedHi - clampedLo;
        if (width <= 0.0) {
            int idx = Math.max(0, Math.min(n - 1, (int) ((clampedLo - kMin) / range * n)));
            buckets[idx] += (float) weight;
            return weight;
        }
        int startBin = Math.max(0, Math.min(n - 1, (int) ((clampedLo - kMin) / range * n)));
        int endBin = Math.max(startBin, Math.min(n - 1, (int) ((clampedHi - kMin) / range * n)));
        double bucketWidth = range / n;
        double added = 0.0;
        for (int b = startBin; b <= endBin; b++) {
            double bLo = kMin + b * bucketWidth;
            double bHi = bLo + bucketWidth;
            double overlap = Math.min(clampedHi, bHi) - Math.max(clampedLo, bLo);
            if (overlap > 0.0) {
                double share = weight * (overlap / width);
                buckets[b] += (float) share;
                added += share;
            }
        }
        return added;
    }

    private static double accumulateOverlapDouble(double[] buckets, double lo, double hi,
                                                  double weight, double kMin, double range) {
        int n = buckets.length;
        double clampedLo = Math.max(kMin, Math.min(kMin + range, lo));
        double clampedHi = Math.max(clampedLo, Math.min(kMin + range, hi));
        double width = clampedHi - clampedLo;
        if (width <= 0.0) {
            int idx = Math.max(0, Math.min(n - 1, (int) ((clampedLo - kMin) / range * n)));
            buckets[idx] += weight;
            return weight;
        }
        int startBin = Math.max(0, Math.min(n - 1, (int) ((clampedLo - kMin) / range * n)));
        int endBin = Math.max(startBin, Math.min(n - 1, (int) ((clampedHi - kMin) / range * n)));
        double bucketWidth = range / n;
        double added = 0.0;
        for (int b = startBin; b <= endBin; b++) {
            double bLo = kMin + b * bucketWidth;
            double bHi = bLo + bucketWidth;
            double overlap = Math.min(clampedHi, bHi) - Math.max(clampedLo, bLo);
            if (overlap > 0.0) {
                double share = weight * (overlap / width);
                buckets[b] += share;
                added += share;
            }
        }
        return added;
    }

    // ── GA Search ──

    /**
     * Run GA search via C++ Global_Q_network using the full 4-feature paper state
     * {@code s_R = [PDF, |D|, r, b_im]} and Welford-normalized reward ranking.
     */
    public static RouteConfig search(ThermaStateInference lib, Pointer handle,
                                     float[] globalPdf, float dataSize,
                                     float[] routeTraffic, float[] branchImbalance) {
        float[] outRoot = new float[1];
        float[] outInner = new float[FANOUT_FLAT_SIZE];
        int rc = lib.thermastate_search_v2(
            handle, globalPdf, dataSize, routeTraffic, branchImbalance, outRoot, outInner);
        if (rc != 0) {
            throw new RuntimeException("thermastate_search_v2 failed, rc=" + rc);
        }
        return new RouteConfig((int) Math.round(outRoot[0]), outInner);
    }

    /** Legacy 2-feature overload (defaults r=uniform, b_im=0). */
    public static RouteConfig search(ThermaStateInference lib, Pointer handle,
                                     float[] globalPdf, float dataSize) {
        return search(lib, handle, globalPdf, dataSize, null, null);
    }

    // ── Route Agent Multi-Level Linear Interpolation (Paper Eq. 3-4) ──

    /**
     * Multi-level Route Agent fanout interpolation over {@code M^f in R^{(h-2) x L}}.
     *
     * @param fanOutMatrix [INNER_FANOUT_ROW][256] non-uniform fanout matrix
     * @param layer        0-based non-root internal level index (clamped to available rows)
     * @param positionNorm normalized interval midpoint in [0, 1]
     */
    public static int routeAgentFanout(float[][] fanOutMatrix, int layer, double positionNorm) {
        if (fanOutMatrix == null || fanOutMatrix.length == 0) return 8;
        int row = Math.max(0, Math.min(fanOutMatrix.length - 1, layer));
        return routeAgentFanout(fanOutMatrix[row], positionNorm);
    }

    /**
     * Single-level Route Agent fanout interpolation (Paper Eq. 3-4):
     * {@code x = pos_norm * (L - 1)}, {@code l = floor(x)},
     * {@code f = round((x - l) * p[l+1] + (l + 1 - x) * p[l])}.
     */
    public static int routeAgentFanout(float[] fanOuts, double positionNorm) {
        if (fanOuts == null || fanOuts.length == 0) return 8;
        double clamped = Math.max(0.0, Math.min(1.0, positionNorm));
        double pred = clamped * (fanOuts.length - 1);
        int left = Math.max(0, Math.min(fanOuts.length - 1, (int) pred));
        int right = Math.min(fanOuts.length - 1, left + 1);
        double frac = pred - left;
        double fanout = fanOuts[left] * (1.0 - frac) + fanOuts[right] * frac;
        return Math.max(1, (int) Math.round(fanout));
    }

    // ── Temperature Labeling Pass (Paper Eq. 5-7) ──

    /**
     * Two-pass temperature labeling using real sliding-window access frequencies
     * from {@link TemperatureMonitor} when available; falls back to PDF density
     * on cold start (when monitor is null or has zero recorded ops).
     *
     * <p>Paper Eq. (5)-(7):
     * <pre>
     *   A_ij = log(1 + freq_ij) / log(1 + freq_max)
     *   R_ij = (u_ij - l_ij) / (K_max - K_min)
     *   T_ij = A_ij * (1 + rho * R_ij)
     *   hot  iff T_ij >= tau   (rho = 0.5, tau = 0.3)
     * </pre>
     *
     * @return true if real window frequencies from {@code monitor} were used
     */
    public static boolean labelRegions(Region[] regions,
                                       TemperatureMonitor monitor,
                                       float[] globalPdf,
                                       float dataSize,
                                       double kMin, double kMax) {
        double range = kMax - kMin;
        if (regions == null || regions.length == 0 || range <= 0.0) return false;

        boolean usedMonitor = false;
        MonitorSummary summary = (monitor != null) ? monitor.getSummary() : null;
        if (summary != null && summary.totalOps() > 0 && !summary.leafStats().isEmpty()) {
            double totalMapped = 0.0;
            double[] regionReads = new double[regions.length];
            double[] regionWrites = new double[regions.length];

            for (LeafStats ls : summary.leafStats()) {
                double lsLo = ls.lower();
                double lsHi = ls.upper();
                double lsWidth = lsHi - lsLo;
                long rCnt = ls.readCount();
                long wCnt = ls.writeCount();
                if (rCnt + wCnt <= 0) continue;

                for (int i = 0; i < regions.length; i++) {
                    Region reg = regions[i];
                    double ovLo = Math.max(lsLo, reg.lo);
                    double ovHi = Math.min(lsHi, reg.hi);
                    double share = 0.0;
                    if (lsWidth > 0.0) {
                        if (ovHi > ovLo) share = (ovHi - ovLo) / lsWidth;
                    } else if (lsLo >= reg.lo && lsLo <= reg.hi) {
                        share = 1.0;
                    }
                    if (share > 0.0) {
                        regionReads[i] += rCnt * share;
                        regionWrites[i] += wCnt * share;
                        totalMapped += (rCnt + wCnt) * share;
                    }
                }
            }

            if (totalMapped > 0.0) {
                usedMonitor = true;
                for (int i = 0; i < regions.length; i++) {
                    double total = regionReads[i] + regionWrites[i];
                    regions[i].freq = total;
                    if (total > 0.0) {
                        regions[i].readFreq = regionReads[i] / total;
                        regions[i].writeFreq = regionWrites[i] / total;
                    } else {
                        regions[i].readFreq = 0.5;
                        regions[i].writeFreq = 0.5;
                    }
                }
            }
        }

        if (!usedMonitor) {
            // Cold-start prior: estimate initial frequency from PDF mass
            int pdfLen = (globalPdf != null) ? globalPdf.length : 0;
            for (Region r : regions) {
                double sum = 0.0;
                if (pdfLen > 0) {
                    int loIdx = Math.max(0, Math.min(pdfLen - 1, (int) (pdfLen * (r.lo - kMin) / range)));
                    int hiIdx = Math.max(loIdx, Math.min(pdfLen - 1, (int) (pdfLen * (r.hi - kMin) / range)));
                    for (int i = loIdx; i <= hiIdx; i++) sum += globalPdf[i];
                }
                r.freq = sum * dataSize;
                r.readFreq = 0.5;
                r.writeFreq = 0.5;
            }
        }

        applyHotnessScores(regions, range);
        return usedMonitor;
    }

    /**
     * Cold-start temperature labeling from PDF density only (backward-compatible helper).
     */
    public static void labelTemperatures(Region[] regions, float[] globalPdf,
                                         float dataSize, double kMin, double kMax) {
        labelRegions(regions, null, globalPdf, dataSize, kMin, kMax);
    }

    private static void applyHotnessScores(Region[] regions, double kRange) {
        double freqMax = 0.0;
        for (Region r : regions) {
            if (r.freq > freqMax) freqMax = r.freq;
        }
        double denom = Math.log(1.0 + freqMax);
        for (Region r : regions) {
            double A = (denom > 0.0) ? (Math.log(1.0 + r.freq) / denom) : 0.0;
            double R = (kRange > 0.0) ? ((r.hi - r.lo) / kRange) : 0.0;
            r.hotnessScore = A * (1.0 + RHO * R);
            r.isHot = r.hotnessScore >= TAU;
        }
    }
}
