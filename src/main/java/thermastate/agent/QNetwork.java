/*
 * Copyright (c) 2025-2026 ADA Lab, Soochow University
 */

package thermastate.agent;

import com.sun.jna.Pointer;
import thermastate.index.Configuration;

/**
 * Java wrapper around the native Global_Q_network + Welford RewardScalar.
 *
 * Usage:
 *   QNetwork qn = QNetwork.load("/path/to/AC_Q_Net.pt", "/path/to/AC_Q_Scalar.pt");
 *   float[][] cost = qn.predict(pdfs, dataSizes, routeTraffics, branchImbalances, rootFanouts, innerFanouts);
 *   qn.close();
 */
public final class QNetwork implements AutoCloseable {

    public static final int PDF_SIZE = 16384;
    public static final int ROUTE_TRAFFIC_SIZE = 64;
    public static final int BRANCH_IMBALANCE_SIZE = 64;
    public static final int INNER_FANOUT_SIZE = Configuration.INNER_FANOUT_SIZE;
    public static final int OUTPUT_SIZE = 2;

    private final ThermaStateInference lib;
    private final Pointer handle;

    private QNetwork(ThermaStateInference lib, Pointer handle) {
        this.lib = lib;
        this.handle = handle;
    }

    /** Load model from file paths. Returns null if load fails. */
    public static QNetwork load(String modelPath, String scalarPath) {
        ThermaStateInference lib = ThermaStateInference.instance();
        if (lib == null) throw new RuntimeException("Native inference library not available");
        Pointer handle = lib.thermastate_load(modelPath, scalarPath);
        if (handle == null) {
            throw new RuntimeException("Failed to load native model: " + modelPath);
        }
        return new QNetwork(lib, handle);
    }

    /**
     * Batch predict with full 4-feature Route Agent state s_R = [PDF, |D|, r, b_im].
     */
    public float[][] predict(float[][] pdf,
                             float[] dataSize,
                             float[][] routeTraffic,
                             float[][] branchImbalance,
                             float[] rootFanout,
                             float[][] innerFanout) {
        int n = pdf.length;
        if (n == 0) return new float[0][0];

        float[] packedPdf = new float[n * PDF_SIZE];
        float[] packedTraffic = new float[n * ROUTE_TRAFFIC_SIZE];
        float[] packedImbalance = new float[n * BRANCH_IMBALANCE_SIZE];
        float[] packedInner = new float[n * INNER_FANOUT_SIZE];
        for (int i = 0; i < n; i++) {
            System.arraycopy(pdf[i], 0, packedPdf, i * PDF_SIZE, PDF_SIZE);
            System.arraycopy(routeTraffic[i], 0, packedTraffic, i * ROUTE_TRAFFIC_SIZE, ROUTE_TRAFFIC_SIZE);
            System.arraycopy(branchImbalance[i], 0, packedImbalance, i * BRANCH_IMBALANCE_SIZE, BRANCH_IMBALANCE_SIZE);
            System.arraycopy(innerFanout[i], 0, packedInner, i * INNER_FANOUT_SIZE,
                             Math.min(innerFanout[i].length, INNER_FANOUT_SIZE));
        }

        float[] output = new float[n * OUTPUT_SIZE];
        int rc = lib.thermastate_predict_v2(handle, packedPdf, dataSize,
                                            packedTraffic, packedImbalance,
                                            rootFanout, packedInner, n, output);
        if (rc != 0) {
            throw new RuntimeException("Native inference failed, rc=" + rc);
        }

        float[][] result = new float[n][OUTPUT_SIZE];
        for (int i = 0; i < n; i++) {
            result[i][0] = output[i * OUTPUT_SIZE];
            result[i][1] = output[i * OUTPUT_SIZE + 1];
        }
        return result;
    }

    /**
     * Batch predict — legacy 2-feature convenience overload.
     */
    public float[][] predict(float[][] pdf,
                             float[] dataSize,
                             float[] rootFanout,
                             float[][] innerFanout) {
        int n = pdf.length;
        if (n == 0) return new float[0][0];

        float[] packedPdf = new float[n * PDF_SIZE];
        float[] packedInner = new float[n * INNER_FANOUT_SIZE];
        for (int i = 0; i < n; i++) {
            System.arraycopy(pdf[i], 0, packedPdf, i * PDF_SIZE, PDF_SIZE);
            System.arraycopy(innerFanout[i], 0, packedInner, i * INNER_FANOUT_SIZE,
                             Math.min(innerFanout[i].length, INNER_FANOUT_SIZE));
        }

        float[] output = new float[n * OUTPUT_SIZE];
        int rc = lib.thermastate_predict(handle, packedPdf, dataSize, rootFanout,
                                          packedInner, n, output);
        if (rc != 0) {
            throw new RuntimeException("Native inference failed, rc=" + rc);
        }

        float[][] result = new float[n][OUTPUT_SIZE];
        for (int i = 0; i < n; i++) {
            result[i][0] = output[i * OUTPUT_SIZE];
            result[i][1] = output[i * OUTPUT_SIZE + 1];
        }
        return result;
    }

    /** Single-candidate convenience method. */
    public float[] predictSingle(float[] pdf, float dataSize, float rootFanout, float[] innerFanout) {
        return predict(new float[][]{pdf},
                       new float[]{dataSize},
                       new float[]{rootFanout},
                       new float[][]{innerFanout})[0];
    }

    @Override
    public void close() {
        if (handle != null) {
            lib.thermastate_free(handle);
        }
    }
}
