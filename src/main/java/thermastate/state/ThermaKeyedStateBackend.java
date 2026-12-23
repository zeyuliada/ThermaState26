/*
 * Copyright (c) 2025-2026 ADA Lab, Soochow University
 */

package thermastate.state;

import org.apache.flink.api.common.ExecutionConfig;
import org.apache.flink.api.common.state.State;
import org.apache.flink.api.common.functions.AggregateFunction;
import org.apache.flink.api.common.state.AggregatingStateDescriptor;
import org.apache.flink.api.common.state.StateDescriptor;
import org.apache.flink.api.common.typeutils.TypeSerializer;
import org.apache.flink.api.java.tuple.Tuple2;
import org.apache.flink.core.fs.CloseableRegistry;
import org.apache.flink.core.fs.FSDataInputStream;
import org.apache.flink.core.memory.DataInputViewStreamWrapper;
import org.apache.flink.core.memory.DataOutputViewStreamWrapper;
import org.apache.flink.runtime.checkpoint.CheckpointOptions;
import org.apache.flink.util.InstantiationUtil;
import org.apache.flink.runtime.query.TaskKvStateRegistry;
import org.apache.flink.runtime.state.*;
import org.apache.flink.runtime.state.heap.HeapPriorityQueueElement;
import org.apache.flink.runtime.state.heap.HeapPriorityQueueSet;
import org.apache.flink.runtime.state.heap.InternalKeyContext;
import org.apache.flink.runtime.state.PriorityComparator;
import org.apache.flink.runtime.state.KeyExtractorFunction;
import org.apache.flink.runtime.state.Keyed;
import org.apache.flink.runtime.state.internal.InternalValueState;
import org.apache.flink.runtime.state.metrics.LatencyTrackingStateConfig;
import org.apache.flink.runtime.state.ttl.TtlTimeProvider;
import org.apache.flink.runtime.util.NonClosingInputStreamDecorator;
import org.apache.flink.runtime.util.NonClosingOutputStreamDecorator;

import thermastate.ThermaStateMap;
import thermastate.index.Configuration;
import thermastate.index.KeyEncoder;

import java.io.*;
import java.util.*;
import java.util.concurrent.FutureTask;
import java.util.concurrent.RunnableFuture;
import java.util.stream.Stream;

/**
 * ThermaState KeyedStateBackend — keyed state stored in a ThermaStateMap
 * backed by the HITS learned index.
 */
public class ThermaKeyedStateBackend<K> extends AbstractKeyedStateBackend<K> {

    private static final StreamCompressionDecorator NOOP_COMPRESSION =
        new StreamCompressionDecorator() {
            @Override
            protected OutputStream decorateWithCompression(
                    NonClosingOutputStreamDecorator stream) {
                return stream;
            }
            @Override
            protected InputStream decorateWithCompression(
                    NonClosingInputStreamDecorator stream) {
                return stream;
            }
        };

    private static final int CHECKPOINT_MAGIC = 0x54485354; // "THST"
    private static final int CHECKPOINT_VERSION = 1;
    private static final byte SER_FLINK = 1;
    private static final byte SER_JAVA = 2;

    private static final class StateMeta {
        final int sid;
        final String name;
        final TypeSerializer<Object> namespaceSerializer;
        final TypeSerializer<Object> valueSerializer;

        @SuppressWarnings("unchecked")
        StateMeta(int sid, String name, TypeSerializer<?> namespaceSerializer, TypeSerializer<?> valueSerializer) {
            this.sid = sid;
            this.name = name;
            this.namespaceSerializer = (TypeSerializer<Object>) namespaceSerializer;
            this.valueSerializer = (TypeSerializer<Object>) valueSerializer;
        }
    }

    private static final class SerializedMeta {
        final int sid;
        final String name;
        final byte[] nsSerializerBytes;
        final byte[] valSerializerBytes;

        SerializedMeta(int sid, String name, byte[] nsSerializerBytes, byte[] valSerializerBytes) {
            this.sid = sid;
            this.name = name;
            this.nsSerializerBytes = nsSerializerBytes;
            this.valSerializerBytes = valSerializerBytes;
        }
    }

    private static final class SerializedSlot {
        final byte nsTag;
        final byte[] nsBytes;
        final byte valTag;
        final byte[] valBytes;

        SerializedSlot(byte nsTag, byte[] nsBytes, byte valTag, byte[] valBytes) {
            this.nsTag = nsTag;
            this.nsBytes = nsBytes;
            this.valTag = valTag;
            this.valBytes = valBytes;
        }
    }

    private static final class SerializedEntry {
        final double encodedKey;
        final List<SerializedSlot> slots;

        SerializedEntry(double encodedKey, List<SerializedSlot> slots) {
            this.encodedKey = encodedKey;
            this.slots = slots;
        }
    }

    private final ThermaStateMap<Object> stateStore;
    private final Map<String, InternalValueState<K, VoidNamespace, ?>> states;
    private final Map<String, Integer> stateIds;
    private final Map<Integer, StateMeta> stateMetaById;
    private int nextStateId;
    private final Configuration indexConfiguration;
    private volatile long lastCompletedCheckpointId = -1L;
    private volatile long lastAbortedCheckpointId = -1L;

    @SuppressWarnings("unchecked")
    public ThermaKeyedStateBackend(
            TaskKvStateRegistry kvStateRegistry,
            TypeSerializer<K> keySerializer,
            ClassLoader userCodeClassLoader,
            ExecutionConfig executionConfig,
            TtlTimeProvider ttlTimeProvider,
            LatencyTrackingStateConfig latencyTrackingStateConfig,
            CloseableRegistry cancelStreamRegistry,
            KeyGroupRange keyGroupRange,
            int numberOfKeyGroups,
            Collection<KeyedStateHandle> stateHandles) {
        this(kvStateRegistry, keySerializer, userCodeClassLoader, executionConfig,
             ttlTimeProvider, latencyTrackingStateConfig, cancelStreamRegistry,
             keyGroupRange, numberOfKeyGroups, stateHandles, null);
    }

    @SuppressWarnings("unchecked")
    public ThermaKeyedStateBackend(
            TaskKvStateRegistry kvStateRegistry,
            TypeSerializer<K> keySerializer,
            ClassLoader userCodeClassLoader,
            ExecutionConfig executionConfig,
            TtlTimeProvider ttlTimeProvider,
            LatencyTrackingStateConfig latencyTrackingStateConfig,
            CloseableRegistry cancelStreamRegistry,
            KeyGroupRange keyGroupRange,
            int numberOfKeyGroups,
            Collection<KeyedStateHandle> stateHandles,
            Configuration indexConfig) {
        this(kvStateRegistry, keySerializer, userCodeClassLoader, executionConfig,
             ttlTimeProvider, latencyTrackingStateConfig, cancelStreamRegistry,
             keyGroupRange, numberOfKeyGroups, stateHandles, indexConfig,
             null, null, null, 0);
    }

    @SuppressWarnings("unchecked")
    public ThermaKeyedStateBackend(
            TaskKvStateRegistry kvStateRegistry,
            TypeSerializer<K> keySerializer,
            ClassLoader userCodeClassLoader,
            ExecutionConfig executionConfig,
            TtlTimeProvider ttlTimeProvider,
            LatencyTrackingStateConfig latencyTrackingStateConfig,
            CloseableRegistry cancelStreamRegistry,
            KeyGroupRange keyGroupRange,
            int numberOfKeyGroups,
            Collection<KeyedStateHandle> stateHandles,
            Configuration indexConfig,
            String globalModelPath, String globalScalarPath,
            String leafModelPath, int bootstrapThreshold) {
        this(kvStateRegistry, keySerializer, userCodeClassLoader, executionConfig,
             ttlTimeProvider, latencyTrackingStateConfig, cancelStreamRegistry,
             keyGroupRange, numberOfKeyGroups, stateHandles, indexConfig,
             globalModelPath, globalScalarPath, leafModelPath, bootstrapThreshold,
             true, ThermaStateMap.DEFAULT_REORG_INTERVAL_MS);
    }

    @SuppressWarnings("unchecked")
    public ThermaKeyedStateBackend(
            TaskKvStateRegistry kvStateRegistry,
            TypeSerializer<K> keySerializer,
            ClassLoader userCodeClassLoader,
            ExecutionConfig executionConfig,
            TtlTimeProvider ttlTimeProvider,
            LatencyTrackingStateConfig latencyTrackingStateConfig,
            CloseableRegistry cancelStreamRegistry,
            KeyGroupRange keyGroupRange,
            int numberOfKeyGroups,
            Collection<KeyedStateHandle> stateHandles,
            Configuration indexConfig,
            String globalModelPath, String globalScalarPath,
            String leafModelPath, int bootstrapThreshold,
            boolean reorgEnabled, long reorgIntervalMs) {

        super(kvStateRegistry, keySerializer, userCodeClassLoader, executionConfig,
              ttlTimeProvider, latencyTrackingStateConfig, cancelStreamRegistry,
              NOOP_COMPRESSION, new ThermaKeyContext(keyGroupRange, numberOfKeyGroups));

        this.indexConfiguration = (indexConfig != null) ? indexConfig : ThermaStateMap.defaultConfiguration();
        if (keyGroupRange != null && keyGroupRange.getNumberOfKeyGroups() > 0) {
            this.stateStore = ThermaStateMap.createForKeyGroupRange(
                this.indexConfiguration,
                keyGroupRange.getStartKeyGroup(),
                keyGroupRange.getEndKeyGroup());
        } else {
            this.stateStore = ThermaStateMap.create(this.indexConfiguration);
        }
        this.states = new HashMap<>();
        this.stateIds = new HashMap<>();
        this.stateMetaById = new HashMap<>();
        this.nextStateId = 0;

        // Wire model paths + bootstrap if configured
        boolean hasGlobal = globalModelPath != null && !globalModelPath.isEmpty()
                         && globalScalarPath != null && !globalScalarPath.isEmpty();
        boolean hasLeaf = leafModelPath != null && !leafModelPath.isEmpty();

        if (hasGlobal || hasLeaf) {
            stateStore.setModelPaths(
                hasGlobal ? globalModelPath : null,
                hasGlobal ? globalScalarPath : null,
                hasLeaf ? leafModelPath : null);
        }

        if (bootstrapThreshold > 0) {
            stateStore.enableBootstrap(bootstrapThreshold);
            System.out.println("[ThermaState] bootstrap enabled: threshold=" + bootstrapThreshold
                + " routeAgent=" + hasGlobal + " treePlan=" + hasLeaf);
        }

        if (stateHandles != null && !stateHandles.isEmpty()) {
            try {
                restoreFromStateHandles(stateHandles);
            } catch (IOException e) {
                throw new UncheckedIOException("Failed to restore ThermaState from checkpoint handles", e);
            }
        }

        if (reorgEnabled) {
            stateStore.enableAdaptation(reorgIntervalMs);
        }
    }

    /** The Configuration used to build the underlying Index. */
    public Configuration getIndexConfiguration() {
        return indexConfiguration;
    }

    ThermaStateMap<Object> getStateStore() {
        return stateStore;
    }

    /** Allocate or look up a stable sid for a state descriptor name. */
    int getStateId(String stateName) {
        return stateIds.computeIfAbsent(stateName, k -> nextStateId++);
    }

    /** Encode ⟨kg, sid, uk⟩ for the current user key. Windows live inside the value. */
    double encodeKey(int sid, K key) {
        int kg = getCurrentKeyGroupIndex();
        long uk = ThermaStateMap.hashUserKey(key);
        return KeyEncoder.encode(kg, sid, uk);
    }

    // -- PriorityQueueSetFactory --

    @SuppressWarnings("unchecked")
    @Override
    public <T extends HeapPriorityQueueElement & PriorityComparable<? super T> & Keyed<?>>
            KeyGroupedInternalPriorityQueue<T> create(String stateName, TypeSerializer<T> typeSerializer) {
        return new HeapPriorityQueueSet<>(
                PriorityComparator.forPriorityComparableObjects(),
                KeyExtractorFunction.forKeyedObjects(),
                128,
                getKeyGroupRange(),
                getNumberOfKeyGroups());
    }

    // -- State creation --

    @SuppressWarnings("unchecked")
    @Override
    public <N, SV, SEV, S extends State, IS extends S> IS createOrUpdateInternalState(
            TypeSerializer<N> namespaceSerializer,
            StateDescriptor<S, SV> stateDesc,
            StateSnapshotTransformer.StateSnapshotTransformFactory<SEV> snapshotTransform)
            throws Exception {

        String name = stateDesc.getName();

        if (stateDesc.getType() == StateDescriptor.Type.AGGREGATING) {
            @SuppressWarnings("rawtypes")
            AggregatingStateDescriptor<?, ?, ?> aggDesc =
                (AggregatingStateDescriptor<?, ?, ?>) stateDesc;
            AggregateFunction<?, ?, ?> aggFn = aggDesc.getAggregateFunction();
            int sid = getStateId(name);
            stateMetaById.put(sid, new StateMeta(sid, name, namespaceSerializer, stateDesc.getSerializer()));
            ThermaAggregatingState<K, N, ?, ?, ?> state =
                new ThermaAggregatingState<>(this, stateDesc, aggFn);
            @SuppressWarnings({"unchecked", "rawtypes"})
            IS result = (IS) state;
            return result;
        }

        if (stateDesc.getType() != StateDescriptor.Type.VALUE) {
            throw new UnsupportedOperationException(
                "ThermaState only supports ValueState and AggregatingState. Got: "
                    + stateDesc.getType());
        }

        int sid = getStateId(name);
        stateMetaById.put(sid, new StateMeta(sid, name, namespaceSerializer, stateDesc.getSerializer()));

        if (states.containsKey(name)) {
            return (IS) states.get(name);
        }

        ThermaValueState<K, N, SV> state = new ThermaValueState<>(this, stateDesc);
        states.put(name, (InternalValueState<K, VoidNamespace, ?>) state);
        publishQueryableStateIfEnabled(stateDesc, state);
        return (IS) state;
    }

    // -- Key iteration --

    @Override
    public <N> Stream<K> getKeys(String state, N namespace) {
        return Stream.empty();
    }

    @Override
    public <N> Stream<Tuple2<K, N>> getKeysAndNamespaces(String state) {
        return Stream.empty();
    }

    @Override
    public int numKeyValueStateEntries() {
        return stateStore.size();
    }

    // -- Snapshot --

    @Override
    public boolean isSafeToReuseKVState() {
        return true;
    }

    @Override
    public RunnableFuture<SnapshotResult<KeyedStateHandle>> snapshot(
            long checkpointId, long timestamp,
            CheckpointStreamFactory streamFactory,
            CheckpointOptions checkpointOptions) throws Exception {

        final KeyGroupRange kgRange = getKeyGroupRange();
        if (kgRange == null || kgRange.getNumberOfKeyGroups() <= 0) {
            return new FutureTask<>(SnapshotResult::empty);
        }

        // Synchronous phase: capture consistent state entries and serialize payloads
        // immediately so concurrent task-thread mutations (including mutable accumulators
        // and non-Serializable namespaces such as TimeWindow) cannot corrupt the snapshot.
        final List<SerializedMeta> metas = new ArrayList<>(stateMetaById.size());
        for (StateMeta meta : stateMetaById.values()) {
            byte[] nsSer = (meta.namespaceSerializer != null)
                ? InstantiationUtil.serializeObject(meta.namespaceSerializer) : new byte[0];
            byte[] valSer = (meta.valueSerializer != null)
                ? InstantiationUtil.serializeObject(meta.valueSerializer) : new byte[0];
            metas.add(new SerializedMeta(meta.sid, meta.name, nsSer, valSer));
        }

        final Map<Integer, List<SerializedEntry>> byKeyGroup = new TreeMap<>();
        final List<Map.Entry<Double, Object>> rawEntries = stateStore.snapshotEntries();
        for (Map.Entry<Double, Object> entry : rawEntries) {
            double encodedKey = entry.getKey();
            int kg = KeyEncoder.keyGroup(encodedKey);
            if (!kgRange.contains(kg)) {
                continue;
            }
            Map<Object, Object> slotsCopy = NamespaceTable.copy(entry.getValue());
            if (slotsCopy.isEmpty()) {
                continue;
            }
            int sid = KeyEncoder.stateId(encodedKey);
            StateMeta meta = stateMetaById.get(sid);

            List<SerializedSlot> serializedSlots = new ArrayList<>(slotsCopy.size());
            for (Map.Entry<Object, Object> slot : slotsCopy.entrySet()) {
                byte nsTag;
                byte[] nsBytes;
                byte valTag;
                byte[] valBytes;
                if (meta != null && meta.namespaceSerializer != null) {
                    nsTag = SER_FLINK;
                    nsBytes = serializeWithFlink(meta.namespaceSerializer, slot.getKey());
                } else {
                    nsTag = SER_JAVA;
                    nsBytes = InstantiationUtil.serializeObject(slot.getKey());
                }
                if (meta != null && meta.valueSerializer != null) {
                    valTag = SER_FLINK;
                    valBytes = serializeWithFlink(meta.valueSerializer, slot.getValue());
                } else {
                    valTag = SER_JAVA;
                    valBytes = InstantiationUtil.serializeObject(slot.getValue());
                }
                serializedSlots.add(new SerializedSlot(nsTag, nsBytes, valTag, valBytes));
            }
            byKeyGroup
                .computeIfAbsent(kg, k -> new ArrayList<>())
                .add(new SerializedEntry(encodedKey, serializedSlots));
        }

        if (byKeyGroup.isEmpty() && metas.isEmpty()) {
            return new FutureTask<>(SnapshotResult::empty);
        }

        // Asynchronous phase: stream per-KeyGroup blocks to checkpoint storage.
        return new FutureTask<>(() -> {
            CheckpointStateOutputStream out =
                streamFactory.createCheckpointStateOutputStream(CheckpointedStateScope.EXCLUSIVE);
            cancelStreamRegistry.registerCloseable(out);
            try {
                int startKg = kgRange.getStartKeyGroup();
                int numKgs = kgRange.getNumberOfKeyGroups();
                long[] offsets = new long[numKgs];
                Arrays.fill(offsets, -1L);
                DataOutputViewStreamWrapper dos = new DataOutputViewStreamWrapper(out);

                for (int i = 0; i < numKgs; i++) {
                    int kg = startKg + i;
                    List<SerializedEntry> entries = byKeyGroup.get(kg);
                    if (entries == null || entries.isEmpty()) {
                        continue;
                    }
                    offsets[i] = out.getPos();
                    dos.writeInt(CHECKPOINT_MAGIC);
                    dos.writeInt(CHECKPOINT_VERSION);
                    dos.writeInt(kg);

                    dos.writeInt(metas.size());
                    for (SerializedMeta m : metas) {
                        dos.writeInt(m.sid);
                        dos.writeUTF(m.name);
                        dos.writeInt(m.nsSerializerBytes.length);
                        dos.write(m.nsSerializerBytes);
                        dos.writeInt(m.valSerializerBytes.length);
                        dos.write(m.valSerializerBytes);
                    }

                    dos.writeInt(entries.size());
                    for (SerializedEntry se : entries) {
                        dos.writeDouble(se.encodedKey);
                        dos.writeInt(se.slots.size());
                        for (SerializedSlot slot : se.slots) {
                            dos.writeByte(slot.nsTag);
                            dos.writeInt(slot.nsBytes.length);
                            dos.write(slot.nsBytes);
                            dos.writeByte(slot.valTag);
                            dos.writeInt(slot.valBytes.length);
                            dos.write(slot.valBytes);
                        }
                    }
                }

                dos.flush();
                StreamStateHandle handle = out.closeAndGetHandle();
                if (handle == null) {
                    return SnapshotResult.empty();
                }
                KeyGroupRangeOffsets rangeOffsets = new KeyGroupRangeOffsets(kgRange, offsets);
                return SnapshotResult.of(new KeyGroupsStateHandle(rangeOffsets, handle));
            } finally {
                cancelStreamRegistry.unregisterCloseable(out);
            }
        });
    }

    private void restoreFromStateHandles(Collection<KeyedStateHandle> stateHandles) throws IOException {
        KeyGroupRange kgRange = getKeyGroupRange();
        for (KeyedStateHandle rawHandle : stateHandles) {
            if (rawHandle == null) {
                continue;
            }
            if (!(rawHandle instanceof KeyGroupsStateHandle)) {
                throw new IOException(
                    "Unsupported KeyedStateHandle type for ThermaState: " + rawHandle.getClass().getName());
            }
            KeyGroupsStateHandle kgHandle = (KeyGroupsStateHandle) rawHandle;
            KeyGroupRange intersection = kgHandle.getKeyGroupRange().getIntersection(kgRange);
            if (intersection == null || intersection.getNumberOfKeyGroups() <= 0) {
                continue;
            }
            FSDataInputStream in = kgHandle.openInputStream();
            cancelStreamRegistry.registerCloseable(in);
            try {
                DataInputViewStreamWrapper dis = new DataInputViewStreamWrapper(in);
                for (int kg : intersection) {
                    long offset = kgHandle.getOffsetForKeyGroup(kg);
                    if (offset < 0L) {
                        continue;
                    }
                    in.seek(offset);
                    int magic = dis.readInt();
                    int version = dis.readInt();
                    if (magic != CHECKPOINT_MAGIC || version != CHECKPOINT_VERSION) {
                        throw new IOException(
                            "Invalid ThermaState checkpoint header: magic=0x"
                                + Integer.toHexString(magic) + ", version=" + version);
                    }
                    int readKg = dis.readInt();
                    if (readKg != kg) {
                        throw new IOException("KeyGroup mismatch in checkpoint: expected " + kg + ", got " + readKg);
                    }

                    int metaCount = dis.readInt();
                    Map<Integer, StateMeta> restoredMetas = new HashMap<>(metaCount);
                    for (int m = 0; m < metaCount; m++) {
                        int sid = dis.readInt();
                        String name = dis.readUTF();
                        byte[] nsSerBytes = readBytes(dis);
                        byte[] valSerBytes = readBytes(dis);
                        TypeSerializer<?> nsSer = nsSerBytes.length > 0
                            ? deserializeObject(nsSerBytes) : null;
                        TypeSerializer<?> valSer = valSerBytes.length > 0
                            ? deserializeObject(valSerBytes) : null;
                        StateMeta meta = new StateMeta(sid, name, nsSer, valSer);
                        restoredMetas.put(sid, meta);
                        stateIds.putIfAbsent(name, sid);
                        if (sid >= nextStateId) {
                            nextStateId = sid + 1;
                        }
                        stateMetaById.putIfAbsent(sid, meta);
                    }

                    int entryCount = dis.readInt();
                    for (int e = 0; e < entryCount; e++) {
                        double encodedKey = dis.readDouble();
                        int sid = KeyEncoder.stateId(encodedKey);
                        StateMeta meta = restoredMetas.getOrDefault(sid, stateMetaById.get(sid));
                        int slotCount = dis.readInt();
                        Map<Object, Object> slots = new HashMap<>(slotCount);
                        for (int s = 0; s < slotCount; s++) {
                            byte nsTag = dis.readByte();
                            byte[] nsBytes = readBytes(dis);
                            byte valTag = dis.readByte();
                            byte[] valBytes = readBytes(dis);
                            Object ns = deserializeValue(nsTag, nsBytes,
                                meta != null ? meta.namespaceSerializer : null);
                            Object val = deserializeValue(valTag, valBytes,
                                meta != null ? meta.valueSerializer : null);
                            slots.put(ns, val);
                        }
                        Object table = NamespaceTable.fromMap(slots);
                        if (table != null) {
                            stateStore.restoreEntry(encodedKey, table);
                        }
                    }
                }
            } finally {
                cancelStreamRegistry.unregisterCloseable(in);
                in.close();
            }
        }

        // Complete bootstrap in one shot if recovery already filled the buffer.
        if (!stateStore.isBootstrapComplete()
                && stateStore.getBootstrapThreshold() > 0
                && stateStore.getBootstrapBufferSize() >= stateStore.getBootstrapThreshold()) {
            stateStore.finishBootstrap();
        }
    }

    private static byte[] serializeWithFlink(TypeSerializer<Object> serializer, Object value) throws IOException {
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        DataOutputViewStreamWrapper out = new DataOutputViewStreamWrapper(baos);
        serializer.serialize(value, out);
        out.flush();
        return baos.toByteArray();
    }

    private Object deserializeValue(byte tag, byte[] bytes, TypeSerializer<Object> serializer) throws IOException {
        if (tag == SER_FLINK && serializer != null) {
            ByteArrayInputStream bais = new ByteArrayInputStream(bytes);
            DataInputViewStreamWrapper in = new DataInputViewStreamWrapper(bais);
            return serializer.deserialize(in);
        }
        return deserializeObject(bytes);
    }

    @SuppressWarnings("unchecked")
    private <T> T deserializeObject(byte[] bytes) throws IOException {
        try {
            return InstantiationUtil.deserializeObject(bytes, userCodeClassLoader);
        } catch (ClassNotFoundException e) {
            throw new IOException("Failed to deserialize checkpoint payload", e);
        }
    }

    private static byte[] readBytes(DataInputViewStreamWrapper dis) throws IOException {
        int len = dis.readInt();
        if (len <= 0) {
            return new byte[0];
        }
        byte[] buf = new byte[len];
        dis.readFully(buf);
        return buf;
    }

    @Override
    public SavepointResources<K> savepoint() {
        return null;
    }

    @Override
    public void notifyCheckpointComplete(long checkpointId) {
        this.lastCompletedCheckpointId = checkpointId;
    }

    @Override
    public void notifyCheckpointAborted(long checkpointId) {
        this.lastAbortedCheckpointId = checkpointId;
    }

    long getLastCompletedCheckpointId() {
        return lastCompletedCheckpointId;
    }

    long getLastAbortedCheckpointId() {
        return lastAbortedCheckpointId;
    }

    @Override
    public void dispose() {
        stateStore.close();
        super.dispose();
    }

    @Override
    public void close() throws IOException {
        stateStore.close();
        super.close();
    }

    // -- InternalKeyContext delegating impl --

    private static class ThermaKeyContext<K> implements InternalKeyContext<K> {
        private final KeyGroupRange keyGroupRange;
        private final int numberOfKeyGroups;
        private K currentKey;
        private int currentKeyGroupIndex;

        ThermaKeyContext(KeyGroupRange keyGroupRange, int numberOfKeyGroups) {
            this.keyGroupRange = keyGroupRange;
            this.numberOfKeyGroups = numberOfKeyGroups;
        }

        @Override public K getCurrentKey() { return currentKey; }
        @Override public int getCurrentKeyGroupIndex() { return currentKeyGroupIndex; }
        @Override public int getNumberOfKeyGroups() { return numberOfKeyGroups; }
        @Override public KeyGroupRange getKeyGroupRange() { return keyGroupRange; }
        @Override public void setCurrentKey(K key) { this.currentKey = key; }
        @Override public void setCurrentKeyGroupIndex(int idx) { this.currentKeyGroupIndex = idx; }
    }
}
