/*
 * Copyright (c) 2025-2026 ADA Lab, Soochow University
 */

package thermastate.state;

import org.apache.flink.api.common.state.StateDescriptor;
import org.apache.flink.api.common.state.ValueState;
import org.apache.flink.api.common.typeutils.TypeSerializer;
import org.apache.flink.runtime.state.internal.InternalValueState;

/**
 * ValueState backed by ThermaStateMap (ThermaIndex learned index).
 *
 * Each state instance stores values for all keys in a single ThermaStateMap,
 * keyed by composite string: "{stateName}|{namespace}|{key}".
 */
public class ThermaValueState<K, N, V> implements InternalValueState<K, N, V> {

    private final ThermaKeyedStateBackend<K> backend;
    private final StateDescriptor<?, V> stateDesc;
    private final int sid;
    private N currentNamespace;

    ThermaValueState(ThermaKeyedStateBackend<K> backend, StateDescriptor<?, V> stateDesc) {
        this.backend = backend;
        this.stateDesc = stateDesc;
        this.sid = backend.getStateId(stateDesc.getName());
    }

    // --- InternalKvState ---

    @Override
    public void setCurrentNamespace(N namespace) {
        this.currentNamespace = namespace;
    }

    @Override
    public TypeSerializer<K> getKeySerializer() {
        return backend.getKeySerializer();
    }

    @Override
    public TypeSerializer<N> getNamespaceSerializer() {
        throw new UnsupportedOperationException("namespace serializer not available");
    }

    @SuppressWarnings("unchecked")
    @Override
    public TypeSerializer<V> getValueSerializer() {
        return (TypeSerializer<V>) stateDesc.getSerializer();
    }

    @Override
    public byte[] getSerializedValue(
            byte[] serializedKeyAndNamespace,
            TypeSerializer<K> safeKeySerializer,
            TypeSerializer<N> safeNamespaceSerializer,
            TypeSerializer<V> safeValueSerializer) {
        throw new UnsupportedOperationException("queryable state not supported");
    }

    @Override
    public StateIncrementalVisitor<K, N, V> getStateIncrementalVisitor(
            int recommendedMaxNumberOfReturnedRecords) {
        throw new UnsupportedOperationException("state iteration not supported");
    }

    // --- ValueState ---

    @Override
    @SuppressWarnings("unchecked")
    public V value() {
        return read();
    }

    @Override
    public void update(V value) {
        if (value == null) {
            clear();
            return;
        }
        double encoded = encodedKey();
        Object next = NamespaceTable.put(
            backend.getStateStore().get(encoded), currentNamespace, value);
        backend.getStateStore().put(encoded, next);
    }

    @Override
    public void clear() {
        double encoded = encodedKey();
        Object next = NamespaceTable.remove(
            backend.getStateStore().get(encoded), currentNamespace);
        if (next == null) {
            backend.getStateStore().remove(encoded);
        } else {
            backend.getStateStore().put(encoded, next);
        }
    }

    private double encodedKey() {
        return backend.encodeKey(sid, backend.getCurrentKey());
    }

    @SuppressWarnings("unchecked")
    private V read() {
        return (V) NamespaceTable.get(backend.getStateStore().get(encodedKey()), currentNamespace);
    }

    @Override
    public String toString() {
        return "ThermaValueState{name=" + stateDesc.getName() + "}";
    }
}
