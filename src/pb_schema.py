"""Protobuf message classes built at runtime (no protoc).

Must match proto/skeleton.proto; checked in tests/test_pipeline.py.
"""
from google.protobuf import descriptor_pb2, descriptor_pool

try:  # protobuf >= 4.21
    from google.protobuf.message_factory import GetMessageClass as _get_cls
except ImportError:  # pragma: no cover - versi lama
    from google.protobuf import message_factory as _mf

    _factory = _mf.MessageFactory()

    def _get_cls(desc):
        return _factory.GetPrototype(desc)

F = descriptor_pb2.FieldDescriptorProto
T_UINT32, T_BOOL, T_FLOAT, T_STRING, T_DOUBLE, T_SINT32, T_MSG = (
    F.TYPE_UINT32, F.TYPE_BOOL, F.TYPE_FLOAT, F.TYPE_STRING, F.TYPE_DOUBLE, F.TYPE_SINT32, F.TYPE_MESSAGE,
)
OPT, REP = F.LABEL_OPTIONAL, F.LABEL_REPEATED

SCHEMA = {
    "Frame": [
        ("frame_id", 1, T_UINT32, OPT, None),
        ("timestamp_ms", 2, T_UINT32, OPT, None),
        ("detected", 3, T_BOOL, OPT, None),
        ("landmarks", 4, T_FLOAT, REP, None),
    ],
    "Sequence": [
        ("sequence_id", 1, T_STRING, OPT, None),
        ("fps", 2, T_FLOAT, OPT, None),
        ("landmark_count", 3, T_UINT32, OPT, None),
        ("attribute_count", 4, T_UINT32, OPT, None),
        ("frames", 5, T_MSG, REP, ".skeletonbench.Frame"),
    ],
    "QuantizedSequence": [
        ("sequence_id", 1, T_STRING, OPT, None),
        ("fps", 2, T_FLOAT, OPT, None),
        ("landmark_count", 3, T_UINT32, OPT, None),
        ("attribute_count", 4, T_UINT32, OPT, None),
        ("coord_step", 5, T_DOUBLE, OPT, None),
        ("visibility_step", 6, T_DOUBLE, OPT, None),
        ("frame_id", 7, T_UINT32, REP, None),
        ("timestamp_ms", 8, T_UINT32, REP, None),
        ("detected", 9, T_BOOL, REP, None),
        ("deltas", 10, T_SINT32, REP, None),
    ],
}


def _build():
    fdp = descriptor_pb2.FileDescriptorProto(
        name="skeleton.proto", package="skeletonbench", syntax="proto3"
    )
    for msg_name, fields in SCHEMA.items():
        m = fdp.message_type.add(name=msg_name)
        for name, num, typ, label, type_name in fields:
            f = m.field.add(name=name, number=num, type=typ, label=label)
            if type_name:
                f.type_name = type_name
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fdp)
    return {n: _get_cls(pool.FindMessageTypeByName(f"skeletonbench.{n}")) for n in SCHEMA}


_CLASSES = _build()
Frame = _CLASSES["Frame"]
Sequence = _CLASSES["Sequence"]
QuantizedSequence = _CLASSES["QuantizedSequence"]
