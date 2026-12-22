import dataclasses
import inspect
import typing

import pytest

from swatter import contracts as c

V3 = tuple[float, float, float]
M3 = tuple[V3, V3, V3]
NONE = type(None)
EXTRA_ATTRIBUTE = "extra_attribute"

DATACLASS_FIELDS = {
    "MosquitoState": [("tick", int), ("pos_world_m", V3), ("vel_world_mps", V3)],
    "MicEvent": [
        ("tick_acquired", int),
        ("tick_arrived", int),
        ("bearing_world_unit", V3),
        ("bearing_sigma_rad", float),
    ],
    "PixelDetection": [
        ("camera_id", int),
        ("tick_acquired", int),
        ("tick_arrived", int),
        ("u_px", float),
        ("v_px", float),
    ],
    "CameraCalibration": [
        ("camera_id", int),
        ("pos_world_m", V3),
        ("rot_world_from_camera", M3),
        ("focal_length_px", tuple[float, float]),
        ("principal_point_px", tuple[float, float]),
        ("width_px", int),
        ("height_px", int),
    ],
    "TargetEstimate": [
        ("tick", int),
        ("pos_world_m", V3),
        ("vel_world_mps", V3),
        ("cov_6x6", tuple[tuple[float, ...], ...]),
    ],
    "SwatterPose": [
        ("tick", int),
        ("center_world_m", V3),
        ("rot_world_from_swatter", M3),
    ],
    "AimCommand": [
        ("tick", int),
        ("strike_point_world_m", V3),
        ("strike_tick", int),
    ],
}

COMPONENT_FIELDS = [
    ("mosquito", "MosquitoModel"),
    ("mic", "MicArray"),
    ("selector", "CameraSelector"),
    ("rig", "CameraRig"),
    ("estimator", "Estimator"),
    ("aim", "AimSource"),
    ("arm", "Arm"),
]

PROTOCOL_METHODS = {
    "MosquitoModel": {
        "reset": (["self", "seed"], lambda: c.MosquitoState),
        "step": (["self"], lambda: c.MosquitoState),
    },
    "MicArray": {
        "sense": (["self", "truth"], lambda: c.MicEvent | None),
    },
    "CameraSelector": {
        "select": (["self", "event"], lambda: tuple[int, ...]),
    },
    "CameraRig": {
        "camera_ids": (["self"], lambda: tuple[int, ...]),
        "calibrations": (["self"], lambda: tuple[c.CameraCalibration, ...]),
        "set_active": (["self", "camera_ids"], lambda: NONE),
        "active": (["self"], lambda: tuple[int, ...]),
        "observe": (["self", "truth"], lambda: tuple[c.PixelDetection, ...]),
    },
    "Estimator": {
        "update": (
            ["self", "tick", "detections"],
            lambda: c.TargetEstimate | None,
        ),
    },
    "AimSource": {
        "aim": (["self", "estimate", "swatter"], lambda: c.AimCommand | None),
    },
    "Arm": {
        "reset": (["self"], lambda: c.SwatterPose),
        "step": (["self", "command"], lambda: c.SwatterPose),
    },
}

PROTOCOL_PARAM_TYPES = {
    ("MosquitoModel", "reset", "seed"): lambda: int,
    ("MicArray", "sense", "truth"): lambda: c.MosquitoState,
    ("CameraSelector", "select", "event"): lambda: c.MicEvent,
    ("CameraRig", "set_active", "camera_ids"): lambda: tuple[int, ...],
    ("CameraRig", "observe", "truth"): lambda: c.MosquitoState,
    ("Estimator", "update", "tick"): lambda: int,
    ("Estimator", "update", "detections"): lambda: tuple[c.PixelDetection, ...],
    ("AimSource", "aim", "estimate"): lambda: c.TargetEstimate,
    ("AimSource", "aim", "swatter"): lambda: c.SwatterPose,
    ("Arm", "step", "command"): lambda: c.AimCommand | None,
}

FORBIDDEN_NAME_PARTS = ("range", "dist", "depth", "target", "truth", "mosquito")

IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
ORIGIN = (0.0, 0.0, 0.0)

INSTANCES = {
    "MosquitoState": lambda: c.MosquitoState(0, ORIGIN, ORIGIN),
    "MicEvent": lambda: c.MicEvent(0, 1, (1.0, 0.0, 0.0), 0.1),
    "PixelDetection": lambda: c.PixelDetection(0, 0, 1, 1.0, 2.0),
    "CameraCalibration": lambda: c.CameraCalibration(
        0, ORIGIN, IDENTITY, (1.0, 1.0), (0.5, 0.5), 4, 4
    ),
    "TargetEstimate": lambda: c.TargetEstimate(0, ORIGIN, ORIGIN, ((0.0,) * 6,) * 6),
    "SwatterPose": lambda: c.SwatterPose(0, ORIGIN, IDENTITY),
    "AimCommand": lambda: c.AimCommand(0, ORIGIN, 1),
}

DATACLASS_NAMES = sorted(DATACLASS_FIELDS)
ALL_DATACLASS_NAMES = [*DATACLASS_NAMES, "Components"]


def test_mic_event_has_no_range_information():
    names = {f.name for f in dataclasses.fields(c.MicEvent)}
    assert names == {
        "tick_acquired",
        "tick_arrived",
        "bearing_world_unit",
        "bearing_sigma_rad",
    }


def test_perception_types_carry_no_world_position():
    names = {f.name for f in dataclasses.fields(c.PixelDetection)}
    assert not any("world" in n for n in names)


def test_all_records_are_frozen():
    for cls in (
        c.MosquitoState,
        c.MicEvent,
        c.PixelDetection,
        c.CameraCalibration,
        c.TargetEstimate,
        c.SwatterPose,
        c.AimCommand,
        c.Components,
    ):
        assert cls.__dataclass_params__.frozen


def test_calibration_carries_geometry_and_nothing_about_the_target():
    names = {f.name for f in dataclasses.fields(c.CameraCalibration)}
    assert names == {
        "camera_id",
        "pos_world_m",
        "rot_world_from_camera",
        "focal_length_px",
        "principal_point_px",
        "width_px",
        "height_px",
    }


def test_estimator_update_sees_only_tick_and_detections():
    assert list(inspect.signature(c.Estimator.update).parameters) == [
        "self",
        "tick",
        "detections",
    ]


def test_aim_source_signature_cannot_see_truth():
    params = inspect.signature(c.AimSource.aim).parameters
    assert list(params) == ["self", "estimate", "swatter"]


def test_vec3_is_a_tuple_of_three_floats():
    assert c.Vec3 == V3


def test_mat3_is_a_tuple_of_three_vec3():
    assert c.Mat3 == M3
    assert c.Mat3 == tuple[c.Vec3, c.Vec3, c.Vec3]


@pytest.mark.parametrize("name", ALL_DATACLASS_NAMES)
def test_contract_is_a_dataclass(name):
    assert dataclasses.is_dataclass(getattr(c, name))


@pytest.mark.parametrize("name", DATACLASS_NAMES)
def test_record_field_names_and_order(name):
    cls = getattr(c, name)
    expected = [n for n, _ in DATACLASS_FIELDS[name]]
    assert [f.name for f in dataclasses.fields(cls)] == expected


@pytest.mark.parametrize("name", DATACLASS_NAMES)
def test_record_field_types(name):
    cls = getattr(c, name)
    hints = typing.get_type_hints(cls)
    expected = dict(DATACLASS_FIELDS[name])
    assert hints == expected


def test_components_field_names_and_order():
    expected = [n for n, _ in COMPONENT_FIELDS]
    assert [f.name for f in dataclasses.fields(c.Components)] == expected


def test_components_field_types():
    hints = typing.get_type_hints(c.Components)
    expected = {n: getattr(c, t) for n, t in COMPONENT_FIELDS}
    assert hints == expected


@pytest.mark.parametrize("name", DATACLASS_NAMES)
def test_records_are_immutable(name):
    instance = INSTANCES[name]()
    first_field = dataclasses.fields(instance)[0].name
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(instance, first_field, 99)


@pytest.mark.parametrize("name", DATACLASS_NAMES)
def test_records_cannot_gain_new_attributes(name):
    instance = INSTANCES[name]()
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(instance, EXTRA_ATTRIBUTE, 1)


@pytest.mark.parametrize("name", DATACLASS_NAMES)
def test_records_construct_positionally_in_declared_order(name):
    instance = INSTANCES[name]()
    values = [getattr(instance, f.name) for f in dataclasses.fields(instance)]
    assert type(instance)(*values) == instance


@pytest.mark.parametrize("name", DATACLASS_NAMES)
def test_records_are_hashable_and_equal_by_value(name):
    assert INSTANCES[name]() == INSTANCES[name]()
    assert hash(INSTANCES[name]()) == hash(INSTANCES[name]())


@pytest.mark.parametrize("name", ["MicEvent", "PixelDetection", "CameraCalibration"])
def test_sensor_facing_records_hide_target_range_and_position(name):
    names = [f.name for f in dataclasses.fields(getattr(c, name))]
    leaked = [n for n in names for part in FORBIDDEN_NAME_PARTS if part in n]
    assert leaked == []


@pytest.mark.parametrize(
    "name",
    sorted(PROTOCOL_METHODS),
)
def test_protocol_is_a_protocol_class(name):
    cls = getattr(c, name)
    assert inspect.isclass(cls)
    assert getattr(cls, "_is_protocol", False) is True


@pytest.mark.parametrize("name", sorted(PROTOCOL_METHODS))
def test_protocol_public_method_names(name):
    cls = getattr(c, name)
    public = {
        n
        for n, v in vars(cls).items()
        if inspect.isfunction(v) and not n.startswith("_")
    }
    assert public == set(PROTOCOL_METHODS[name])


@pytest.mark.parametrize(
    ("proto", "method"),
    [(p, m) for p, ms in sorted(PROTOCOL_METHODS.items()) for m in sorted(ms)],
)
def test_protocol_method_parameter_names(proto, method):
    func = getattr(getattr(c, proto), method)
    expected_params, _ = PROTOCOL_METHODS[proto][method]
    assert list(inspect.signature(func).parameters) == expected_params


@pytest.mark.parametrize(
    ("proto", "method"),
    [(p, m) for p, ms in sorted(PROTOCOL_METHODS.items()) for m in sorted(ms)],
)
def test_protocol_method_return_annotation(proto, method):
    func = getattr(getattr(c, proto), method)
    _, expected_return = PROTOCOL_METHODS[proto][method]
    assert typing.get_type_hints(func)["return"] == expected_return()


@pytest.mark.parametrize(("proto", "method", "param"), sorted(PROTOCOL_PARAM_TYPES))
def test_protocol_method_parameter_annotation(proto, method, param):
    func = getattr(getattr(c, proto), method)
    expected = PROTOCOL_PARAM_TYPES[(proto, method, param)]()
    assert typing.get_type_hints(func)[param] == expected


@pytest.mark.parametrize(
    ("proto", "method"),
    [(p, m) for p, ms in sorted(PROTOCOL_METHODS.items()) for m in sorted(ms)],
)
def test_protocol_method_has_no_extra_annotated_parameters(proto, method):
    func = getattr(getattr(c, proto), method)
    expected_params, _ = PROTOCOL_METHODS[proto][method]
    annotated = set(typing.get_type_hints(func)) - {"return"}
    assert annotated == set(expected_params) - {"self"}


@pytest.mark.parametrize("proto", ["Estimator", "CameraSelector", "AimSource"])
def test_decision_protocols_take_no_mosquito_state(proto):
    cls = getattr(c, proto)
    for func in (v for v in vars(cls).values() if inspect.isfunction(v)):
        hints = typing.get_type_hints(func)
        assert c.MosquitoState not in hints.values()
