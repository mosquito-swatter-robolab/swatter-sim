"""Single-axis interventions for experiment 27, paired to the stock .60 cm stop."""
import difflib
import inspect


def apply(arm, scene, vida, output):
    if arm == "height":
        x, y, z = scene._BANANA_LOCAL_CM
        scene._BANANA_LOCAL_CM = (x, y, z - .1)
        return
    original = inspect.getsource(vida.main)
    line = "                walk_act = pw(cuerpo.obs_caminar(gw.futuro(65, WALK_EVERY * CTRL_DT, speed, yaw_rate)))"
    assert original.count(line) == 1
    change = "                if j == 1 and en_comida:\n                    yaw_rate = float(np.clip(bearing, -2., 2.))\n"
    source = original.replace(line, change + line)
    (output / "policy.diff").write_text("".join(difflib.unified_diff(original.splitlines(True), source.splitlines(True))), encoding="utf-8")
    exec(compile(source, inspect.getfile(vida.main), "exec"), vars(vida))

