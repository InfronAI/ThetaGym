"""Action semantics shared by replay and live training."""

ACTS = ("keep", "undo", "inspect", "lower_lr", "reset_optimizer", "clip", "restore", "stop")
CHANGES = (1, 3, 4, 5, 6)
EVENTS = ("ok", "labels", "rate", "input", "silent", "gradient", "moment")
ARCHS = ("mlp", "cnn", "pool", "resnet", "transformer")
OPTS = ("adam", "adamw", "sgd")
STAGES = 6
TAIL = 32
DIM = 36


def require(ok, message):
    if not ok:
        raise ValueError(message)


def case(seed, events, arch="mlp", dataset=10, optimizer="adam", steps=5120):
    require(
        type(seed) is int
        and 0 <= seed < 2**31
        and dataset in (10, 100)
        and arch in ARCHS
        and optimizer in OPTS
        and steps in (1280, 5120)
        and len(events) == 6
        and all(e in EVENTS for e in events),
        "Bad long-run episode",
    )
    return {
        "seed": seed,
        "events": list(events),
        "arch": arch,
        "dataset": dataset,
        "optimizer": optimizer,
        "steps": steps,
    }


def done(path):
    return (
        len(path) == STAGES
        or sum(a in CHANGES for a in path) == 2
        or (bool(path) and path[-1] == 7)
    )


def histories(path=()):
    yield path
    if not done(path):
        for a in (0, *CHANGES, 7):
            yield from histories((*path, a))


def key(path):
    return "s" + "".join(map(str, path))


def validate(record):
    c = record["case"]
    require(case(**c) == c, "Bad task")
    nodes, ends = record["nodes"], record["ends"]
    require(len(nodes) == 81 and len(ends) == 487, "Incomplete eight-action tree")
    for p in histories():
        k = key(p)
        if done(p):
            r = ends[k]
            executed = c["steps"] - TAIL - 64 * (STAGES - len(p)) if p[-1] == 7 else c["steps"]
            retained = executed - 16 * p.count(1) - 64 * p.count(6)
            require(
                type(r["correct"]) is int
                and 0 <= r["correct"] <= 4167
                and r["updates"] == executed
                and r["retained"] == retained,
                "Invalid terminal",
            )
        else:
            import math

            s = nodes[k]
            require(
                len(s) == 18
                and all(math.isfinite(v) for v in s)
                and s[13] in (0, 1)
                and min(s[16:]) >= 0
                and max(map(abs, s[14:16])) < 1.0001,
                "Invalid observation",
            )
    return record
