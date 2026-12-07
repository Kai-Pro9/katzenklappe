from katzenklappe.decision import CatObservation, DecisionConfig, DecisionEngine, Event

CFG = DecisionConfig(frames_required=3, window_s=2.0, open_duration_s=8.0, prey_lockout_s=300.0)


def own(prey=0.0, conf=0.95, name="minka"):
    return CatObservation(name, conf, prey)


def foreign(conf=0.95):
    return CatObservation("fremd", conf, 0.0)


def engine():
    return DecisionEngine(CFG, ["minka", "felix"])


def feed(e, frames, t0=0.0, dt=0.1):
    d = None
    for i, f in enumerate(frames):
        d = e.update(f, now=t0 + i * dt)
    return d


def test_stays_closed_without_cat():
    e = engine()
    assert not feed(e, [[], [], []]).open


def test_opens_after_enough_frames():
    e = engine()
    assert not e.update([own()], now=0.0).open
    assert not e.update([own()], now=0.1).open
    d = e.update([own()], now=0.2)
    assert d.open and Event.OPENED in d.events


def test_closes_after_open_duration():
    e = engine()
    feed(e, [[own()]] * 3)
    assert e.update([], now=5.0).open
    d = e.update([], now=8.3)
    assert not d.open and Event.CLOSED in d.events


def test_low_confidence_does_not_open():
    e = engine()
    assert not feed(e, [[own(conf=0.6)]] * 10).open


def test_prey_blocks_and_locks_out():
    e = engine()
    feed(e, [[own()]] * 3)
    d = e.update([own(prey=0.8)], now=0.5)
    assert not d.open and Event.PREY in d.events
    # Auch ohne Beute bleibt die Klappe während der Sperrzeit zu
    assert not feed(e, [[own()]] * 10, t0=10.0).open
    # Nach der Sperrzeit wieder normal
    assert feed(e, [[own()]] * 3, t0=400.0).open


def test_uncertain_prey_prevents_opening():
    e = engine()
    assert not feed(e, [[own(prey=0.3)]] * 10).open


def test_foreign_cat_never_opens_and_closes_immediately():
    e = engine()
    decisions = [e.update([foreign()], now=i * 0.1) for i in range(5)]
    assert not any(d.open for d in decisions)
    assert sum(Event.FOREIGN in d.events for d in decisions) == 1  # nur einmal melden
    e = engine()
    feed(e, [[own()]] * 3)
    assert not e.update([foreign()], now=0.4).open


def test_own_cat_with_foreign_cat_stays_closed():
    e = engine()
    assert not feed(e, [[own(), foreign(conf=0.5)]] * 10).open


def test_old_frames_fall_out_of_window():
    e = engine()
    e.update([own()], now=0.0)
    e.update([own()], now=0.1)
    assert not e.update([own()], now=5.0).open
