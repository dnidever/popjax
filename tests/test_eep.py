import numpy as np
import pytest

from popjax.eep import iso_to_eep, neep, parsec_hb_labels, PARSEC_SEGMENTS, PARSEC_HB_SEGMENTS, TIP_LABEL


def fake_iso(n=300):
    mini = np.linspace(0.1, 1.0, n) ** 1.0
    mini[-80:] = 0.95 + np.linspace(0, 1e-3, 80)  # giants: tiny mass range
    label = np.r_[np.ones(n - 120, int), np.full(40, 2), np.full(80, 3)]
    logte = np.r_[np.linspace(3.5, 3.8, n - 120), np.linspace(3.8, 3.7, 40), np.linspace(3.7, 3.6, 80)]
    logl = np.r_[np.linspace(-2.5, 0.5, n - 120), np.linspace(0.5, 0.7, 40), np.linspace(0.7, 3.3, 80)]
    mini[n - 120:n - 80] = np.linspace(mini[n - 121] + 1e-3, 0.95 - 1e-5, 40)
    return mini, logte, logl, 4 - logl, mini * 0.99, label


def test_shapes_and_mass_conservation():
    mini, te, l, g, mc, lab = fake_iso()
    v, _ = iso_to_eep(mini, te, l, g, mc, lab)
    assert v.shape == (neep(PARSEC_SEGMENTS), 6)
    # endpoints reproduced
    assert np.isclose(10 ** v[0, 4], mini[0])
    assert np.isclose(10 ** v[-1, 4], mini[-1])
    assert np.isclose(v[-1, 1], l[-1])
    # IMF intervals sum to the full initial-mass range
    assert np.isclose(np.sum(10 ** v[:, 5]), mini[-1] - mini[0], rtol=1e-8)
    # Mini monotone along EEPs
    assert np.all(np.diff(v[:, 4]) >= 0)


def test_missing_segment_raises():
    mini, te, l, g, mc, lab = fake_iso()
    lab[lab == 3] = 4
    with pytest.raises(ValueError):
        iso_to_eep(mini, te, l, g, mc, lab)


def test_parsec_hb_segments():
    mini, te, l, g, mc, lab = fake_iso()
    # append core He burning (label 4, with a stray 3 inside it), early AGB (7) and a stray 7 after 8
    n4, n7 = 60, 30
    m0 = mini[-1]
    mini = np.r_[mini, m0 + 1e-6 + np.linspace(0, 2e-4, n4), m0 + 3e-4 + np.linspace(0, 1e-4, n7 + 3)]
    te = np.r_[te, np.linspace(3.75, 3.68, n4), np.linspace(3.66, 3.55, n7 + 3)]
    l = np.r_[l, np.full(n4, 1.7), np.linspace(1.8, 3.0, n7 + 3)]
    g = 4 - l
    mc = mini * 0.8
    lab4 = np.full(n4, 4); lab4[20] = 3
    lab = np.r_[lab, lab4, np.full(n7, 7), [8, 7, 8]]
    new = parsec_hb_labels(lab)
    assert np.sum(new == TIP_LABEL) == 1 and np.where(new == TIP_LABEL)[0][0] == len(fake_iso()[0]) - 1
    assert np.all(np.diff(new[(new > 1) & (new != TIP_LABEL)]) >= 0)
    v, _ = iso_to_eep(mini, te, l, g, mc, new, segments=PARSEC_HB_SEGMENTS)
    assert v.shape == (neep(PARSEC_HB_SEGMENTS), 6) == (731, 6)
    assert np.isclose(np.sum(10 ** v[:, 5]), mini[np.where(new == 7)[0][-1]] - mini[0], rtol=1e-8)
    assert np.isclose(v[480, 0], te[len(fake_iso()[0]) - 1])     # tip at EEP 480
    assert np.isclose(v[500, 0], 3.75)                            # ZAHB at EEP 500


def test_parsec_hb_labels_without_eagb():
    lab = np.r_[np.ones(5, int), [2, 2, 3, 3, 3], [4, 4, 4], [8, 8, 8, 9]]
    new = parsec_hb_labels(lab)
    assert list(new[-4:]) == [7, 7, 8, 9] and new[9] == TIP_LABEL and np.sum(new == TIP_LABEL) == 1
