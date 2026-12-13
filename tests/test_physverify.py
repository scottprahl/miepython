"""Physics checks of miepython against references written from the literature, not from the code.

Each reference below cites where it comes from.  None is derived from miepython itself:

* Rayleigh limits, Bohren & Huffman (1983) §5.2, eqs. 5.8 and 5.11: for a small sphere,
  Qsca = 8/3 x^4 |K|^2 and Qabs = 4 x Im(K) with K = (m^2 - 1)/(m^2 + 2) and B&H's
  m = n + ik, each with a relative O(x^2) correction (eqs. 5.12 to 5.14).
* Perfectly conducting sphere, Jackson, Classical Electrodynamics, 3rd ed., eqs. 10.15 and 10.16:
  dσ/dΩ = k^4 a^6 [5/8 (1 + cos^2 θ) - cos θ], which integrates to Qsca = 10/3 x^4, gives g = -2/5,
  and gives Qback = 4π (dσ/dΩ)(π) / (π a^2) = 9 x^4.
* Optical theorem, B&H eq. 4.76: Qext = 4 Re S(0) / x^2, with S1(0) = S2(0) (B&H §4.4.4).
* Angular integrals, B&H §4.4: Csca = (π/k^2) ∫ (|S1|^2 + |S2|^2) dμ, so
  Qsca = (1/x^2) ∫ (|S1|^2 + |S2|^2) dμ and g = ∫ μ (|S1|^2 + |S2|^2) dμ / (x^2 Qsca);
  backscattering, B&H eq. 4.82: Qback = 4 |S1(π)|^2 / x^2.
* Energy conservation, B&H §3.4 (Poynting's theorem): the net inward flux of the time-averaged
  Poynting vector ½ Re(E × H*) through any surface enclosing the sphere is the absorbed power, and the
  outward flux of the scattered field alone is the scattered power.  So the net flux is zero for a
  lossless sphere.

``S1_S2(..., norm="wiscombe")`` returns the unnormalized amplitudes of B&H, which these formulas use.
"""

import numpy as np
import pytest

import miepython as mie
from miepython import rayleigh

# physverify is a local development tool; conda-forge and the GitHub jobs run without it
check_order = pytest.importorskip("physverify").check_order
field = pytest.importorskip("miepython.field")


def _ratio(m_bh):
    """Return the polarizability ratio K = (m^2 - 1)/(m^2 + 2) of B&H eq. 5.7, using B&H's sign of m."""
    return (m_bh**2 - 1) / (m_bh**2 + 2)


def _gauss_legendre(n_points):
    """Return Gauss-Legendre nodes and weights on [-1, 1].

    The rule is exact for polynomials of degree 2 n_points - 1.
    """
    return np.polynomial.legendre.leggauss(n_points)


def _n_terms(x):
    """Return Wiscombe's (1980) number of terms, x + 4.05 x^(1/3) + 2, written from his paper."""
    return int(x + 4.05 * x ** (1 / 3) + 2)


class TestRayleighLimitOrder:
    """The exact series approaches the small-particle limits with a relative error of O(x^2).

    x plays the role of the step size h in the order fit.  Every x keeps |m| x >= 0.1, so
    ``single_sphere`` evaluates the full series rather than its small-particle shortcut.
    """

    XS = np.array([0.4, 0.28, 0.2, 0.14, 0.1, 0.07])

    def test_dielectric_qsca(self):
        """Qsca / (8/3 x^4 |K|^2) - 1 = O(x^2) for a lossless sphere (B&H eqs. 5.8, 5.12)."""
        m = 1.5
        errors = [mie.efficiencies_mx(m, x)[1] / (8 / 3 * x**4 * abs(_ratio(m)) ** 2) - 1 for x in self.XS]
        result = check_order(self.XS, errors, expected=2)
        assert result.status == "PASS", result.message

    def test_absorbing_qabs(self):
        """Qabs / (4 x Im K) - 1 = O(x^2) for an absorbing sphere (B&H eqs. 5.11, 5.13).

        B&H write m = n + ik and miepython m = n - ik, so the sphere is passed conjugated.
        """
        m_bh = 1.5 + 0.1j
        errors = []
        for x in self.XS:
            qext, qsca, _, _ = mie.efficiencies_mx(np.conj(m_bh), x)
            errors.append((qext - qsca) / (4 * x * _ratio(m_bh).imag) - 1)
        result = check_order(self.XS, errors, expected=2)
        assert result.status == "PASS", result.message

    @pytest.mark.parametrize("index, reference", [(1, 10 / 3), (2, 9.0)], ids=["qsca", "qback"])
    def test_conductor_efficiency(self, index, reference):
        """Qsca -> 10/3 x^4 and Qback -> 9 x^4 for a perfect conductor (Jackson eq. 10.16).

        m = 0 is the exact perfect conductor, and its shortcut is taken only for x < 0.1.
        """
        xs = self.XS[self.XS >= 0.1]
        errors = [mie.efficiencies_mx(0, x)[index] / (reference * x**4) - 1 for x in xs]
        result = check_order(xs, errors, expected=2)
        assert result.status == "PASS", result.message

    def test_conductor_asymmetry(self):
        """The asymmetry parameter g -> -2/5 for a perfect conductor (Jackson eq. 10.16, integrated)."""
        xs = self.XS[self.XS >= 0.1]
        errors = [mie.efficiencies_mx(0, x)[3] + 2 / 5 for x in xs]
        result = check_order(xs, errors, expected=2)
        assert result.status == "PASS", result.message

    def test_rayleigh_module_qsca(self):
        """``rayleigh.efficiencies_mx`` is the leading term, so its relative error is O(x^2)."""
        m = 1.5
        errors = [rayleigh.efficiencies_mx(m, x)[1] / mie.efficiencies_mx(m, x)[1] - 1 for x in self.XS]
        result = check_order(self.XS, errors, expected=2)
        assert result.status == "PASS", result.message

    def test_rayleigh_module_qext_goes_beyond_x2(self):
        """The rayleigh module adds B&H's relative x^2 correction to absorption, so its error is higher order.

        Its docstring claims the correction but no order beyond it, so this checks only
        that the observed order is at least 3, not that it equals any particular value.
        """
        m = np.conj(1.5 + 0.1j)
        errors = [rayleigh.efficiencies_mx(m, x)[0] / mie.efficiencies_mx(m, x)[0] - 1 for x in self.XS]
        result = check_order(self.XS, errors, expected=3, tol_low=0, tol_high=3)
        assert result.status == "PASS", result.message


CASES = [
    (1.5, 1.0),
    (1.5 - 0.2j, 5.0),
    (1.33, 50.0),
    (2.0 - 1.0j, 20.0),
    (1.1, 200.0),
    (0, 3.0),
]
CASE_IDS = ["dielectric", "lossy", "water-like", "metal-like", "large", "conductor"]


@pytest.mark.parametrize("m, x", CASES, ids=CASE_IDS)
class TestExactIdentities:
    """Identities that hold at every size, checked to round-off."""

    def test_optical_theorem(self, m, x):
        """Qext = 4 Re S(0) / x^2 and S1(0) = S2(0) (B&H eq. 4.76, §4.4.4)."""
        qext, _, _, _ = mie.efficiencies_mx(m, x)
        s1, s2 = mie.S1_S2(m, x, np.array([1.0]), norm="wiscombe")
        assert s1[0] == pytest.approx(s2[0], rel=1e-14)
        assert 4 * s1[0].real / x**2 == pytest.approx(qext, rel=1e-13)

    def test_angular_integrals(self, m, x):
        """Qsca and g from integrating |S1|^2 + |S2|^2 over angle agree with ``efficiencies_mx`` (B&H §4.4).

        |S1|^2 + |S2|^2 is a polynomial in μ of degree about 2 n_terms, so a Gauss-Legendre rule
        with n_terms + 20 points integrates it exactly.  This compares a sum over angles with
        the series ``efficiencies_mx`` sums over orders.
        """
        _, qsca, _, g = mie.efficiencies_mx(m, x)
        mu, weights = _gauss_legendre(_n_terms(x) + 20)
        s1, s2 = mie.S1_S2(m, x, mu, norm="wiscombe")
        intensity = np.abs(s1) ** 2 + np.abs(s2) ** 2
        qsca_quad = np.sum(weights * intensity) / x**2
        g_quad = np.sum(weights * intensity * mu) / (x**2 * qsca_quad)
        assert qsca_quad == pytest.approx(qsca, rel=1e-10)
        assert g_quad == pytest.approx(g, abs=1e-11)

    def test_backscattering(self, m, x):
        """Qback = 4 |S1(π)|^2 / x^2 (B&H eq. 4.82)."""
        _, _, qback, _ = mie.efficiencies_mx(m, x)
        s1, _ = mie.S1_S2(m, x, np.array([-1.0]), norm="wiscombe")
        assert 4 * abs(s1[0]) ** 2 / x**2 == pytest.approx(qback, rel=1e-13)


@pytest.mark.parametrize("m", [1.33, 1.5, 1.6, 2.5])
@pytest.mark.parametrize("x", [0.5, 3.0, 30.0])
def test_lossless_sphere_conserves_energy(m, x):
    """A lossless sphere absorbs nothing, so Qext = Qsca (B&H §3.4)."""
    qext, qsca, _, _ = mie.efficiencies_mx(m, x)
    assert qext == pytest.approx(qsca, rel=1e-12)


def _poynting_fluxes(m_sphere, lambda0=1.0, d_sphere=0.8, n_env=1.33, radius_factor=1.7):
    """Return (net inward flux, scattered outward flux), each as an efficiency.

    The sphere r = radius_factor · a is covered by Gauss-Legendre nodes in cos θ and
    equally spaced nodes in φ.  The fields vary as cos φ and sin φ, so the Poynting vector
    has harmonics up to 2φ, which 8 equally spaced points integrate exactly.

    The fluxes are divided by the incident intensity taken from the same calls
    (total minus scattered field), so the result does not depend on the units or sign
    convention ``h_near`` uses for H.
    """
    a = d_sphere / 2
    radius = radius_factor * a
    mu, w_mu = _gauss_legendre(80)
    n_phi = 8
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    theta, phi = np.meshgrid(np.arccos(mu), phi, indexing="ij")
    weights = np.repeat(w_mu[:, np.newaxis], n_phi, axis=1) * (2 * np.pi / n_phi)
    r = np.full_like(theta, radius)

    e_tot, h_tot = field.eh_near(lambda0, d_sphere, m_sphere, n_env, r, theta, phi)
    e_sca, h_sca = field.eh_near(lambda0, d_sphere, m_sphere, n_env, r, theta, phi, include_incident=False)
    e_inc, h_inc = e_tot - e_sca, h_tot - h_sca

    def radial(e, h):
        # (E × H*)_r = E_θ H_φ* - E_φ H_θ* in spherical components (r, θ, φ)
        return 0.5 * np.real(e[1] * np.conj(h[2]) - e[2] * np.conj(h[1]))

    # incident intensity: z component of ½ Re(E × H*), with z = r cos θ - θ sin θ
    s_vec = 0.5 * np.real(np.cross(np.moveaxis(e_inc, 0, -1), np.conj(np.moveaxis(h_inc, 0, -1))))
    s_z = s_vec[..., 0] * np.cos(theta) - s_vec[..., 1] * np.sin(theta)
    intensity = s_z.mean()
    assert np.std(s_z) < 1e-10 * abs(intensity), "incident field is not a uniform plane wave"

    cross_section_scale = intensity * np.pi * a**2
    net_inward = -np.sum(weights * radial(e_tot, h_tot)) * radius**2 / cross_section_scale
    scattered = np.sum(weights * radial(e_sca, h_sca)) * radius**2 / cross_section_scale
    return net_inward, scattered


@pytest.mark.parametrize("m_sphere", [1.6 + 0j, 1.6 - 0.3j, 0.2 - 3.0j], ids=["lossless", "lossy", "metal-like"])
def test_poynting_flux_balance(m_sphere):
    """The near fields carry the absorbed and scattered power that ``efficiencies`` reports (B&H §3.4).

    Net inward flux of the total field = Qabs (zero when lossless), and outward flux of the
    scattered field = Qsca.  This checks the field module against the coefficient series
    through energy conservation alone.
    """
    lambda0, d_sphere, n_env = 1.0, 0.8, 1.33
    qext, qsca, _, _ = mie.efficiencies(m_sphere, d_sphere, lambda0, n_env)
    net_inward, scattered = _poynting_fluxes(m_sphere, lambda0, d_sphere, n_env)
    assert net_inward == pytest.approx(qext - qsca, abs=1e-10)
    assert scattered == pytest.approx(qsca, rel=1e-10)


@pytest.mark.parametrize(
    "m, x, rtol",
    [
        (1.5, 0.099 / 1.5, 1e-8),
        (1.5 - 0.5j, 0.099 / abs(1.5 - 0.5j), 1e-6),
        (3 - 2j, 0.099 / abs(3 - 2j), 1e-6),
        (0, 0.099, 1e-7),
    ],
    ids=["dielectric", "lossy", "metal-like", "conductor"],
)
def test_small_sphere_shortcut_matches_series(m, x, rtol):
    """Just below the switch, the small-particle shortcut agrees with the full series.

    ``single_sphere`` uses an analytic small-particle form when |m| x < 0.1 (x < 0.1 for a
    conductor) and n_pole = 0.  A nonzero n_pole bypasses it, so summing every order's
    electric and magnetic parts gives the full series at the same x.  rtol bounds the
    jump at the switch.
    """
    qext, qsca, _, _ = mie.efficiencies_mx(m, x)
    orders = range(1, _n_terms(x) + 1)
    parts = [mie.efficiencies_mx(m, x, n_pole=n, e_field=e)[:2] for n in orders for e in (True, False)]
    qext_series, qsca_series = np.sum(parts, axis=0)
    assert qext == pytest.approx(qext_series, rel=rtol)
    assert qsca == pytest.approx(qsca_series, rel=rtol)


def _conductor_series(x):
    """Return (qsca, qback, g) for a perfect conductor from B&H's series over a_n and b_n.

    Qsca is B&H eq. 4.61, g the sum in B&H §4.5 and Qback eq. 4.82; the coefficients
    come from ``coefficients``, which never takes the small-particle shortcut.
    """
    a, b = mie.coefficients(0, x, n_pole=_n_terms(x) + 4)
    n = np.arange(1, len(a) + 1)
    qsca = 2 / x**2 * np.sum((2 * n + 1) * (np.abs(a) ** 2 + np.abs(b) ** 2))
    n1 = n[:-1]
    cross = np.sum(n1 * (n1 + 2) / (n1 + 1) * np.real(a[:-1] * np.conj(a[1:]) + b[:-1] * np.conj(b[1:])))
    cross += np.sum((2 * n + 1) / (n * (n + 1)) * np.real(a * np.conj(b)))
    g = 4 / (x**2 * qsca) * cross
    qback = np.abs(np.sum((2 * n + 1) * (-1) ** n * (a - b))) ** 2 / x**2
    return qsca, qback, g


@pytest.mark.parametrize("quantity", ["qsca", "qback", "g"])
def test_conductor_shortcut_order(quantity):
    """The perfect-conductor shortcut keeps every term through relative x^4, so its error is O(x^6).

    Its comment claims that order; the reference is the full series of ``_conductor_series``.
    """
    xs = np.array([0.099, 0.07, 0.05, 0.035, 0.025])
    errors = []
    for x in xs:
        _, qsca, qback, g = mie.efficiencies_mx(0, x)
        ref_qsca, ref_qback, ref_g = _conductor_series(x)
        errors.append({"qsca": qsca / ref_qsca - 1, "qback": qback / ref_qback - 1, "g": g - ref_g}[quantity])
    result = check_order(xs, errors, expected=6, floor=1e-14)
    assert result.status == "PASS", result.message
