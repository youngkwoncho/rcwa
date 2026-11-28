"""
GAA nanosheet target, channel-direction (x-z) cross-section, one contacted-poly
pitch (CPP) per unit cell.  Process state: after inner-spacer formation, before
S/D epitaxy (the state at which the SiGe lateral recess / inner spacer is measured).

Every z-slice is piecewise constant in x, so each layer is described by a list of
segments (x0, x1, material) covering [0, CPP).  The gate is centred at x = CPP/2.

    z  ^ air
       |  [ air | SiN | poly gate (Lg) | SiN | air ]          Hg     (gate layer)
       |  [ air |        Si sheet (Wf)        | air ]          Tsi    \
       |  [ air | IS | SiGe (Wf-2 dIS) | IS | air ]            Tsg     | x Nsheet
       |  ...                                                         /
       |  [ air |        Si sub-fin (Wf)      | air ]          Drec   (S/D recess)
       v  Si substrate (semi-infinite)

    Wf = Lg + 2 Wsp  (gate footprint = poly + two outer spacers)
    IS = inner spacer (SiN), width dIS, flush with the outer-spacer face
"""
from dataclasses import dataclass, asdict, replace

import numpy as np

PARAM_NAMES = ['Lg', 'Wsp', 'dIS', 'Tsi', 'Tsg', 'Hg', 'Drec']
PARAM_LABELS = {
    'Lg': 'gate CD  L_g', 'Wsp': 'outer spacer  W_sp', 'dIS': 'inner spacer depth  d_IS',
    'Tsi': 'Si sheet  T_Si', 'Tsg': 'SiGe layer  T_SiGe', 'Hg': 'gate height  H_g',
    'Drec': 'S/D recess into sub-fin  D_rec',
}


@dataclass(frozen=True)
class GAAParams:
    CPP: float = 48.0     # contacted poly pitch (grating period), nm
    Lg: float = 16.0      # dummy-gate CD
    Wsp: float = 6.0      # outer spacer thickness
    dIS: float = 5.0      # SiGe lateral recess = inner-spacer depth
    Tsi: float = 5.0      # Si channel sheet thickness
    Tsg: float = 10.0     # SiGe sacrificial layer thickness
    Hg: float = 40.0      # dummy gate height above the stack
    Drec: float = 10.0    # S/D cavity depth below the bottom SiGe
    Nsheet: int = 3

    def with_(self, **kw):
        return replace(self, **kw)

    def vector(self):
        return np.array([getattr(self, k) for k in PARAM_NAMES])

    def as_dict(self):
        return asdict(self)


@dataclass
class Slab:
    thickness: float
    segments: list            # [(x0, x1, material), ...] covering [0, period)
    name: str = ''

    def key(self):
        return tuple((round(a, 9), round(b, 9), m) for a, b, m in self.segments)


def _centered(period, parts):
    """parts = [(width, material), ...] centred at period/2, air elsewhere."""
    total = sum(w for w, _ in parts)
    x = period / 2 - total / 2
    if x < 0:
        raise ValueError('Structure wider than the period')
    segs = [(0.0, x, 'air')]
    for w, m in parts:
        segs.append((x, x + w, m))
        x += w
    segs.append((x, period, 'air'))
    return [s for s in segs if s[1] - s[0] > 1e-12]


def build_slabs(p: GAAParams):
    if p.dIS > p.Wsp + p.Lg / 2:
        raise ValueError('Inner spacer deeper than half the footprint')
    Wf = p.Lg + 2 * p.Wsp
    L = p.CPP
    slabs = [Slab(p.Hg, _centered(L, [(p.Wsp, 'SiN'), (p.Lg, 'poly'), (p.Wsp, 'SiN')]), 'gate')]
    for i in range(p.Nsheet):
        slabs.append(Slab(p.Tsi, _centered(L, [(Wf, 'Si')]), f'Si sheet {i + 1}'))
        slabs.append(Slab(p.Tsg, _centered(L, [(p.dIS, 'SiN'), (Wf - 2 * p.dIS, 'SiGe'), (p.dIS, 'SiN')]),
                          f'SiGe {i + 1}'))
    if p.Drec > 0:
        slabs.append(Slab(p.Drec, _centered(L, [(Wf, 'Si')]), 'sub-fin (recess)'))
    return slabs


SUPERSTRATE = 'air'
SUBSTRATE = 'Si'

COLORS = {'air': '#ffffff', 'Si': '#9fb4cc', 'poly': '#c8826a', 'SiGe': '#e2b35e', 'SiN': '#5aa36e'}


def plot_cross_section(p: GAAParams, ax, periods=2, substrate_depth=15.0):
    """Draw the x-z cross-section (z downward) for `periods` unit cells."""
    from matplotlib.patches import Rectangle
    slabs = build_slabs(p)
    z = 0.0
    for s in slabs:
        for k in range(periods):
            for x0, x1, m in s.segments:
                if m == 'air':
                    continue
                ax.add_patch(Rectangle((x0 + k * p.CPP, -z - s.thickness), x1 - x0, s.thickness,
                                       facecolor=COLORS[m], edgecolor='k', linewidth=0.3))
        z += s.thickness
    ax.add_patch(Rectangle((0, -z - substrate_depth), periods * p.CPP, substrate_depth,
                           facecolor=COLORS['Si'], edgecolor='k', linewidth=0.3))
    ax.set_xlim(0, periods * p.CPP)
    ax.set_ylim(-z - substrate_depth, 34)
    ax.set_aspect('equal')
    ax.set_yticks(np.arange(-20 * int((z + substrate_depth) // 20), 1, 20))
    ax.set_xlabel('x (nm)')
    ax.set_ylabel('z (nm)')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=COLORS[m], edgecolor='k', label=lab) for m, lab in
                       [('poly', 'poly-Si gate'), ('SiN', 'SiN spacer / inner spacer'),
                        ('Si', 'Si sheet / sub-fin'), ('SiGe', 'SiGe (30 % Ge)')]],
              loc='upper center', ncol=2, fontsize=6.5, framealpha=0.95)
