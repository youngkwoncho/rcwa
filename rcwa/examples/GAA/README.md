# RCWA examples for a GAA nanosheet structure

This folder uses the `rcwa` package to model the cross-section of a GAA (gate-all-around) nanosheet transistor. It computes optical OCD signals (visible/UV spectroscopic reflectance) and soft X-ray (SXR, 13.5 nm) scatterometry signals, and compares how well each technique determines the structural parameters.

| File | Contents |
|---|---|
| `materials.py` | Optical constants: package database (refractiveindex.info) for the optical band, Henke atomic scattering factors for SXR |
| `gaa_geometry.py` | GAA cross-section (channel direction, x–z) → piecewise-constant permittivity per layer |
| `rcwa1d.py` | Reference 1D RCWA that implements the equations below line by line (TE/TM, Li's rule for TM) |
| `gaa_sim.py` | Glue between geometry, materials and solvers; `rcwa.Solver` bridge; Jacobian; Fisher information |
| `ex0_worked_steps.py` | Step-by-step example that prints every intermediate quantity (§5) |
| `ex1_validation.py` | Analytic solution, energy conservation, cross-check with `rcwa.Solver`, convergence (§6) |
| `ex2_ocd_spectra.py` | OCD spectra and parameter sensitivities (§7.1) |
| `ex3_sxr_orders.py` | SXR diffraction orders and sensitivities (§7.2) |
| `ex4_fisher_ocd_vs_sxr.py` | Cramér–Rao bounds and parameter correlations: OCD vs SXR vs hybrid (§7.3) |
| `review_checks.py` | 21 independent review checks (§10) |
| `GAA_RCWA_examples.html` | Detailed description of all examples (open in a browser) |

Run (from this folder, with the repository root on `PYTHONPATH`):

```bash
export PYTHONPATH=$(git rev-parse --show-toplevel)
python ex0_worked_steps.py && python ex1_validation.py && python ex2_ocd_spectra.py && python ex3_sxr_orders.py && python ex4_fisher_ocd_vs_sxr.py && python review_checks.py
```

Output text and figures are written to `figures/`. `ex2` takes about 75 s; the others take a few seconds each.

---

## 1. Feasibility

**Yes, RCWA applies.** The GAA cross-section is periodic along the gate pitch (CPP), and when it is sliced along the height (z) every layer has a permittivity that is piecewise constant in x. That is exactly the "lamellar grating" form RCWA handles. The package already provides 1D/2D periodic layers (`Crystal`), S-matrix cascading, and wavelength/angle sweeps.

Applying it to a short-pitch (Λ ≪ λ) 1D grating such as GAA exposed two package issues. Both are fixed or worked around in these examples (§8):

1. The diffraction-order wave vector $`K_x`$ of 1D gratings was not normalised by $`k_0`$ → fixed in `rcwa/harmonics.py`
2. Stacks that contain a periodic layer use the $`n-ik`$ loss convention (purely homogeneous stacks use $`n+ik`$) → the bridge passes $`\varepsilon^*`$

Because of these issues, a separate reference solver `rcwa1d.py` was written that transcribes the equations line by line. Both solvers are validated against analytic results and against each other.

## 2. Target structure

The process state is **right after inner-spacer formation, before S/D epitaxy**: the step at which the SiGe lateral recess depth $`d_{IS}`$ is measured. Seen from the top (CD-SEM) the inner spacers are hidden under the Si sheets, but in this state the S/D cavities are still open, so the inner spacers form part of the cavity sidewalls; after S/D epitaxy they become fully buried. The cross-section is along the channel (x–z), and one unit cell is one CPP.

![Structure and convergence](figures/ex1_structure_convergence.png)

| Parameter | Symbol | Nominal (nm) |
|---|---|---|
| Gate pitch (grating period) | $`\Lambda`$ = CPP | 48 |
| Dummy-gate CD | $`L_g`$ | 16 |
| Outer spacer thickness | $`W_{sp}`$ | 6 |
| Inner-spacer depth (SiGe lateral recess) | $`d_{IS}`$ | 5 |
| Si channel sheet thickness (×3) | $`T_{Si}`$ | 5 |
| SiGe sacrificial layer thickness (×3, 30 % Ge) | $`T_{SiGe}`$ | 10 |
| Gate height | $`H_g`$ | 40 |
| S/D recess depth into the sub-fin | $`D_{rec}`$ | 10 |

Layers from top to bottom: gate layer (air | SiN | poly | SiN | air), [Si sheet (air | Si | air), SiGe layer (air | SiN $`d_{IS}`$ | SiGe | SiN $`d_{IS}`$ | air)] × 3, sub-fin recess layer, and the Si substrate (semi-infinite). The gate footprint is $`W_f = L_g + 2W_{sp}`$; outside it is the S/D cavity (air).

**Model assumptions**
- The sheet-width direction (y) is uniform (2D cross-section model). A real target is also periodic in y (nanosheet stack pitch), so quantitative metrology needs a 2D-periodic model (§9).
- Material approximations:
  - poly-Si uses c-Si optical constants.
  - SiGe permittivity is a linear interpolation between Si and Ge.
  - SiN uses the Si₃N₄ dispersion formula (lossless).
  - SXR constants are computed from Henke atomic scattering factors $`f_1, f_2`$ (CXRO tables, linearly interpolated to 91.84 eV) and bulk densities: $`\delta = \frac{r_e\lambda^2}{2\pi}\sum_a n_a f_{1,a}`$, $`\beta = \frac{r_e\lambda^2}{2\pi}\sum_a n_a f_{2,a}`$. Si is close to its L edge (99.8 eV), so $`f_1`$ drops from 0.307 to 0.002 between 91.5 and 93.0 eV, and $`\delta_{Si}`$ is sensitive to the photon energy.
- Parameter coupling: the stack is cut self-aligned at the outer face of the outer spacer, so changing $`L_g`$ or $`W_{sp}`$ also changes the width $`W_f`$ of the Si sheets and SiGe layers. $`d_{IS}`$ does not change $`W_f`$.

---

## 3. RCWA equations

### 3.1 Conventions

- Time dependence $`e^{-i\omega t}`$, $`\varepsilon = (n+ik)^2`$, $`k\ge0`$ is loss.
- $`z`$ is positive into the structure (downward). Lengths are normalised by $`k_0 = 2\pi/\lambda`$: $`x' = k_0x`$, $`z' = k_0 z`$.
- Orders $`m = -M,\dots,M`$; number of harmonics $`N = 2M+1`$.

### 3.2 Grating equation (Floquet–Bloch)

In a structure of period $`\Lambda`$ the field is expanded as

```math
F(x,z)=\sum_{m=-M}^{M} S_m(z)\,e^{\,i k_0 k_{x,m} x},\qquad
k_{x,m}=n_I\sin\theta+m\frac{\lambda}{\Lambda}
```

The z wave number of each order in the incidence and substrate regions is

```math
k_{z,m}^{(I)}=\sqrt{\varepsilon_I-k_{x,m}^2},\qquad \mathrm{Im}\,k_z\ge 0
```

If $`k_{x,m}^2\lt \varepsilon_I`$ the order propagates (it can be measured); otherwise it is evanescent.

- **OCD** ($`\lambda`$ = 220–800 nm, $`\Lambda`$ = 48 nm): $`\lambda/\Lambda \ge 4.6`$, so only $`m=0`$ (specular) propagates.
- **SXR** ($`\lambda`$ = 13.5 nm): $`\lambda/\Lambda = 0.281`$. At $`\theta = 70^\circ`$ the seven orders $`m = -6,\dots,0`$ propagate, with reflection angles $`\sin\theta_m = k_{x,m}`$.

### 3.3 Fourier coefficients of the layer permittivity

Inside a layer, $`\varepsilon(x)`$ equals a constant $`\varepsilon_s`$ on each interval $`[x_{s,0}, x_{s,1})`$. The Fourier coefficients are computed exactly:

```math
\hat\varepsilon_h=\frac1\Lambda\int_0^\Lambda\varepsilon(x)e^{-i2\pi hx/\Lambda}dx
=\sum_s\varepsilon_s\,\frac{e^{-i2\pi h x_{s,1}/\Lambda}-e^{-i2\pi h x_{s,0}/\Lambda}}{-i2\pi h},\qquad
\hat\varepsilon_0=\sum_s\varepsilon_s\frac{x_{s,1}-x_{s,0}}{\Lambda}
```

The convolution (Toeplitz) matrix is $`[[\varepsilon]]_{mp}=\hat\varepsilon_{m-p}`$, and $`[[1/\varepsilon]]`$ is built the same way from $`1/\varepsilon`$. The order matrix is $`K_x=\mathrm{diag}\,(k_{x,m})`$.

### 3.4 Eigenmodes inside a layer

**TE** ($`F = E_y`$): the Helmholtz equation $`\partial_x^2E_y+\partial_z^2E_y+k_0^2\varepsilon E_y=0`$ is moved to order space. $`E_y`$ is continuous across vertical boundaries, so Laurent's rule is exact.

```math
\frac{d^2\mathbf S}{dz'^2}=\left(K_x^2-[[\varepsilon]]\right)\mathbf S
\quad\Rightarrow\quad
\Omega_{TE}^2=[[\varepsilon]]-K_x^2
```

**TM** ($`F=\tilde H_y = Z_0H_y`$): Maxwell's equations give two relations:
- $`\varepsilon E_x = -i\,\partial_{z'}\tilde H_y`$
- $`\varepsilon E_z = -K_x\tilde H_y`$

$`E_x`$ is normal to the vertical boundaries, so it is discontinuous while $`D_x=\varepsilon E_x`$ is continuous. $`E_x`$ therefore uses the inverse rule (Li), $`[[1/\varepsilon]]`$, and $`E_z`$, which is tangential and continuous, uses $`[[\varepsilon]]^{-1}`$.

```math
\Omega_{TM}^2=[[1/\varepsilon]]^{-1}\left(I-K_x[[\varepsilon]]^{-1}K_x\right)
```

For a homogeneous layer both reduce to $`\varepsilon-k_x^2`$. The eigen-decomposition is $`\Omega^2W=WQ^2`$, and $`q_j=\sqrt{\lambda_j}`$ takes the decaying branch ($`\mathrm{Im}\,q_j\gt 0`$; for lossless propagating modes $`\mathrm{Re}\,q_j\gt 0`$).

The tangential-field vector in a layer is $`\psi=[\mathbf F;\mathbf G]`$, with $`\mathbf G\propto\tilde H_x`$ for TE and $`\mathbf G=E_x`$ for TM:

```math
\psi(z')=\begin{bmatrix}W & W\\ V & -V\end{bmatrix}
\begin{bmatrix}e^{iQz'}\mathbf c^+\\ e^{-iQ(z'-d')}\mathbf c^-\end{bmatrix},\qquad
V_{TE}=WQ,\quad V_{TM}=[[1/\varepsilon]]\,WQ
```

In homogeneous regions (air, substrate) $`W=I`$ and $`V=\mathrm{diag}\,(k_z)`$ (TE) or $`\mathrm{diag}\,(k_z/\varepsilon)`$ (TM).

### 3.5 S-matrices and cascading

At an **interface a|b**, $`\mathbf F`$ and $`\mathbf G`$ are continuous:

```math
W_a(\mathbf a^++\mathbf a^-)=W_b(\mathbf b^++\mathbf b^-),\qquad V_a(\mathbf a^+-\mathbf a^-)=V_b(\mathbf b^+-\mathbf b^-)
```

Solving for the outgoing waves $`(\mathbf a^-,\mathbf b^+)`$ in terms of the incoming waves $`(\mathbf a^+,\mathbf b^-)`$ gives the interface S-matrix:

```math
\begin{bmatrix}W_a&-W_b\\-V_a&-V_b\end{bmatrix}\begin{bmatrix}\mathbf a^-\\\mathbf b^+\end{bmatrix}
=\begin{bmatrix}-W_a&W_b\\-V_a&-V_b\end{bmatrix}\begin{bmatrix}\mathbf a^+\\\mathbf b^-\end{bmatrix}
\;\Rightarrow\;
S=\begin{bmatrix}S_{11}&S_{12}\\S_{21}&S_{22}\end{bmatrix}
```

**Propagation inside a layer** (thickness $`d`$): $`S_{11}=S_{22}=0`$, $`S_{12}=S_{21}=P=\mathrm{diag}\,(e^{iq_jk_0d})`$. Since $`|P|\le1`$, this is numerically stable.

**Redheffer star product** $`S^A\star S^B`$:

```math
\begin{aligned} S_{11}&=A_{11}+A_{12}(I-B_{11}A_{22})^{-1}B_{11}A_{21}, & S_{12}&=A_{12}(I-B_{11}A_{22})^{-1}B_{12},\\ S_{21}&=B_{21}(I-A_{22}B_{11})^{-1}A_{21}, & S_{22}&=B_{22}+B_{21}(I-A_{22}B_{11})^{-1}A_{22}B_{12} \end{aligned}
```

**Whole stack**: $`S=S_{I|1}\star P_1\star S_{1|2}\star P_2\star\cdots\star P_L\star S_{L|sub}`$

### 3.6 Diffraction efficiencies

The incident vector is $`\boldsymbol\delta_0`$ (1 in order 0 only). The reflected amplitudes are $`\mathbf r=S_{11}\boldsymbol\delta_0`$ and the transmitted amplitudes $`\mathbf t=S_{21}\boldsymbol\delta_0`$.

```math
R_m^{TE}=|r_m|^2\frac{\mathrm{Re}\,k_{z,m}^{(I)}}{\mathrm{Re}\,k_{z,0}^{(I)}},\qquad
R_m^{TM}=|r_m|^2\frac{\mathrm{Re}\,(k_{z,m}^{(I)}/\varepsilon_I)}{\mathrm{Re}\,(k_{z,0}^{(I)}/\varepsilon_I)}
```

$`T_m`$ has the same form (with the substrate $`k_z`$ and $`\varepsilon`$). Without loss, $`\sum_m(R_m+T_m)=1`$ must hold (verified in §6).

### 3.7 Sensitivity and Fisher information

For a measurement vector $`\mathbf y(\mathbf p)`$:
- Jacobian (central differences, $`h`$ = 0.1 nm): $`J_{ij}=\partial y_i/\partial p_j\approx[y_i(\mathbf p+h\mathbf e_j)-y_i(\mathbf p-h\mathbf e_j)]/2h`$
- Fisher information and Cramér–Rao bound for independent Gaussian noise $`\Sigma=\mathrm{diag}\,(\sigma_i^2)`$:

```math
F=J^{\mathsf T}\Sigma^{-1}J,\qquad \mathrm{Cov}\,(\hat{\mathbf p})\succeq F^{-1},\qquad
\sigma_{p_j}=\sqrt{(F^{-1})_{jj}},\qquad \rho_{jk}=\frac{(F^{-1})_{jk}}{\sigma_{p_j}\sigma_{p_k}}
```

$`\sigma_{p_j}`$ is the best achievable 1σ precision considering measurement noise only, and $`\rho_{jk}`$ measures how hard it is to tell two parameters apart.

Noise models:
- **OCD**: $`\sigma_R=\sqrt{(10^{-3}R)^2+(10^{-4})^2}`$ (0.1 % relative + 1e-4 absolute)
- **SXR**: $`\sigma_{R_m}=\sqrt{N_0R_m+b^2}/N_0`$ (photon shot noise + background), with $`N_0=10^9`$ photons per angle and polarisation and $`b=3`$ counts

---

## 4. Measurement configurations

| Item | OCD | SXR |
|---|---|---|
| Wavelength | 220–800 nm, 4 nm steps (146 points) | 13.5 nm, single |
| Incidence angle (from normal) | 65° | 60–86°, 2° steps (14 angles) |
| Polarisation | s (TE), p (TM) | s, p |
| Data | 292 values of $`R_0(\lambda)`$ | 208 values of $`R_m(\theta)`$ for propagating orders |
| Number of harmonics $`N`$ | 61 | 41 |

---

## 5. Worked calculation (`ex0_worked_steps.py`)

Case: $`\lambda`$ = 13.5 nm, $`\theta`$ = 70°, TE, $`N`$ = 11 (kept small so the matrices can be printed). The full output is in `figures/ex0_output.txt`.

**① Layers**: 8 layers. For example the SiGe layer is `[0,10) air, [10,15) SiN, [15,33) SiGe, [33,38) SiN, [38,48) air`.

**② Refractive indices** ($`\lambda`$ = 13.5 nm, Henke): $`n_{Si} = 0.99900+0.00183i`$, $`n_{SiGe} = 0.99758+0.01175i`$, $`n_{SiN} = 0.97524+0.00859i`$. The contrast is very weak ($`|\Delta\varepsilon|\sim10^{-2}`$), but the SiN–SiGe contrast ($`\Delta\delta\approx0.022`$) is much larger than Si–SiGe ($`\approx0.0014`$) or Si–air ($`\approx0.0010`$). The attenuation lengths $`\lambda/4\pi\beta`$ are 588 nm (Si), 91 nm (SiGe) and 125 nm (SiN).

**③ Orders**: $`\lambda/\Lambda = 0.28125`$, $`\sin 70^\circ = 0.93969`$.

| m | $`k_{x,m}`$ | $`k_z`$ (air) | Reflection angle |
|---|---|---|---|
| 0 | +0.93969 | 0.34202 | 70.00° |
| −1 | +0.65844 | 0.75263 | 41.18° |
| −2 | +0.37719 | 0.92613 | 22.16° |
| −3 | +0.09594 | 0.99539 | 5.51° |
| −4 | −0.18531 | 0.98268 | −10.68° |
| −5 | −0.46656 | 0.88449 | −27.81° |
| +1 | +1.22094 | 0.70050 *i* | evanescent |

$`m=-6`$ ($`k_x = -0.748`$) also propagates but is cut off at $`N`$ = 11. **$`N`$ must include every propagating order**; the production runs use $`N`$ = 41.

**④ Fourier coefficients of the SiGe layer**: $`\hat\varepsilon_0 = 0.987929+0.012279i`$, equal to the area-weighted mean. $`\hat\varepsilon_{\pm1} = 0.002120-0.007117i`$, $`\hat\varepsilon_{\pm2} = 0.008849-0.000580i`$. The cell is mirror-symmetric, so $`\hat\varepsilon_{h} = \hat\varepsilon_{-h}`$.

**⑤ Toeplitz matrix**: a banded matrix with $`\hat\varepsilon_0`$ on the diagonal and $`\hat\varepsilon_{\pm1}`$ on the first off-diagonals.

**⑥ Eigenvalues**: $`q`$ = 0.98823+0.00515i, …, 0.32434+0.01899i, 0.00867+0.70915i, … The mode that corresponds to $`m`$ = 0, $`q = 0.32434+0.01899i`$, matches the effective-medium estimate $`\sqrt{\hat\varepsilon_0-k_{x,0}^2} = 0.32444+0.01892i`$, as expected for weak contrast.

**⑦ Result of the S-matrix cascade**:

| m | $`r_m`$ | $`R_m`$ |
|---|---|---|
| 0 | +0.02923−0.02535i | 1.497e-3 |
| −1 | +0.00180+0.00619i | 9.14e-5 |
| −2 | −0.00735−0.00181i | 1.549e-4 |
| −3 | +0.00055+0.00012i | 9.27e-7 |
| −4 | +0.00193+0.00103i | 1.37e-5 |
| −5 | −0.00313+0.00082i | 2.71e-5 |

**⑧ Sensitivity** (relative $`\partial R_m/\partial d_{IS}`$): $`m=0`$ +9.9 %/nm, $`m=-1`$ +13.1 %/nm, $`m=-3`$ −30.9 %/nm, $`m=-5`$ −5.5 %/nm.

---

## 6. Validation (`ex1_validation.py`, output: `figures/ex1_output.txt`)

| Check | Result |
|---|---|
| Absorbing uniform film ($`n=2+0.5i`$, 20 nm, 400 nm, 30°) vs analytic Airy formula | TE 0.186453 / TM 0.109456: reference solver, `rcwa.Solver` and the analytic result agree to 6 digits |
| Energy conservation, lossless GAA-like grating | $`R+T`$ = 1.0000000000 (250, 600, 13.5 nm, TE/TM) |
| GAA target, TE, reference vs `rcwa.Solver` | 5 digits at 300 and 600 nm; SXR per-order relative difference 2e-5 |
| GAA target, TM | The package uses Laurent's rule and converges slowly: at 300 nm 0.0686 → 0.0757 → 0.0797 ($`N`$ = 41/81/161), approaching the reference (Li's rule) 0.0840. SXR TM relative difference 1.4 % → 0.7 % |
| Convergence (reference solver) | OCD TE below 1e-6 at $`N`$ = 41; TM at 250 nm ~5e-4 at $`N`$ = 61 (high Si contrast); SXR 5e-5 at $`N`$ = 41 |

---

## 7. Results

### 7.1 OCD (`ex2_ocd_spectra.py`)

![OCD](figures/ex2_ocd_spectra.png)

- Only the zero order propagates, so the measurement sees the **effective-medium reflectance** of the structure. The left panel is dominated by Si: $`R_s`$ is 0.4–0.8, and $`R_p`$ has a deep minimum near 260 nm, as expected for p polarisation at 65°.
- **Where the information comes from.** Below ~370 nm Si absorbs strongly (penetration depth $`\lambda/4\pi k`$ = 5.5 nm at 250 nm, 14 nm at 370 nm); above it the penetration jumps (82 nm at 400 nm, 241 nm at 450 nm). The sensitivity curves change character around 370–420 nm for this reason (near the Si E1 critical point).
- **Why buried parameters are still visible in the UV.** 38 % of the $`d_{IS}`$ information and 73 % of the $`D_{rec}`$ information come from below 350 nm, where light enters Si by only a few nm. In this process state the S/D cavities are open, 20 nm-wide air slots that reach down to the sub-fin. In p (TM) polarisation the electric field across a narrow low-index slot is enhanced, so the field reaches the cavity sidewalls and bottom. Consistently, 78–99 % of every parameter's OCD information comes from p polarisation (`figures/ex2_output.txt`). After S/D epitaxy fills the cavities, this access path disappears.
- $`d_{IS}`$ has a distinctive peak near 380 nm in TM, but its magnitude is 2–5× smaller than that of the outer spacer and sheet thickness (noise-normalised RMS sensitivity: $`W_{sp}`$ 114, $`T_{Si}`$ 69, $`d_{IS}`$ 25 /nm). $`W_{sp}`$ is largest because it sets the whole footprint width at the top of the structure.

### 7.2 SXR (`ex3_sxr_orders.py`)

![SXR](figures/ex3_sxr_orders.png)

- **Left (efficiency map).** The specular order grows towards grazing incidence (up to 0.56 at 86°) as the angle approaches the critical angle of SiN (about 13° from the surface). The diffracted orders are $`10^{-6}`$–$`10^{-3}`$, as expected for index contrasts of $`\delta\sim10^{-3}`$–$`10^{-2}`$. Order $`m=-7`$ appears above 76°, as the grating equation predicts.
- **Middle (relative $`d_{IS}`$ sensitivity).** The high orders ($`m=-5,-6`$) correspond to spatial frequencies $`|m|/\Lambda`$ (periods of 8–10 nm), so they respond directly to the position of the 5 nm SiN/SiGe boundaries: $`m=-6`$ shows −40 to −60 %/nm at almost every angle. The deep red cells (above +60 %/nm) are where an order is close to a zero of its structure factor (contributions from different layers cancel); the relative change is large but the signal is tiny, and the Fisher analysis down-weights it automatically through the photon noise.
- **Right (order spectrum at 80°).** The dip of $`m=-5`$ moves by a factor of 30 between $`d_{IS}`$ = 4 and 6 nm while $`m=-6`$ moves the other way: the pattern of ratios between orders is a fingerprint of $`d_{IS}`$.
- **Independent physics check (review check R11).** A single-scattering (distorted-wave Born) model, in which each layer scatters with its Fourier coefficient $`\hat\varepsilon_m`$ and the waves propagate through the layer-mean medium, reproduces the RCWA efficiencies within 0.8–1.3× and the sign of every large $`d_{IS}`$ sensitivity (e.g. $`m=-6`$ at 70°: −57 %/nm in both). The SXR signal is therefore essentially a depth-phased sum of lateral Fourier components, which is what makes it interpretable. Only near-grazing exit orders (e.g. $`m=-7`$ at 80°) need the full multiple-scattering solution.
- The noise-normalised RMS sensitivity to $`d_{IS}`$ is 122 /nm, about 5× that of OCD (25).
- Conversely, SXR sensitivity to $`D_{rec}`$ is 5.3 /nm, lower than OCD (19). **The cause is material contrast, not penetration depth.** At 13.5 nm the Si attenuation length is 588 nm, so the light reaches that depth easily. But $`D_{rec}`$ moves a Si–air boundary, and that contrast ($`\delta_{Si}\approx1.0\times10^{-3}`$, $`\beta_{Si}\approx1.8\times10^{-3}`$) is tens of times smaller than the SiN–SiGe contrast. In OCD the Si–air contrast is very large ($`|\Delta\varepsilon|\sim10`$), so the boundary is clearly visible.

### 7.3 Fisher information (`ex4_fisher_ocd_vs_sxr.py`)

![Fisher](figures/ex4_fisher.png)

1σ Cramér–Rao bounds (pm), scenario A (all 7 parameters float):

| Parameter | OCD | SXR | Hybrid |
|---|---|---|---|
| $`L_g`$ | 4.3 | 0.5 | 0.5 |
| $`W_{sp}`$ | 2.0 | 0.1 | 0.1 |
| **$`d_{IS}`$** | **4.4** | **0.6** | **0.6** |
| $`T_{Si}`$ | 9.6 | 0.5 | 0.5 |
| $`T_{SiGe}`$ | 15.6 | 0.6 | 0.6 |
| $`H_g`$ | 30.4 | 0.7 | 0.7 |
| $`D_{rec}`$ | 26.8 | 14.3 | **3.3** |

Correlation of $`d_{IS}`$ with other parameters:

| | OCD | SXR |
|---|---|---|
| $`d_{IS}`$–$`D_{rec}`$ | **+0.71** | +0.05 |
| $`d_{IS}`$–$`H_g`$ | −0.33 | +0.16 |
| $`d_{IS}`$–$`L_g`$ | −0.19 | +0.24 |

**Interpretation**
1. In OCD, $`d_{IS}`$ is strongly correlated with $`D_{rec}`$ (+0.71). The reason is visible in the Jacobian: the two parameters change the OCD spectra in **opposite** directions (noise-weighted cosine −0.67), so increasing both at once nearly cancels and the fit cannot tell them apart. In SXR their effects are orthogonal (cosine 0.002) because the high orders see the lateral SiN/SiGe boundaries while $`D_{rec}`$ is almost invisible, and the correlation drops to 0.05.
2. SXR is weak on the deeply buried $`D_{rec}`$, and OCD fills that gap: the hybrid reduces the $`D_{rec}`$ uncertainty from 26.8/14.3 pm to 3.3 pm. This is quantitative evidence that the two techniques are complementary.
3. Feed-forward (scenario B: $`L_g`$, $`W_{sp}`$, $`H_g`$ fixed) improves the OCD $`d_{IS}`$ bound to 4.0 pm and the condition number from 7.0e3 to 1.2e3.

**About the absolute values**: the pm values are *lower bounds that assume a perfect model and noise only*. Real precision and accuracy are much larger, driven by:
- optical-constant uncertainty (especially SiGe optical constants and the SXR $`\delta`$ of Si, which is energy-sensitive near the L edge)
- cross-section approximations (taper, rounded corners)
- structure along y
- tool noise and systematic errors
- the SXR photon-count assumption $`N_0`$

What matters in the comparison are the **ratios and the correlation structure**.

### 7.4 What the Fisher information tells you

| Quantity | Meaning | Values here |
|---|---|---|
| $`\sigma_{p_j}=\sqrt{(F^{-1})_{jj}}`$ | Best achievable 1σ precision of parameter $`j`$ for any unbiased fit, if the model is exact and only the assumed noise is present | e.g. $`d_{IS}`$: 4.4 pm (OCD), 0.6 pm (SXR) |
| $`\rho_{jk}`$ | How much the estimates of $`j`$ and $`k`$ move together. For two parameters alone $`\rho=-\cos\angle(\mathbf J_j,\mathbf J_k)`$ in the noise-weighted metric: effects in the same direction ($`\cos\gt 0`$) can cancel when one goes up and the other down ($`\rho\lt 0`$) | OCD $`T_{Si}`$–$`T_{SiGe}`$ cosine 0.994 → hard to separate; $`d_{IS}`$–$`D_{rec}`$ cosine −0.67 → $`\rho=+0.71`$ |
| Inflation $`\sigma_{\text{all float}}/\sigma_{\text{others known}}`$ | Price paid for having to fit the other parameters at the same time | OCD 1.9–15.7× ($`T_{SiGe}`$ 15.7×, $`T_{Si}`$ 11.4×); SXR 1.1–2.5× |
| Condition number of $`F`$ | How unstable the inverse problem is | OCD 7.0e3 → 1.2e3 with feed-forward of $`L_g, W_{sp}, H_g`$; hybrid 1.7e3 |

The main reason OCD does worse is therefore **not lower sensitivity but parameter mixing**: if all other parameters were known, OCD would determine $`d_{IS}`$ to 2.3 pm.

What the Fisher analysis does **not** include: model error (taper, corner rounding, optical constants), systematic tool errors, nonlinearity away from the nominal point, and layer-to-layer variation of $`d_{IS}`$ (the model uses the same recess in all three SiGe layers). Separate top / middle / bottom recess depths are the natural next analysis for GAA.

### 7.5 What these examples say about the GAA structure

| Parameter | OCD | SXR | Physical reason |
|---|---|---|---|
| $`W_{sp}`$ (outer spacer) | well determined | best determined (0.1 pm) | SiN has the largest $`\delta`$ (0.025) at 13.5 nm |
| $`L_g`$ vs $`W_{sp}`$ | hard to separate (ρ = −0.83) | moderate (−0.55) | both widen the footprint; SXR distinguishes poly-Si from SiN |
| $`d_{IS}`$ (inner spacer) | possible, but mixed with $`D_{rec}`$ | determined independently | high orders sample the 8–10 nm lateral components |
| $`T_{Si}`$ vs $`T_{SiGe}`$ | very hard (cosine 0.994) | hard (0.90) | low Si/SiGe contrast in both bands; in practice fed forward from HRXRD/XRR after epitaxy |
| $`H_g`$, total height | moderate | well determined | depth phase (interference) across the angle scan |
| $`D_{rec}`$ (S/D recess) | visible | weak | Si–air contrast is only ~1e-3 at 13.5 nm |

SXR is strongest on the lateral fine structure (inner spacer, spacer), OCD on high-contrast boundaries such as Si–air. That complementarity is the quantitative case for hybrid metrology.

---

## 8. Package fixes and caveats

1. **1D grating $`K_x`$ normalisation bug** (`rcwa/harmonics.py`, `_k_matrix_1D`): the 2D path divides the reciprocal lattice vector by $`k_0`$, but the 1D path did not. The result was $`k_{x,m}=\sin\theta+m\cdot2\pi/\Lambda`$ (unnormalised), so the diffraction orders of every 1D calculation with $`\lambda\neq2\pi`$ were wrong (e.g. $`\lambda`$ = 400 nm, $`\Lambda`$ = 48 nm gave 15 propagating orders instead of 1). Fixed as `T1 = reciprocal_lattice_vectors[0] / source.k0`.
   - The regression values produced by the buggy code (`test_rectangular_1d`, `test_triangular_1d`) were regenerated.
   - Added `rcwa/test/test_1d_grating_equation.py`, which checks the grating equation, the number of propagating orders, and TE efficiencies against the independent solver. These tests fail on the code before the fix.
   - After the fix, the example `grating_sweep.py` (wavelength 0.5, period 2, normal incidence) sits exactly on a Rayleigh anomaly (orders m = ±4 grazing, $`k_z=0`$), where the S-matrix is singular; its wavelength was moved to 0.51.
2. **Loss sign convention**: stacks with a periodic layer (RCWA path) assume $`n-ik`$; purely homogeneous stacks (TMM path) assume $`n+ik`$. This showed up as $`R+T\gt 1`$ (gain) for an absorbing film. Without changing the package internals, the bridge (`simulate_lib`) passes $`\varepsilon^*`$ for every layer and the substrate; verified against Airy in §6.
3. **TM convergence**: the package also uses Laurent's rule for TM, which converges slowly for high-contrast gratings (Si/air). Use Li's rule (the reference solver) for optical TM calculations.

## 9. Limitations and extensions

- **2D-periodic model**: a (CPP × sheet-stack pitch) unit cell built with the package's 2D `Crystal` can include the sheet width, STI and sub-fin. The cost grows as the cube of $`N_xN_y`$.
- **Other process steps**: change `gaa_geometry.build_slabs` only, e.g. after channel release (SiGe → air) or after HKMG (HfO₂/TiN between sheets).
- **Nuisance parameters**: floating the Ge content, optical-constant scale factors and sidewall taper will increase the OCD correlations. Multi-wavelength SXR near the Si L edge (12.4 nm) increases elemental contrast.
- **Inverse problem**: the Jacobian and `rcwa1d.solve` are enough to build a Gauss–Newton / Levenberg–Marquardt fit.

## 10. Review (`review_checks.py`, output: `figures/review_output.txt`)

To make sure the simulation of the assumed GAA structure has no errors, 21 independent checks were written; all pass.

| Check | What it verifies | Result |
|---|---|---|
| R1 Geometry | Segment widths of every layer sum to CPP, segments are contiguous, stack height 95 nm, SiGe width = $`L_g+2W_{sp}-2d_{IS}`$ = 18 nm | Pass |
| R2 Materials | Si/Ge database range (207–827 nm) covers 220–800 nm, no extrapolation warnings at the band edges, SXR SiO₂ = 0.97803+0.01077i (literature 0.978+0.0108i) | Pass |
| R3 TM path | The reference solver switched to Laurent's rule matches `rcwa.Solver` (0.068574 vs 0.068605); Li and Laurent converge to the same value for $`N`$ = 41→401 | Pass |
| R4 Symmetry | Normal incidence on a symmetric cell gives $`R_m=R_{-m}`$ (difference 3e-17) | Pass |
| R5 Layer splitting | Splitting each layer 0.3/0.7 leaves $`r_m`$ unchanged (2.6e-16) | Pass |
| R6 Translation | Shifting the cell by 7.3 nm in x leaves $`R_m`$ unchanged (≤ 3.5e-13) | Pass |
| R7 Mirror image | An asymmetric cell and its mirror image give $`R_m=R_{-m}`$ (≤ 1.1e-14) | Pass |
| R8 Difference step | Jacobians for $`h`$ = 0.05 and 0.1 nm differ by at most 1.8 % | Pass |
| R9 Physical bounds | Every $`R`$ lies between 0 and 1 | Pass |
| R10 Long-wavelength limit | At 5 and 20 µm the RCWA matches a uniaxial effective-medium thin film; the TM difference shrinks from 1.4e-3 to 9e-5, proportional to $`(\Lambda/\lambda)^2`$ | Pass |
| R11 SXR single-scattering cross-check | At 70° and 80° a distorted-wave Born model reproduces the RCWA order efficiencies (ratio 0.81–1.33) and the sign of every large $`d_{IS}`$ sensitivity | Pass |

**Errors found and fixed during the review**
1. **SXR optical constants**: the initial approximate table overestimated $`\delta`$ of Ge by about 40 % and was off by a few % for SiN. They are now computed from Henke $`f_1, f_2`$. Numbers changed slightly (e.g. SXR $`d_{IS}`$ sensitivity 127 → 122 /nm); the conclusions did not.
2. **Eigenvalue branch selection**: a round-off $`-10^{-17}i`$ on a lossless propagating mode could flip its sign and turn it into a backward wave. The branch is now chosen with a relative tolerance. This had no effect on the earlier results (all examples were recomputed to confirm).
3. **Wrong interpretation of $`D_{rec}`$**: the earlier explanation "SXR penetration depth is short" was wrong (Si attenuation length 588 nm). The real cause is the low Si–air contrast (§7.2 corrected).
4. **Imprecise explanations** (found when re-reading the results): the $`d_{IS}`$–$`D_{rec}`$ correlation was attributed to "both changing the effective permittivity", which does not explain its sign (the effects are opposite, §7.3); and "buried, cannot be seen from the top" was too strong, since in this process state the open S/D cavities give optical access to the inner spacers (§2, §7.1).
