# Proofs and counterexamples

Status words: **proved** (complete argument below, checked numerically by the test named), **counterexample** (an explicit case, checked by a test), **numerical** (a computed fact, not a theorem). Nothing here has been refereed.

Notation. Flat universe, general relativity, $c = 1$. $u(z) = 1/H(z)$ is the Hubble distance, $x = \ln(1+z)$. Known components $j$ have constant equations of state $w_j$ and amounts $\omega_j \ge 0$ (present contributions to $H^2$); $s_j = \omega_j^{-1/2}$. Their sum is $k(z) = \sum_j \omega_j (1+z)^{3(1+w_j)}$. The dark energy is the rest, $X(z) = u(z)^{-2} - k(z) > 0$, and is conserved by itself: $d\ln X/dx = 3(1+w)$. For $-\infty < w_- < w_+ \le \infty$ and $z_1 < z_2$ let $R_\pm = \big((1+z_2)/(1+z_1)\big)^{3(1+w_\pm)}$.

The class $\mathcal C$ consists of all $(u, s)$ with $X > 0$ and

$$R_-\,X(z_1) \;\le\; X(z_2) \;\le\; R_+\,X(z_1) \qquad \text{for all } 0 \le z_1 < z_2 \le Z \qquad (1)$$

(without the right half if $w_+ = \infty$). For absolutely continuous $\ln X$ this is the same as $w_- \le w(z) \le w_+$ almost everywhere: integrate $d\ln X/dx = 3(1+w)$, and differentiate for the converse.

## Lemma 1 (proved)

For $a_i \ge 0$, not all zero, the function $M(x) = \big(\sum_i a_i x_i^{-2}\big)^{-1/2}$ is concave on $x > 0$ and homogeneous of degree one.

*Proof.* Homogeneity is clear, so it is enough that $M(x+y) \ge M(x) + M(y)$. Let $\alpha = M(x)$, $\beta = M(y)$, $\theta = \alpha/(\alpha+\beta)$. Then $\sum_i a_i (x_i/\alpha)^{-2} = \sum_i a_i (y_i/\beta)^{-2} = 1$, and because $t \mapsto t^{-2}$ is convex,
$$\sum_i a_i\Big(\theta\,\frac{x_i}{\alpha} + (1-\theta)\,\frac{y_i}{\beta}\Big)^{-2} \le \theta + (1-\theta) = 1 .$$
The argument is $(x_i+y_i)/(\alpha+\beta)$, so $M\big((x+y)/(\alpha+\beta)\big) \ge 1$. ∎

This is a power mean of order $-2$; its concavity is textbook knowledge ([Boyd2004], exercises of chapter 3). What is used below is only that both halves of (1) have this form.

## Theorem 1: the hidden convexity (proved)

**(a)** If $w_- \le w_j \le w_+$ for every known component, $\mathcal C$ is a convex cone in $(u(\cdot), s_1, s_2, \dots)$. For fixed amounts the set of functions $u$ is convex.

**(b)** If one known component of adjustable amount has $w_j < w_-$ or $w_j > w_+$, $\mathcal C$ is not convex. For fixed amounts the set of $u$ is convex if and only if $R_-\,k(z_1) \le k(z_2) \le R_+\,k(z_1)$ for all $z_1 < z_2$: the known components *together* keep to the limits.

*Proof of (a).* The left half of (1) reads
$$u(z_2)^{-2} \ge R_-\,u(z_1)^{-2} + \sum_j e_j\,s_j^{-2}, \qquad e_j = (1+z_2)^{3(1+w_j)} - R_-\,(1+z_1)^{3(1+w_j)} \ge 0,$$
that is $u(z_2) \le M(u(z_1), s)$ with the function of lemma 1. The right half reads
$$u(z_1)^{-2} \ge R_+^{-1}\,u(z_2)^{-2} + \sum_j f_j\,s_j^{-2}, \qquad f_j = (1+z_1)^{3(1+w_j)} - R_+^{-1}(1+z_2)^{3(1+w_j)} \ge 0,$$
that is $u(z_1) \le M'(u(z_2), s)$ with another function of the same kind. $X(z) \ge 0$ is $u(z) \le \big(\sum_j (1+z)^{3(1+w_j)} s_j^{-2}\big)^{-1/2}$, again of this kind. A set $\{\text{one coordinate} \le \text{concave function of the others}\}$ is convex; $\mathcal C$ is an intersection of such sets, and homogeneity makes it a cone. Fixing the amounts intersects it with an affine space. ∎

*Proof of (b).* Let $w_1 < w_-$, so that $e_1 < 0$ for every pair $z_1 < z_2$. Take two histories with $w \equiv w_-$, the same $u(z_1)$, the same amounts of the other components and different $s_1$. They have $u(z_2) = h(s_1)$ with $h(s) = (A - |e_1| s^{-2})^{-1/2}$, and
$$h''(s) = 3|e_1| s^{-4} (A - |e_1|s^{-2})^{-3/2} + 3 e_1^2 s^{-6} (A - |e_1| s^{-2})^{-5/2} > 0 .$$
The average of the two has $u(z_2)$ equal to the average of the two $h$, which exceeds $h$ at the average $s_1$, the largest value that (1) allows there. For $w_1 > w_+$ exchange the roles of $z_1$ and $z_2$. For fixed amounts the largest $u(z_2)$ is $(R_- u(z_1)^{-2} + D)^{-1/2}$ with $D = k(z_2) - R_- k(z_1)$: concave in $u(z_1)$ for $D \ge 0$, strictly convex for $D < 0$, and the same argument applies with two different $u(z_1)$. ∎

*Tests:* `test_averages_of_allowed_histories_are_allowed`, `test_limits_that_exclude_a_known_component_are_not_convex` (`tests/unit/test_expansion_set.py`).

*Consequences.* Matter ($w = 0$) and radiation ($1/3$) allow every $w_- \le 0$ and $w_+ \ge 1/3$. The null energy condition ($w \ge -1$) gives a convex set, and so do the canonical scalar fields with $V \ge 0$ ($-1 \le w \le 1$).

**Counterexamples** (all with a test or in `REJECTED_HYPOTHESES.md`): the classes $w \le -1$, $w \le -1/3$ and, with radiation, $-1 \le w \le 0$ are not convex. "Thawing" and "freezing" are conditions on $w'$ and are not covered by the theorem.

## Theorem 2: finitely many data, no loss (proved)

Let $0 = z_0 < \dots < z_n$, $u_i = u(z_i)$ and $I_i = \int_{z_{i-1}}^{z_i} u\,dz$, with fixed amounts of the known components. Put, between two nodes,
$$X_{\min} = \max\{X_{i-1} P_-,\; X_i P_+'\}, \qquad X_{\max} = \min\{X_{i-1} P_+,\; X_i P_-'\},$$
where $P_\pm$ and $P_\pm'$ are the powers $(1+z)^{3(1+w_\pm)}$ normalized to one at $z_{i-1}$ and at $z_i$. The vectors $(u_0,\dots,u_n,I_1,\dots,I_n)$ of all histories in $\mathcal C$ are exactly those that satisfy (1) for neighbouring nodes, $X_0 > 0$, and
$$\int_{z_{i-1}}^{z_i} (k + X_{\max})^{-1/2} dz \;\le\; I_i \;\le\; \int_{z_{i-1}}^{z_i} (k + X_{\min})^{-1/2} dz . \qquad (2)$$

*Proof.* Necessary: (1) for the pairs $(z_{i-1}, z)$ and $(z, z_i)$ gives $X_{\min} \le X \le X_{\max}$ in between. Sufficient: in the variables $(x, \ln X)$ the node values can be joined by a line of slope $3(1+w_-)$ up to $x_{i-1} + \tau$, then slope $3(1+w_+)$ for a length $\ell_i$, then slope $3(1+w_-)$ again; $\ell_i$ follows from the rise that is needed and fits into the interval because of (1). For $\tau = 0$ this is $X_{\max}$, for the largest $\tau$ it is $X_{\min}$, and in between $X$ falls continuously with $\tau$. The integral therefore takes every value in (2). The joined history has slopes within the limits everywhere, hence (1) for every pair. For $w_+ = \infty$ the ramp becomes a step. ∎

The set of vectors is convex as the linear image of a convex set. A comoving distance to a redshift beyond the nodes adds one number with two inequalities of the same kind.

*Tests:* `test_every_allowed_history_is_a_point_of_the_set`, `test_every_point_of_the_set_belongs_to_a_history`.

*Consequence.* Data on $n$ redshifts lead to a convex problem in $2n + 1$ variables that contains every history of the class. There are no bins and nothing to refine.

## Theorem 3: these are the scalar fields (proved)

Every smooth history with $-1 < w < 1$ is an exact solution for a canonical scalar field with a smooth positive potential. The vectors of data that such fields produce are dense in the set of theorem 2 for $w_- = -1$, $w_+ = 1$, so that the minimum of any continuous function over that set is the infimum over all canonical fields with $V \ge 0$.

*Proof.* With $8\pi G = 1$ and $\rho = 3X$ define $\dot\phi = \big((1+w)\rho\big)^{1/2} > 0$ and $V = (1-w)\rho/2 > 0$. The field grows monotonically in time, so $V$ is a smooth function of $\phi$. The Friedmann equation holds by construction, and $\dot\rho = -3H\dot\phi^2$ divided by $\dot\phi$ is $\ddot\phi + 3H\dot\phi + V'(\phi) = 0$. Conversely $\rho > 0$ and $V \ge 0$ give $|w| \le 1$. Density: for a history of theorem 2 smooth $\ln X$ over a length $\varepsilon$ in $x$ and mix it with $3x$, $(1-\varepsilon)\ln X_\varepsilon + 3\varepsilon x$. All slopes lie strictly between 0 and 6, $X_\varepsilon \to X$ uniformly, and the data are continuous in $X$. ∎

*Check:* `projects/cosmic_limits/twins.py` builds such potentials for the best histories and integrates the equation of motion; $H(z)$ is reproduced to $4\times10^{-4}$ or better.

## Theorem 4: what cannot be known (proved)

**(a)** For every history in $\mathcal C$ with finite $w_+$, every $z_0$, every $W \in [w_-, w_+]$ and every $\varepsilon > 0$ there is a history in $\mathcal C$ with $w = W$ in a neighbourhood of $z_0$ whose $u(z)$ differs by less than $C\varepsilon$ for all $z$. A confidence set for $w(z_0)$ that is right with probability $1-\alpha$ for every member of $\mathcal C$ contains each such $W$ with probability at least $1-\alpha$, whatever the truth and however precise the distances.

**(b)** If two members have comoving distances that differ by at most $\delta$ everywhere, their $u$ differ by at most $C\sqrt{\delta}$, and the exponent $1/2$ cannot be improved.

*Proof.* (a) Replace the slope of $\ln X$ on an interval of length $\varepsilon$ around $z_0$ by $3(1+W)$. $\ln X$ changes by at most $3(w_+ - w_-)\varepsilon$ everywhere. The two distributions of the data then have a total variation distance that vanishes with $\varepsilon$, and $P_u(W \in S) \ge P_{\tilde u}(W \in S) - \mathrm{TV} \ge 1 - \alpha - \mathrm{TV}$ for the set $S$. (b) The difference $f$ of the two comoving distances has a derivative $f' = u - \tilde u$ with a bounded Lipschitz constant $L$, because the slopes of $\ln X$ are bounded; $\max|f'| \le 2\sqrt{L \max|f|}$ (Landau's inequality, for $\max|f|$ small against $L Z^2/4$). A change of $u$ by $L\varepsilon$ over a length $\varepsilon$, compensated behind it, changes the distances by $L\varepsilon^2$ only. ∎

So the class turns a problem without an answer (the value of $w$ at a redshift) into one with a slowly improving answer (its mean over an interval): the error of the mean falls like the square root of the error of the distances, divided by the length of the interval.

## Theorem 5: distances alone never demand matter (proved)

Let $\mathcal C(\omega)$ be the class for a matter density $\omega$, with $w_- \le 0 \le w_+$. Then $\omega' < \omega$ implies $\mathcal C(\omega) \subset \mathcal C(\omega')$ as sets of functions $u$. The smallest chi-square of data that depend on $u$ alone therefore never falls when $\omega$ grows, and for $\omega = 0$ it is that of a single fluid with $w_- \le w_{\rm tot} \le w_+$.

*Proof.* If $u$ belongs to $\mathcal C(\omega)$ with the dark energy $X$, it belongs to $\mathcal C(\omega')$ with $X + (\omega-\omega')(1+z)^3$: both terms satisfy (1), and (1) is linear in $X$. ∎

*Consequence.* Acoustic oscillations (in units of an unknown sound horizon) and supernovae can show that dark energy is phantom only by showing that $H$ falls with redshift. Every other evidence for $w < -1$ is evidence about the matter density. That dark energy and dark matter cannot be separated by the expansion alone is known (dark degeneracy); the theorem says what remains testable for a whole class. [Hauptmann2026] notes the empty test without the microwave background.

*Test:* `test_without_the_microwave_background`.

## Theorem 6: limits for any analysis (proved, second part after [Armstrong2018])

Let data be Gaussian with a known covariance and let $|\cdot|$ measure differences of their means in standard deviations.

**(a)** If the truth $g$ has the distance $\delta$ from the closest member of $\mathcal C$, no test that rejects members of $\mathcal C$ with probability at most $\alpha$ rejects $\mathcal C$ with a probability above $\Phi(\delta - z_{1-\alpha})$.

**(b)** Let $W(t)$ be the range of a property $L$ among the members within the distance $t$ of $g$. Any confidence set for $L$ that is right with probability $1-\alpha$ for every member has, at $g$, an expected length of at least $\int_0^\infty \varphi(z_{1-\alpha} - t)\,W(t)\,dt$.

*Proof.* (a) The bound is the power of the best test of the closest member against $g$ (Neyman and Pearson). (b) For a value $\ell$ let $d(\ell)$ be the distance of $g$ from the closest member with $L = \ell$. "Reject if $\ell$ is not in the set" is a test of that member with false alarms of at most $\alpha$, so by (a) $P_g(\ell \in S) \ge \Phi(z_{1-\alpha} - d(\ell))$. Integrate over $\ell$ and use $\Phi(z - d) = \int_d^\infty \varphi(z-t)\,dt$. ∎

For a convex class and a linear property the bound is attained ([Armstrong2018] theorem 3.2). Because the class is convex, $W(t)$ is computed exactly and not searched for.

*Tests:* `tests/unit/test_information_limits.py`.

## Theorem 7: a certificate (proved)

For a convex function $f$ on $\{x : c_j(x) \ge 0\}$ with concave $c_j$, any point $y$ and any $l_j \ge 0$,
$$f(x) \ge f(y) - \sum_j l_j c_j(y) - \sum_i |r_i|\,(|x_i|_{\max} + |y_i|), \qquad r = \nabla f(y) - \sum_j l_j \nabla c_j(y).$$

*Proof.* $f(x) \ge f(x) - \sum_j l_j c_j(x)$ on the set; the right side is convex in $x$ and lies above its tangent at $y$. ∎

This is how every minimum in this project is proved to be one, for given baryon and matter densities and for the likelihood in which $D_V$, the logarithm of the distance and $1/D_M(z_*)$ are replaced by their tangents. The two densities are found by a local search around it.

## Theorem 8: all densities at once (proved, the numbers by a program in interval arithmetic)

Measure distances in units of the sound horizon $r_d$ and let $s_m = (r_d^2\,\omega_{bc})^{-1/2}$, $s_r = r_d^{-1}$, up to constants. The known density is $(1+z)^3 s_m^{-2} + g(z)\,s_r^{-2}$ with the radiation $g$, neutrinos included. The conditions of theorem 2 for $w_\pm = \pm1$ are jointly convex in $(u_i, I_i, s_m, s_r)$, and a certificate as in theorem 7 for the joint problem bounds chi-square from below for every history *and* every pair of densities, if $\theta_*$, $\omega_b$ and $\omega_{bc}$ are replaced by their tangents as functions of $(D_M(z_*), s_m, s_r)$ too.

*Proof.* Both terms of the known density have an equation of state between 0 and 1/3 at all times, so the argument of theorem 1 (a) applies to both amounts, whatever the shape of $g$. The integrand on the right side of (2), $(k+X_{\min})^{-1/2}$, is the smaller of two functions that are concave in the unknowns, $(k + X_{i-1}P_-)^{-1/2}$ and $(k + X_iP_+')^{-1/2}$; the one on the left is the larger of two convex ones, because $u \ge (Av^{-2} - Bs_m^{-2} - Cs_r^{-2})^{-1/2}$ is the same as $v \le (A^{-1}(u^{-2} + Bs_m^{-2} + Cs_r^{-2}))^{-1/2}$. ∎

*How it is used.* If the smaller of the two functions is taken on fixed parts of the interval, the condition becomes weaker but smooth. It stays true for every history, and it is exact for the history from which the parts were taken. `projects/cosmic_limits/certificate.py` writes the point, the multipliers and the data for four samples and two classes; the check is a separate program with the intervals of uncertis. It proves for all histories and all densities (within 20 per cent in $s_m$ and $s_r$) that chi-square is not more than 0.001 below the value found.

*What is outside the proof.* The tangents, and Gauss sums with eight points for the integrals. The five functions that are replaced bend little: for histories at the border of $\Delta\chi^2 = 9$ chi-square with tangents differs from the exact one by at most 0.44 (**numerical**, `verify.json`), and the difference falls faster than $\Delta\chi^2$ itself toward the minimum.

## What is not proved

* Nothing is claimed for interacting dark energy, modified gravity, or a closed universe with an adjustable curvature.
* The bound on the probability of the phantom statistic by a chi-square law with three degrees of freedom uses the linear approximation of the models around the truth. It is **numerical** beyond that; `calibration.py` tests it.
* The bend of $D_V$, the magnitudes, $\theta_*$ and the two densities as functions of the unknowns is estimated, not bounded. A bound would make the proofs hold for the published likelihood itself.
