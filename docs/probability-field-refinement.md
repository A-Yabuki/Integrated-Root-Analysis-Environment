# Probability-field refinement in IRAE

[日本語版](probability-field-refinement.ja.md)

## 1. Purpose and scope

IRAE's probability-field refinement derives an optional semantic-segmentation mask from a model's softmax fields. It is designed for thin or elongated targets, such as fine roots, where a single hard decision may create both missing extensions and isolated speckles.

The operation is deliberately non-destructive:

- the model's native-resolution `float32` softmax probabilities remain unchanged;
- the source-aligned raw argmax mask remains unchanged;
- refinement is stored as derived data, with an algorithm version and settings digest;
- only classes explicitly enabled in the project are refined;
- background and Ignore classes cannot be enabled.

The standard ideas are seeded hysteresis, inspired by the use of strong and weak responses in Canny edge detection [1], and propagation constrained by a mask, equivalent in purpose to binary morphological reconstruction [2, 3]. The local adaptive threshold, softmax class-competition rule, fallback to the next class, project calibration policy, and deterministic parameter proposal are IRAE-specific extensions. IRAE does not claim that this is the Canny detector or Vincent's grayscale-reconstruction algorithm unchanged.

## 2. Why argmax and one global threshold can fail

For class `c`, argmax assigns a pixel only when its probability is the largest of all classes. A thin root boundary may have probabilities such as root `0.46` and soil `0.48`; it is rejected even when `0.46` is unusually high relative to the surrounding root probability field. Conversely, isolated texture can produce a small local maximum that wins argmax and appears as an implausible particle.

A global binary threshold has a related trade-off:

- raising it suppresses particles but removes faint continuous tips and boundaries;
- lowering it recovers faint structures but admits isolated responses and weak bridges;
- the useful probability level may differ between bright, dark, high-contrast, and low-contrast regions of the same image.

IRAE therefore asks two questions instead of only `p_c >= threshold`:

1. Is there a reliable high-probability seed for this class?
2. Can the current pixel reach such a seed through locally plausible class probability?

Connectivity is what separates a weak extension from an equally weak isolated particle.

## 3. Inputs and notation

Refinement runs at model-output resolution before the final mask is resized.

- `p_c(x)`: softmax probability of class `c` at output pixel `x`.
- `q_c(x) = max_(j != c) p_j(x)`: largest competing-class probability.
- `h_c`: strong-seed threshold (`high_threshold`).
- `g_c`: ceiling of the adaptive growth threshold (`grow_threshold`).
- `f_c`: absolute probability floor (`absolute_floor`).
- `k_c`: local standard-deviation factor (`local_k`).
- `delta_c`: competition tolerance (`competition_tolerance`).
- `r_c`: local Gaussian radius in px or mm.
- `a_c`: minimum connected-component area in px or mm².

Softmax values are treated as uncalibrated model scores. A value of `0.8` is not asserted to mean that 80% of comparable pixels are correct.

## 4. Algorithm

### 4.1 Strong seeds

The strong seed set is

```text
S_c = {x | p_c(x) >= h_c and p_c(x) >= q_c(x) and x is not protected}.
```

The second condition prevents a class from seeding where another class already has higher probability. Pixels belonging to a raw Ignore region are protected.

### 4.2 Local probability statistics

Let `G_r` be an anisotropic Gaussian kernel derived from the requested source-image radius. IRAE calculates

```text
mu_c(x) = (G_r * p_c)(x)
s_c(x)  = sqrt(max((G_r * p_c²)(x) - mu_c(x)², 0)).
```

The local threshold is

```text
T_c(x) = clip(mu_c(x) + k_c s_c(x), f_c, g_c).
```

This is an IRAE-specific local adaptation. The floor prevents extremely weak values from becoming eligible merely because their neighborhood is also weak. The ceiling allows a useful weak response to remain eligible even in a generally confident neighborhood.

### 4.3 Weak candidates and class competition

The candidate mask is

```text
M_c = {x | p_c(x) >= T_c(x)
           and p_c(x) >= q_c(x) - delta_c
           and x is not protected}.
```

`delta_c` permits a boundary pixel to trail its closest competitor slightly. It does not decide the final winner where several enabled classes claim the same pixel.

### 4.4 Eight-connected propagation

Starting at `S_c`, IRAE retains only candidate components that contain at least one seed:

```text
R_c = reconstruction_8(marker=S_c, mask=M_c).
```

This is binary geodesic propagation: repeated 8-neighbor dilation of the marker, intersected with the candidate mask, until no pixel changes. SciPy documents the same marker-inside-mask behavior for `binary_propagation` [3]. IRAE uses connected-component equivalence for deterministic execution.

The result includes diagonal continuity. A candidate island with no seed is discarded even when all its probabilities equal those of a retained extension.

### 4.5 Component-area filter

Connected components of `R_c` smaller than `a_c` are removed. No automatic opening, closing, or hole filling is applied. Those operations can destroy a valid one-pixel-wide structure or alter its contour, whereas the area filter does not impose a structuring-element shape.

### 4.6 Simultaneous multiclass assignment

All enabled classes are refined from the same raw probability tensor before final assignment.

- If several `R_c` sets claim a pixel, the class with the largest original softmax probability wins.
- A raw Ignore pixel keeps its original value.
- An enabled class cannot keep a raw argmax pixel that is outside its retained seeded support; that class is removed from consideration there and the next-highest eligible class wins.
- Classes that are not enabled retain normal argmax behavior, except where a supported enabled-class claim wins by probability.

This simultaneous rule avoids order-dependent overwriting.

### 4.7 Source-size restoration

Only the completed class-ID mask is resized to the source image with nearest-neighbor interpolation. Class probabilities are not rewritten. Source-size seed and growth overlays are also restored with nearest-neighbor interpolation. Consequently, interpolation cannot invent an intermediate class ID.

## 5. Processing flow

```mermaid
flowchart TD
    A["Native softmax fields and raw argmax"] --> B["Per-class strong seeds"]
    A --> C["Gaussian local mean and standard deviation"]
    C --> D["Adaptive threshold T(x)"]
    A --> E["Competitor probability q(x)"]
    D --> F["Weak candidate mask"]
    E --> F
    B --> G["8-neighbor propagation inside candidates"]
    F --> G
    G --> H["Minimum component-area filter"]
    H --> I["Simultaneous multiclass competition"]
    A --> I
    I --> J["Protect Ignore and fall back to next class"]
    J --> K["Nearest-neighbor restoration to source size"]
```

## 6. Connected weak response versus isolated particle

Consider one row through a synthetic class-probability field. Assume the local threshold is `0.38`, the strong threshold is `0.70`, and every shown pixel passes class competition.

| Location | A | B | C | D | E | F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `p_c` | 0.82 | 0.57 | 0.44 | 0.41 | 0.08 | 0.44 |
| Role | seed | connected candidate | connected candidate | connected candidate | barrier | isolated candidate |
| Retained | yes | yes | yes | yes | no | no |

Pixels B–D are weak relative to the seed but form an 8-connected path inside the candidate mask. Pixel F has the same probability as C but is separated by a barrier, so it cannot be reached from the seed. This connectivity test is the main mechanism that rejects weak isolated particles.

If E rose above its adaptive threshold, it could become a probability bridge and connect F. This is a known leakage mode; the floor, `k`, competition tolerance, and local radius control it.

## 7. Parameter effects

The built-in starting values are `high=0.70`, `grow=0.35`, `floor=0.10`, `k=1.0`, competition tolerance `0.10`, radius `8 px`, and minimum area `4 px`. They are inactive until a class is explicitly enabled.

| Parameter | Increasing it tends to | Decreasing it tends to | Typical failure when excessive |
| --- | --- | --- | --- |
| Strong threshold `h` | produce fewer, more reliable seeds | seed more ambiguous regions | too high: no seed and therefore no recovered structure; too low: textured particles seed growth |
| Growth ceiling `g` | require stronger candidates in confident neighborhoods | admit weaker extensions | too high: missed tips; too low: weak bridges and leakage |
| Absolute floor `f` | reject globally weak responses | allow recovery in very low-score areas | too high: systematic truncation; too low: growth through uncertain background |
| Local factor `k` | require greater local prominence | follow smoother low-contrast fields | too high: fragmented growth; too low: locally ordinary noise becomes eligible |
| Competition tolerance `delta` | allow more near-tie boundary pixels | enforce stronger class dominance | too high: one class invades another; too low: gaps remain at boundaries |
| Local radius `r` | compare against broader context | react to finer context | too large: illumination trends dominate; too small: noise changes the threshold |
| Minimum area `a` | remove more small components | preserve smaller targets | too large: legitimate short roots disappear; too small: seeded speckles remain |

Change one family of parameters at a time and inspect seeds, additions, and removals in the Class probability tab.

## 8. Physical and pixel units

A project has one of three calibration states:

- `unset`: use px and px², even when legacy/default dimensions read `1.0 mm/pixel`;
- `metadata`: use dimensions calculated from DPI or unit-bearing XResolution/YResolution metadata;
- `manual`: use dimensions confirmed by the user.

For source dimensions `(H_s, W_s)`, native output dimensions `(H_n, W_n)`, and calibrated pixel sizes `(d_x, d_y)` mm/pixel, a physical radius is converted as

```text
r_source_x = r_mm / d_x
r_source_y = r_mm / d_y
r_native_x = r_source_x W_n / W_s
r_native_y = r_source_y H_n / H_s.
```

IRAE uses Gaussian standard deviations `max(0.5, r_native_x/3)` and `max(0.5, r_native_y/3)`. Thus anisotropic pixels produce anisotropic native neighborhoods.

A physical minimum area is converted to source pixels by `A_mm² / (d_x d_y)`, then to native pixels by multiplying by `(H_n W_n)/(H_s W_s)` and rounding upward. If calibration is unverified or a physical field is left unset, the px value is used.

Image-resolution metadata can describe printing rather than the imaged specimen. Verify it against a known scale before scientific measurement.

## 9. Parameter proposal and data separation

Manual settings are the primary workflow. When manual labels exist, IRAE can search settings using selected tuning images and cached probability tensors. It does not execute another model forward pass for already cached images.

The search is deterministic:

1. Stage one searches strong, growth and floor thresholds plus competition tolerance.
2. Stage two searches local factor, radius and minimum component area around the best first-stage result.
3. Minimum-area candidates come from the raw false-positive component-size distribution and are capped so they do not exceed the smallest true component in the tuning labels.
4. Candidates are ordered by class IoU, then Precision, then fewer false-positive components, then proximity to stable defaults.
5. If class IoU does not strictly improve over raw argmax, IRAE proposes no refinement for that class.

The application shows the proposal and does not apply it until the user accepts. Tuning filenames are saved in the project and excluded from final model evaluation. This matters because reporting performance on images used to select post-processing parameters would leak evaluation information and overstate generalization.

Raw and refined metrics are always reported separately. Raw metrics describe the model decision itself; refined metrics describe the model plus a project-specific post-processing policy.

## 10. Pseudocode

```text
input: native probabilities P[C,H,W], source raw mask Y_raw
output: derived source mask Y_refined

for each explicitly enabled non-background, non-Ignore class c:
    q = maximum probability among channels other than c
    seed = (P[c] >= high[c]) and (P[c] >= q) and not protected
    mu = gaussian(P[c], radius[c])
    sd = sqrt(max(gaussian(P[c]^2, radius[c]) - mu^2, 0))
    threshold = clip(mu + k[c] * sd, floor[c], grow[c])
    candidate = (P[c] >= threshold)
                and (P[c] >= q - tolerance[c])
                and not protected
    support[c] = eight_connected_components(candidate) that touch seed
    support[c] = remove_components_below_minimum_area(support[c])

mask each enabled class out where support[c] is false
where one or more supports claim a pixel:
    choose the claiming class with maximum original P[c]
restore raw Ignore values
resize only the completed class-ID mask with nearest-neighbor interpolation
record diagnostics, algorithm version, and settings digest
```

## 11. Limitations

- Softmax scores are uncalibrated. Thresholds may change after architecture, dataset, loss, augmentation, or class-balance changes.
- A target with no pixel reaching the strong threshold has no seed and cannot be recovered.
- A weak but continuous probability bridge can leak into an unrelated region.
- Local statistics near image borders depend on reflected border context.
- The method is semantic, not instance-aware. Touching objects of one class remain one semantic region.
- Area filtering can remove a real small target; it only avoids shape erosion, not size bias.
- Post-processing cannot restore detail absent from the model-output resolution.
- Project-specific tuning can overfit unless tuning and final evaluation images remain separate.

## 12. Why Dense CRF and watershed are not the initial method

A fully connected CRF can combine unary predictions with image-dependent pairwise terms and has an efficient approximate inference method [5]. It is a valuable future comparison, but introduces appearance/spatial kernel scales and compatibility weights, adds compute, and can couple output to color or texture differences unrelated to the target. Those trade-offs should be measured on IRAE data before becoming a default for thin roots.

Marker-based watershed is also a valid alternative. Classification-driven watershed demonstrates how learned marker and boundary probabilities can define its topographic function [4]. IRAE's initial goal, however, is to retain a semantic class region connected to confident evidence, not to split touching instances. Watershed requires an additional marker/topography policy and can over-segment noisy probability surfaces. It remains an optional future method for tasks where object separation is required.

The initial implementation also avoids automatic opening, closing, and hole filling because their shape assumptions can alter thin structures.

## 13. Reproducibility record

Algorithm version: `1.0`.

Reproduction requires all of the following:

- raw native-resolution `float32` softmax probabilities and output-channel class values;
- source image dimensions and raw source-aligned argmax mask;
- enabled class values;
- per-class `high_threshold`, `grow_threshold`, `absolute_floor`, `local_k`, and `competition_tolerance`;
- per-class px/mm radius and px/mm² minimum area;
- background and Ignore class values;
- calibration state and calibrated X/Y pixel dimensions when used;
- 8-neighbor connectivity, nearest-neighbor restoration, algorithm version, and settings digest.

IRAE stores the project settings, diagnostics, version, and digest with the derived in-session refinement result. Changing the model, project, class definitions, calibration, or refinement settings invalidates the derived cache. The raw prediction/probability cache can still be reused when only refinement settings change.

## References

[1] John Canny, “A Computational Approach to Edge Detection,” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-8(6), 679–698, 1986. DOI: [10.1109/TPAMI.1986.4767851](https://doi.org/10.1109/TPAMI.1986.4767851). Accessed 2026-08-09.

[2] Luc Vincent, “Morphological Grayscale Reconstruction in Image Analysis: Applications and Efficient Algorithms,” *IEEE Transactions on Image Processing*, 2(2), 176–201, 1993. DOI: [10.1109/83.217222](https://doi.org/10.1109/83.217222). Bibliographic record: [PubMed](https://pubmed.ncbi.nlm.nih.gov/18296207/). Accessed 2026-08-09.

[3] SciPy community, “`scipy.ndimage.binary_propagation`,” *SciPy API Reference*. [Official documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_propagation.html). Accessed 2026-08-09.

[4] Ilya Levner and Hong Zhang, “Classification-Driven Watershed Segmentation,” *IEEE Transactions on Image Processing*, 16(5), 1437–1445, 2007. DOI: [10.1109/TIP.2007.894239](https://doi.org/10.1109/TIP.2007.894239). Accessed 2026-08-09.

[5] Philipp Krähenbühl and Vladlen Koltun, “Efficient Inference in Fully Connected CRFs with Gaussian Edge Potentials,” *Advances in Neural Information Processing Systems 24*, 109–117, 2011. [arXiv:1210.5644](https://arxiv.org/abs/1210.5644), DOI: [10.48550/arXiv.1210.5644](https://doi.org/10.48550/arXiv.1210.5644). Accessed 2026-08-09.
