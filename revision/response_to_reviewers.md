# Response to reviewers

The review concerned the paper "How Much Can a Fiducial Marker Pose Be Trusted?", a bench study of one ArUco marker.
The work has since changed its question and its target. The new paper asks whether a deck of five markers can guide the
landing of the Hydrone on the Whiteboat (`paper/landing.tex`).

The one-marker analysis was redone in full before that change. Most of it no longer fits the question of the new paper,
which keeps one sentence of it. The remaining results are in the repository, in two documents:

- `revision/PHASE1_REPORT.md`, with the reanalysis of the original recordings (data in `results/rev1/`);
- `paper/deck5.tex`, an intermediate version that compares one marker and five, with the one-marker results in its
  Section III (data in `results/deck5/`).

E1, Far, E2, E3 and E5 are the original recordings. D0 to D6 and D9 are the new ones. Sections and tables without a
file name refer to `paper/landing.tex`.

| Comment | Status | Where |
|---|---|---|
| M1. Shared calibration | Measured for one marker, open for the deck | Report 1.1; limits in Section VII |
| M2. Origin of the static floor | Answered in part | Report 1.2; `deck5.tex`, Section VI-E |
| M3. Selection by the reference | Counted and stated | Section IV-A; Report 1.3 |
| M4. Bench artefact in the speed term | Answered for one marker, open for the deck | Report 1.4 |
| M5. Ablation and baselines | Done | Table I; Report 1.5; `deck5.tex`, Table II |
| M6. Correlated frames | Done in the repository, intervals absent from Table I | Report 1.6; `deck5.tex`, Table II |
| M7. Causal tests | Done, now part of the method | Sections III and IV-B; Report 1.7 |
| M8. Transferable quantity | Done | Section V; Table IV; Report 1.9 |

## Major comments

### M1. The marker and the reference share the same calibration

We agree that the measured error is a lower bound of the error relative to the world. All recordings were evaluated again
with the five calibrations of the cross-validation. The median NEES with fixed noise stayed between 78 and 93 in E1 and
between 183 and 187 in Far. Over the five recordings it stayed between 21 and 187, against an expected 5.35. The choice
among these calibrations therefore does not explain the inconsistency.

The absolute position of the marker varied by 0.6 to 1.8 mm between calibrations, and the relative error by 0.2 to
0.3 mm. Most of the calibration error cancels in the relative measure.

**What remains.** The deck has the same limitation, because its reference shares the camera and the calibrated sheet.
Section VII states it. The deck was not evaluated again with the cross-validation calibrations, and the covariance of the
intrinsics was not propagated. No external reference was available.

### M2. The origin of the static floor was not isolated

The pseudo-marker was rebuilt with corners triangulated in the same way as those of the marker. It needs an inflation of
1.6 to 1.8 in standard deviation, against 4.0 to 4.2 for the marker. With two other squares of the board, the range was
1.5 to 2.0. The uncertainty of the marker position lowers the
NEES by 2 to 13%. Neither effect accounts for the floor.

The new target prints L-shaped ArUco corners and X-shaped ChArUco corners on the same sheet. In the still recordings
(D0), the static error was 0.22 to 0.71 px for the L corners and 0.11 to 0.28 px for the X corners. The L corners were
the steadier ones between frames, with 0.04 to 0.15 px against 0.10 to 0.17 px. This supports an error that sits at the
marker corners and stays hidden between frames.

**What remains.** The physical cause of the corner error was not identified. The X corners also define the reference, so
they may share its errors. The new paper keeps only the factor of 3.97 for one marker (Section III).

### M3. The reference selects the frames that are evaluated

The frames with a marker and without a board were counted. They are 4.0% of E1, 8.6% of Far, 3.2% of E2, 10.7% of E3 and
0.4% of E5. The lost frames are faster in E1, Far and E2 and more tilted in E3. If they were also the most blurred, the
speed term fitted on E1 is too low.

For the deck, the corners of the reference are predicted from its previous poses when blur stops the decoding. The
reference was then found in 84% of the 21,552 frames of D2 to D6. Over the 13 recordings used, it was found in 54% of the
frames between 10 and 20 px of motion and in 7% of the faster ones. Section IV-A now gives these numbers. The abstract
and the conclusion say that the usable share counts frames with a reference.

**What remains.** The bench results say little about motion above 10 px per frame. D5 has the lowest share, with a
reference in 40% of its frames, because the target was fully covered.

### M4. The speed term mixes the sensor with an artefact of the bench

The delay between the rows of the marker and those of the board was corrected before the fit, with the 32.5 µs per row
estimated on E1. Three variants were compared, because the requested formula also removes the shear inside the marker.
That shear exists on a vehicle and should stay. With the requested formula, the median NEES fell from 9.3 to 6.9 in E2
and from 8.1 to 6.2 in E3. The speed term remained in all three variants, so the artefact explains only part of it.

**What remains.** Frames above 10 px of motion are few: 35 in E2 and 84 in E3. D3 was recorded at 4 ms of exposure to
separate blur from rolling shutter, but it was also darker. Between 5 and 10 px per frame, the median rotation error of
the deck was 0.50 deg at 4 ms and 0.43 deg at 15 ms. This comparison does not separate the two effects. The correction
is not applied to the deck, and its speed term may include part of the artefact.

### M5. An ablation table and external baselines were missing

The models were compared in one table (`results/rev1/ablation.csv`) with the median NEES, its interval, the mean NEES and
the share inside the 95% interval. The rule for choosing a model was written before this table was produced. It was not
blind, because the original paper already gave part of the numbers. It elected the speed model fitted by maximum
likelihood, with a mean of 79% of the frames inside the interval over the four test recordings.

Two baselines were added, each with one scale fitted on E1:

| Model | Far | E2 | E3 | E5 |
|---|---|---|---|---|
| Speed, maximum likelihood | 8.2, 60% | 5.8, 85% | 4.8, 86% | 2.1, 85% |
| Baseline A, distance and angle | 10.6, 63% | 5.1, 84% | 4.2, 75% | 1.5, 53% |
| Baseline B, distance only | 19.5, 41% | 5.5, 83% | 4.5, 75% | 1.6, 55% |

*Median NEES (expected 5.35) and share of frames inside the 95% interval (expected 95%).*

Baseline A adapts the model of Adámek et al. (Sensors, 2023) to six degrees of freedom. Baseline B makes
the variance a function of the distance alone. The review attributed it to Hinderer, Scheffler and Yang (ICAR 2025), but their variance adapts to the
number of detected markers.

The new paper compares the centre marker, five markers without checks and the deck (Table I). The usable share was
90.0%, 99.99% and 99.97%. The gain comes from using five markers, and the checks did not improve these recordings. In
simulation, the deck is compared with markers of three sizes, two other decks and the true pose (Table III).

**What remains.** The far recording does not support a ranking of the models, because the interval of every model is
wide. The two baselines were not applied to the deck.

### M6. The frames are correlated

The bootstrap now resamples whole poses in E1 and Far, and blocks of 1 s in E2, E3 and E5. The effective sample sizes
are 12 for E1, 6 for Far, 54 for E2, 21 for E3 and 172 for E5. The reference distribution of the residual model was
recomputed by Monte Carlo. The share of E2 inside its interval fell from 94% to 80%.

The intervals of the deck use blocks of 2 s. The median NEES was 4.0 [3.8, 4.2] for the deck and 5.0 [4.4, 5.8] for the
centre marker (`deck5.tex`, Table II). Each simulated case has 200 independent landings, and its 95% interval is at most
±7 points (Section VI-A). Differences below that size are described as not separated.

**What remains.** Table I of the new paper omits the intervals. Its 18,022 frames come from six recordings and are far
from independent.

### M7. Consistency tests that work without the reference

Two causal gates were tested on one marker. A 99% gate on the residual, with the noise of the speed model, lowered the
mean NEES of E5 from 71.4 to 4.8. It removed at most 0.3% of the
frames of E1, E2 and E3. A limit of 3
on the ratio of the two reprojection errors removed 68% of the frames of Far with the wrong pose and 31% of the correct
ones.

The second result led to the deck. Five markers can check each other without discarding so many good poses. Consensus
between markers and two gates are now steps of the estimator (Section III). When one marker per frame of D2 was displaced
by 5 px in software, the median error was 1.53 deg without the checks and 0.38 deg with them. The checks rejected 99.33%
of the displaced markers.

**What remains.** Wrong corners were rare in the recordings: 31 of 79,349 detected markers had a corner more than 5 px
from the reference, and 28 of these were rejected. The benefit of the checks is therefore shown mainly with displaced
corners.

### M8. The results need a quantity that transfers to other scales

Results are now related to the side of the marker in pixels. For one slow marker with the right pose, the static noise
needed was 0.19 to 0.49 px for sides of 78 to 211 px. At 67 px, in Far, it was 0.54 px.

For the deck, 5,400 frames were reduced up to 8 times to emulate distance. The deck gave a usable pose in 100% of the
frames with 20 to 25 px per marker and in 90.3% with 12 to 15 px. We take 20 px as the design limit, which is 5.0 m for
the bench camera. Section V gives the rule for any focal length, and Table IV lists it as a requirement.

**What remains.** Distances beyond 2.0 m were emulated. Reduced images keep the perspective of the short distance and
average the sensor noise, so the result is optimistic. The camera of the Hydrone is still to be chosen.

## Minor comments

| Comment | Answer |
|---|---|
| The title should not promise a real landing | The new title asks a question about guidance. The abstract says that the landings are simulated. |
| Define HUAUV | Defined in the abstract and in the introduction. |
| Reference cited for a perception system still being chosen | The citation was removed from that claim. |
| State the contributions | Numbered list at the end of the introduction. |
| Organise the related work by theme | Three themes: landing, accuracy of markers and more than one marker. |
| State the exposure time | It was not logged in the original recordings. It is logged in the new ones: 15 ms, and 4 ms in D3 (Section IV-A). |
| Different codecs between fit and test | The new recordings keep the JPEG of every frame. |
| Missing E4 and the name "Far" | The new paper uses only the new recordings. D0 to D6 are explained in Section IV-A. |
| Define a usable pose | Error below 15 deg and 20 mm, a working tolerance for the Hydrone (Section IV-A). |
| Separate observation from interpretation | Applied in the new text. |
| Qualify the factor of 3.97 | It is given as the result of a previous bench test with one marker. |
| Legible figures and tables | All figures were drawn again for the width of the page. |

## Limits of the new paper

- The landings are simulated. The sea, the wind and the vehicle are assumptions (Table II).
- The bench has one camera, one target, one room and motion by hand.
- The camera, the link and the sway of the Whiteboat were not measured.
- The recorded descents count detections below 0.35 m, where no reference was available.
- Processing time was measured on a desktop processor. It was not measured on the Jetson of the Whiteboat.
